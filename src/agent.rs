use crate::attachments;
use crate::ollama;
use crate::safety::{redact_secrets, unified_diff, validate_tool_call, wrap_untrusted};
use crate::storage;
use crate::tools_extra;
use crate::types::{
    AgentTelemetry, ApprovalRequest, ChatMsg, ModelProfile, SystemStats, ToolDecision,
    ToolLoadout, UndoEntry, WorkerEvent,
};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use eframe::egui;
use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder};
use regex::Regex;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

const MAX_TOOL_OUTPUT_CHARS: usize = 3400;
const CMD_TIMEOUT_SECS: u64 = 20;

pub fn safe_resolve(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let clean_rel = if rel.trim().is_empty() { "." } else { rel.trim() };
    let p = Path::new(clean_rel);
    if p.is_absolute()
        || p.components()
            .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
    {
        return Err("Path escapes workspace root".into());
    }

    let canon_root = std::fs::canonicalize(root).map_err(|e| format!("Invalid workspace: {e}"))?;
    let joined = canon_root.join(p);

    let target = if joined.exists() {
        std::fs::canonicalize(&joined).map_err(|e| e.to_string())?
    } else {
        let mut tail = Vec::new();
        let mut cur = joined.as_path();
        while !cur.exists() {
            if let Some(name) = cur.file_name() {
                tail.push(name.to_os_string());
            } else {
                return Err("Invalid path".into());
            }
            cur = cur.parent().ok_or("Invalid parent directory")?;
        }
        let mut resolved = std::fs::canonicalize(cur).map_err(|e| e.to_string())?;
        for seg in tail.into_iter().rev() {
            resolved.push(seg);
        }
        resolved
    };

    if !target.starts_with(&canon_root) {
        return Err("Resolved path is outside workspace root".into());
    }
    Ok(target)
}

pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let head: String = s.chars().take(max_chars).collect();
        format!("{head}\n...[truncated]")
    }
}

pub fn load_agents_md(workspace: &Path) -> Option<String> {
    let path = workspace.join("AGENTS.md");
    let raw = std::fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(truncate_chars(trimmed, 2400))
    }
}

pub fn ledger_path(chat_id: &str) -> PathBuf {
    storage::app_base_dir()
        .join("llm_hub_ledgers")
        .join(format!("{}.jsonl", storage::sanitize_filename(chat_id)))
}

pub fn append_ledger(chat_id: &str, entry: &serde_json::Value) {
    let path = ledger_path(chat_id);
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Ok(line) = serde_json::to_string(entry) {
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(file, "{}", line);
        }
    }
}

pub fn tool_schemas_for(loadout: ToolLoadout, allow_web: bool) -> serde_json::Value {
    match loadout {
        ToolLoadout::PiMinimal => serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "description": "List files and directories inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": { "path": { "type": "string" } }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a workspace file slice by 1-based line numbers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "start_line": { "type": "integer", "minimum": 1 },
                            "end_line": { "type": "integer", "minimum": 1 }
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace unique old_text with new_text in an existing file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "old_text": { "type": "string" },
                            "new_text": { "type": "string" }
                        },
                        "required": ["path", "old_text", "new_text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": ["path", "content"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_cmd",
                    "description": "Run a shell command in the workspace root with timeout.",
                    "parameters": {
                        "type": "object",
                        "properties": { "command": { "type": "string" } },
                        "required": ["command"]
                    }
                }
            }
        ]),
        ToolLoadout::CoreCode => serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "description": "Use to inspect files and subdirectories inside the workspace before reading or editing.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" }
                        }
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Use to read a bounded slice of a workspace file by 1-based line numbers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "start_line": { "type": "integer", "minimum": 1 },
                            "end_line": { "type": "integer", "minimum": 1 }
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "find_files",
                    "description": "Use to locate workspace files matching a filename substring or glob like '*.rs' or '*.tex'.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": { "type": "string" }
                        },
                        "required": ["pattern"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "grep_search",
                    "description": "Use to search workspace source files for a literal or regex pattern.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "is_regex": { "type": "boolean" }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Use to apply a minimal unique old_text->new_text replacement in an existing file (requires approval).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "old_text": { "type": "string" },
                            "new_text": { "type": "string" }
                        },
                        "required": ["path", "old_text", "new_text"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Use to create a new file or intentionally overwrite an existing file (requires approval).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": ["path", "content"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "move_or_delete",
                    "description": "Use to rename/move a file or safely move a deleted file to .llm_trash/ (requires approval).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "dest_path": { "type": "string" },
                            "delete": { "type": "boolean" }
                        },
                        "required": ["path"]
                    }
                }
            }
        ]),
        ToolLoadout::ShellGit => serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "run_checks",
                    "description": "Use to run standard project checks instead of typing custom shell commands.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "preset": { "type": "string", "enum": ["cargo_check", "cargo_test", "pytest", "ruff", "latexmk"] }
                        },
                        "required": ["preset"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "git_inspect",
                    "description": "Use for read-only git repository inspection (status, diff, log, or show).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "op": { "type": "string", "enum": ["status", "diff", "log", "show"] },
                            "target": { "type": "string" }
                        },
                        "required": ["op"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_powershell",
                    "description": "Use to execute a PowerShell command in the workspace with timeout (requires approval).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": { "type": "string" }
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "start_job",
                    "description": "Use to start a slow background PowerShell command and return a job_id (requires approval).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": { "type": "string" }
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "poll_job",
                    "description": "Use to check status and output of a background job started with start_job.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "job_id": { "type": "integer", "minimum": 1 }
                        },
                        "required": ["job_id"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "cancel_job",
                    "description": "Use to terminate a running background job process tree.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "job_id": { "type": "integer", "minimum": 1 }
                        },
                        "required": ["job_id"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "ssdiag_inventory",
                    "description": "Use for read-only Windows GPU/RTD3/Secure Boot hardware inventory via ssdiag.",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            }
        ]),
        ToolLoadout::MathsData => serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "eval_math",
                    "description": "Use for every numeric or trig calculation instead of doing arithmetic in your head.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": { "type": "string" }
                        },
                        "required": ["expression"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "inspect_csv",
                    "description": "Use to inspect CSV columns, inferred types, row count, head/tail rows, and numeric stats.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" }
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "validate_latex",
                    "description": "Use to verify balanced braces, math delimiters, and begin/end environments in LaTeX.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "latex": { "type": "string" }
                        },
                        "required": ["latex"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_python_calc",
                    "description": "Use to run a short Python snippet (e.g. SymPy/NumPy) to verify symbolic maths (requires approval).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "code": { "type": "string" }
                        },
                        "required": ["code"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Use to read a slice of a workspace text or .tex file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "start_line": { "type": "integer", "minimum": 1 },
                            "end_line": { "type": "integer", "minimum": 1 }
                        },
                        "required": ["path"]
                    }
                }
            }
        ]),
        ToolLoadout::HubMemory => serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "get_system_stats",
                    "description": "Use to read live system RAM, GPU VRAM/temp (when available), and currently loaded Ollama models.",
                    "parameters": { "type": "object", "properties": {} }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_current_time",
                    "description": "Use whenever you need the current date, UNIX timestamp, or UTC time.",
                    "parameters": { "type": "object", "properties": {} }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "memory_read",
                    "description": "Use to read persistent saved notes for the workspace or global scope.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "scope": { "type": "string", "enum": ["workspace", "global"] }
                        },
                        "required": ["scope"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "memory_write",
                    "description": "Use to save short persistent notes across sessions (requires approval).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "scope": { "type": "string", "enum": ["workspace", "global"] },
                            "content": { "type": "string" },
                            "append": { "type": "boolean" }
                        },
                        "required": ["scope", "content"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search_chat_history",
                    "description": "Use to search past llm_hub conversations and split branches by keyword.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "limit": { "type": "integer", "minimum": 1, "maximum": 12 }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "semantic_search",
                    "description": "Use for hybrid keyword + embedding search over local workspace files.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "top_k": { "type": "integer", "minimum": 1, "maximum": 8 }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_clipboard",
                    "description": "Use only when explicitly asked to inspect current Windows clipboard text/image (requires approval).",
                    "parameters": { "type": "object", "properties": {} }
                }
            }
        ]),
        ToolLoadout::ResearchWeb => {
            if !allow_web {
                serde_json::json!([])
            } else {
                serde_json::json!([
                    {
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "description": "Use to search live academic papers (arXiv, Crossref) and web sources without requiring an API key (or via OLLAMA_API_KEY if set).",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": { "type": "string" },
                                    "max_results": { "type": "integer", "minimum": 1, "maximum": 10 }
                                },
                                "required": ["query"]
                            }
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "fetch_page",
                            "description": "Use to fetch cleaned text from a single URL returned by web_search (requires approval).",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "url": { "type": "string" }
                                },
                                "required": ["url"]
                            }
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "get_current_time",
                            "description": "Use to check current date/time when verifying recent facts.",
                            "parameters": { "type": "object", "properties": {} }
                        }
                    }
                ])
            }
        }
    }
}

pub fn normalize_args(raw: &serde_json::Value) -> serde_json::Value {
    if let Some(s) = raw.as_str() {
        serde_json::from_str(s).unwrap_or_else(|_| raw.clone())
    } else {
        raw.clone()
    }
}

fn glob_to_regex(pat: &str) -> Option<Regex> {
    let mut rx = String::from("(?i)");
    let chars: Vec<char> = pat.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '*' if i + 1 < chars.len() && chars[i + 1] == '*' => {
                rx.push_str(".*");
                i += 2;
                continue;
            }
            '*' => rx.push_str("[^/\\\\]*"),
            '?' => rx.push('.'),
            '.' | '+' | '(' | ')' | '[' | ']' | '{' | '}' | '^' | '$' | '|' | '\\' => {
                rx.push('\\');
                rx.push(chars[i]);
            }
            c => rx.push(c),
        }
        i += 1;
    }
    Regex::new(&rx).ok()
}

pub fn build_diff_for_approval(
    workspace: &Path,
    name: &str,
    args: &serde_json::Value,
) -> Option<String> {
    match name {
        "write_file" => {
            let rel = args["path"].as_str()?;
            let new_text = args["content"].as_str()?;
            let target = safe_resolve(workspace, rel).ok()?;
            let old_text = std::fs::read_to_string(&target).unwrap_or_default();
            Some(truncate_chars(&unified_diff(rel, &old_text, new_text), 2200))
        }
        "edit_file" => {
            let rel = args["path"].as_str()?;
            let old_sub = args["old_text"].as_str()?;
            let new_sub = args["new_text"].as_str()?;
            let target = safe_resolve(workspace, rel).ok()?;
            let old_text = std::fs::read_to_string(&target).ok()?;
            let updated = if old_text.matches(old_sub).count() == 1 {
                old_text.replacen(old_sub, new_sub, 1)
            } else {
                return None;
            };
            Some(truncate_chars(&unified_diff(rel, &old_text, &updated), 2200))
        }
        "move_or_delete" => {
            let rel = args["path"].as_str()?;
            if args["delete"].as_bool() == Some(true) {
                Some(format!("--- a/{rel}\n+++ /dev/null (recoverable in .llm_trash/)"))
            } else {
                let dest = args["dest_path"].as_str().unwrap_or("?");
                Some(format!("rename: {rel} -> {dest}"))
            }
        }
        _ => None,
    }
}

fn record_undo_snapshot(
    workspace: &Path,
    name: &str,
    args: &serde_json::Value,
    undo_log: &mut Vec<UndoEntry>,
) {
    let paths: Vec<Option<&str>> = match name {
        "write_file" | "edit_file" => vec![args["path"].as_str()],
        "move_or_delete" => vec![args["path"].as_str(), args["dest_path"].as_str()],
        _ => Vec::new(),
    };
    for rel in paths.into_iter().flatten() {
        if let Ok(target) = safe_resolve(workspace, rel) {
            if !undo_log.iter().any(|u| u.path == target) {
                let orig = std::fs::read(&target).ok();
                undo_log.push(UndoEntry {
                    path: target,
                    original_bytes: orig,
                });
            }
        }
    }
}

pub fn execute_tool(
    workspace: &Path,
    name: &str,
    args: &serde_json::Value,
    stats: &Arc<Mutex<SystemStats>>,
    ollama_api_key: &str,
) -> String {
    match name {
        "list_dir" => {
            let rel = args["path"].as_str().unwrap_or(".");
            let target = match safe_resolve(workspace, rel) {
                Ok(p) => p,
                Err(e) => return serde_json::json!({ "error": e }).to_string(),
            };
            let entries = match std::fs::read_dir(&target) {
                Ok(rd) => rd,
                Err(e) => return serde_json::json!({ "error": e.to_string() }).to_string(),
            };
            let mut items = Vec::new();
            for entry in entries.flatten().take(200) {
                let fname = entry.file_name().to_string_lossy().to_string();
                let meta = entry.metadata();
                let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
                let size = meta.map(|m| m.len()).unwrap_or(0);
                items.push(serde_json::json!({
                    "name": fname,
                    "kind": if is_dir { "dir" } else { "file" },
                    "bytes": size
                }));
            }
            serde_json::json!({ "path": rel, "entries": items }).to_string()
        }
        "read_file" => {
            let rel = args["path"].as_str().unwrap_or("");
            let target = match safe_resolve(workspace, rel) {
                Ok(p) => p,
                Err(e) => return serde_json::json!({ "error": e }).to_string(),
            };
            let text = match std::fs::read_to_string(&target) {
                Ok(t) => t,
                Err(e) => return serde_json::json!({ "error": e.to_string() }).to_string(),
            };
            let lines: Vec<&str> = text.lines().collect();
            let total = lines.len();
            if total == 0 {
                return serde_json::json!({ "path": rel, "total_lines": 0, "content": "" })
                    .to_string();
            }
            let start = args["start_line"].as_u64().unwrap_or(1).max(1) as usize;
            let default_end = (start + 159).min(total);
            let end = args["end_line"]
                .as_u64()
                .map(|v| (v as usize).min(total))
                .unwrap_or(default_end);
            if start > total || end < start {
                return serde_json::json!({
                    "error": format!("Line range {start}..={end} out of bounds (1..={total})")
                })
                .to_string();
            }
            let mut body = String::new();
            for idx in (start - 1)..end {
                body.push_str(&format!("{:>4}: {}\n", idx + 1, lines[idx]));
            }
            serde_json::json!({
                "path": rel,
                "start_line": start,
                "end_line": end,
                "total_lines": total,
                "content": redact_secrets(&body)
            })
            .to_string()
        }
        "find_files" => {
            let pattern = args["pattern"].as_str().unwrap_or("");
            let re = glob_to_regex(pattern);
            let mut matches = Vec::new();
            let mut stack = vec![workspace.to_path_buf()];
            while let Some(dir) = stack.pop() {
                let Ok(rd) = std::fs::read_dir(&dir) else {
                    continue;
                };
                for entry in rd.flatten() {
                    let p = entry.path();
                    let name = entry.file_name().to_string_lossy().to_string();
                    if p.is_dir() {
                        if !matches!(name.as_str(), ".git" | "target" | "node_modules" | ".llm_trash")
                        {
                            stack.push(p);
                        }
                        continue;
                    }
                    let rel = p
                        .strip_prefix(workspace)
                        .unwrap_or(&p)
                        .to_string_lossy()
                        .replace('\\', "/");
                    let hit = match &re {
                        Some(r) => r.is_match(&rel) || r.is_match(&name),
                        None => rel.contains(pattern),
                    };
                    if hit {
                        matches.push(rel);
                        if matches.len() >= 120 {
                            break;
                        }
                    }
                }
                if matches.len() >= 120 {
                    break;
                }
            }
            matches.sort();
            serde_json::json!({ "pattern": pattern, "matches": matches }).to_string()
        }
        "grep_search" => {
            let query = args["query"].as_str().unwrap_or("");
            let is_regex = args["is_regex"].as_bool().unwrap_or(false);
            let compiled = if is_regex {
                match Regex::new(query) {
                    Ok(r) => Some(r),
                    Err(e) => {
                        return serde_json::json!({ "error": format!("Invalid regex: {e}") })
                            .to_string()
                    }
                }
            } else {
                None
            };
            let mut hits = Vec::new();
            let mut stack = vec![workspace.to_path_buf()];
            while let Some(dir) = stack.pop() {
                let Ok(rd) = std::fs::read_dir(&dir) else {
                    continue;
                };
                for entry in rd.flatten() {
                    let p = entry.path();
                    let name = entry.file_name().to_string_lossy().to_string();
                    if p.is_dir() {
                        if !matches!(name.as_str(), ".git" | "target" | "node_modules" | ".llm_trash")
                        {
                            stack.push(p);
                        }
                        continue;
                    }
                    let Ok(text) = std::fs::read_to_string(&p) else {
                        continue;
                    };
                    let rel = p
                        .strip_prefix(workspace)
                        .unwrap_or(&p)
                        .to_string_lossy()
                        .replace('\\', "/");
                    for (ln, line) in text.lines().enumerate() {
                        let matched = match &compiled {
                            Some(r) => r.is_match(line),
                            None => line.contains(query),
                        };
                        if matched {
                            hits.push(serde_json::json!({
                                "path": rel,
                                "line": ln + 1,
                                "match": redact_secrets(&truncate_chars(line.trim(), 160))
                            }));
                            if hits.len() >= 40 {
                                return serde_json::json!({ "query": query, "matches": hits })
                                    .to_string();
                            }
                        }
                    }
                }
            }
            serde_json::json!({ "query": query, "matches": hits }).to_string()
        }
        "write_file" => {
            let rel = args["path"].as_str().unwrap_or("");
            let content = args["content"].as_str().unwrap_or("");
            let target = match safe_resolve(workspace, rel) {
                Ok(p) => p,
                Err(e) => return serde_json::json!({ "error": e }).to_string(),
            };
            if let Some(parent) = target.parent() {
                if let Err(e) = std::fs::create_dir_all(parent) {
                    return serde_json::json!({ "error": e.to_string() }).to_string();
                }
            }
            match std::fs::write(&target, content) {
                Ok(_) => serde_json::json!({ "ok": true, "path": rel, "bytes": content.len() })
                    .to_string(),
                Err(e) => serde_json::json!({ "error": e.to_string() }).to_string(),
            }
        }
        "edit_file" => {
            let rel = args["path"].as_str().unwrap_or("");
            let old_text = args["old_text"].as_str().unwrap_or("");
            let new_text = args["new_text"].as_str().unwrap_or("");
            if old_text.is_empty() {
                return serde_json::json!({ "error": "'old_text' cannot be empty" }).to_string();
            }
            let target = match safe_resolve(workspace, rel) {
                Ok(p) => p,
                Err(e) => return serde_json::json!({ "error": e }).to_string(),
            };
            let existing = match std::fs::read_to_string(&target) {
                Ok(t) => t,
                Err(e) => return serde_json::json!({ "error": e.to_string() }).to_string(),
            };
            let matches = existing.matches(old_text).count();
            if matches == 0 {
                return serde_json::json!({ "error": format!("'old_text' not found in {rel}") })
                    .to_string();
            }
            if matches > 1 {
                return serde_json::json!({
                    "error": format!("'old_text' matched {matches} times in {rel}; provide more context")
                })
                .to_string();
            }
            let updated = existing.replacen(old_text, new_text, 1);
            match std::fs::write(&target, &updated) {
                Ok(_) => serde_json::json!({ "ok": true, "path": rel }).to_string(),
                Err(e) => serde_json::json!({ "error": e.to_string() }).to_string(),
            }
        }
        "move_or_delete" => {
            let rel = args["path"].as_str().unwrap_or("");
            let is_del = args["delete"].as_bool().unwrap_or(false);
            let src = match safe_resolve(workspace, rel) {
                Ok(p) => p,
                Err(e) => return serde_json::json!({ "error": e }).to_string(),
            };
            if !src.exists() {
                return serde_json::json!({ "error": format!("Source '{rel}' does not exist") })
                    .to_string();
            }
            if is_del {
                let trash = workspace.join(".llm_trash");
                let _ = std::fs::create_dir_all(&trash);
                let fname = src.file_name().and_then(|n| n.to_str()).unwrap_or("item");
                let dest = trash.join(format!("{}_{fname}", storage::now_unix_secs()));
                match std::fs::rename(&src, &dest) {
                    Ok(_) => serde_json::json!({
                        "ok": true,
                        "moved_to_trash": dest.to_string_lossy()
                    })
                    .to_string(),
                    Err(e) => serde_json::json!({ "error": e.to_string() }).to_string(),
                }
            } else {
                let Some(dest_rel) = args["dest_path"].as_str() else {
                    return serde_json::json!({
                        "error": "'dest_path' is required when delete is false"
                    })
                    .to_string();
                };
                let dest = match safe_resolve(workspace, dest_rel) {
                    Ok(p) => p,
                    Err(e) => return serde_json::json!({ "error": e }).to_string(),
                };
                if let Some(p) = dest.parent() {
                    let _ = std::fs::create_dir_all(p);
                }
                match std::fs::rename(&src, &dest) {
                    Ok(_) => {
                        serde_json::json!({ "ok": true, "from": rel, "to": dest_rel }).to_string()
                    }
                    Err(e) => serde_json::json!({ "error": e.to_string() }).to_string(),
                }
            }
        }
        "run_powershell" | "run_cmd" => {
            let command = args["command"].as_str().unwrap_or("");
            run_powershell_json(workspace, command, CMD_TIMEOUT_SECS).to_string()
        }
        "run_checks" => {
            let preset = args["preset"].as_str().unwrap_or("");
            let cmd = match preset {
                "cargo_check" => "cargo check",
                "cargo_test" => "cargo test",
                "pytest" => "pytest -q",
                "ruff" => "ruff check .",
                "latexmk" => "latexmk -pdf -interaction=nonstopmode",
                _ => return serde_json::json!({ "error": "Unknown preset" }).to_string(),
            };
            run_powershell_json(workspace, cmd, CMD_TIMEOUT_SECS).to_string()
        }
        "git_inspect" => {
            let op = args["op"].as_str().unwrap_or("status");
            let target = args["target"].as_str().unwrap_or("");
            let mut cmd = Command::new("git");
            match op {
                "status" => {
                    cmd.args(["status", "--short", "--branch"]);
                }
                "diff" => {
                    cmd.args(["diff"]);
                    if !target.is_empty() {
                        cmd.arg(target);
                    }
                }
                "log" => {
                    cmd.args(["log", "-n", "12", "--oneline"]);
                }
                "show" => {
                    cmd.arg("show");
                    cmd.arg(if target.is_empty() { "HEAD" } else { target });
                }
                _ => return serde_json::json!({ "error": "Unsupported git op" }).to_string(),
            }
            cmd.current_dir(workspace);
            #[cfg(windows)]
            cmd.creation_flags(CREATE_NO_WINDOW);
            match cmd.output() {
                Ok(o) => serde_json::json!({
                    "exit_code": o.status.code().unwrap_or(-1),
                    "stdout": redact_secrets(&String::from_utf8_lossy(&o.stdout)),
                    "stderr": redact_secrets(&String::from_utf8_lossy(&o.stderr))
                })
                .to_string(),
                Err(e) => serde_json::json!({ "error": e.to_string() }).to_string(),
            }
        }
        "ssdiag_inventory" => {
            #[cfg(windows)]
            {
                let mut cmd = Command::new("ssdiag-x86_64-windows.exe");
                cmd.arg("--inventory").current_dir(workspace);
                cmd.creation_flags(CREATE_NO_WINDOW);
                match cmd.output() {
                    Ok(o) => serde_json::json!({
                        "exit_code": o.status.code().unwrap_or(-1),
                        "output": redact_secrets(&String::from_utf8_lossy(&o.stdout)),
                        "stderr": redact_secrets(&String::from_utf8_lossy(&o.stderr))
                    })
                    .to_string(),
                    Err(e) => serde_json::json!({
                        "error": format!("Could not run ssdiag-x86_64-windows.exe: {e}")
                    })
                    .to_string(),
                }
            }
            #[cfg(not(windows))]
            {
                let _ = workspace;
                serde_json::json!({ "error": "ssdiag_inventory is only available on Windows" })
                    .to_string()
            }
        }
        "start_job" => {
            let command = args["command"].as_str().unwrap_or("");
            tools_extra::start_job(workspace, command).to_string()
        }
        "poll_job" => {
            let job_id = args["job_id"].as_u64().unwrap_or(0);
            tools_extra::poll_job(job_id).to_string()
        }
        "cancel_job" => {
            let job_id = args["job_id"].as_u64().unwrap_or(0);
            tools_extra::cancel_job(job_id).to_string()
        }
        "eval_math" => {
            let expr = args["expression"].as_str().unwrap_or("");
            tools_extra::eval_math(expr).to_string()
        }
        "inspect_csv" => {
            let rel = args["path"].as_str().unwrap_or("");
            tools_extra::inspect_csv(workspace, rel).to_string()
        }
        "validate_latex" => {
            let latex = args["latex"].as_str().unwrap_or("");
            tools_extra::validate_latex(latex).to_string()
        }
        "run_python_calc" => {
            let code = args["code"].as_str().unwrap_or("");
            let tmp = std::env::temp_dir().join(format!(
                "llm_hub_calc_{}.py",
                storage::now_unix_millis()
            ));
            if let Err(e) = std::fs::write(&tmp, code) {
                return serde_json::json!({ "error": e.to_string() }).to_string();
            }
            #[cfg(windows)]
            let cmd = format!("python \"{}\"", tmp.to_string_lossy());
            #[cfg(not(windows))]
            let cmd = format!("python3 \"{}\" || python \"{}\"", tmp.to_string_lossy(), tmp.to_string_lossy());
            let res = run_powershell_json(&std::env::temp_dir(), &cmd, CMD_TIMEOUT_SECS);
            let _ = std::fs::remove_file(&tmp);
            res.to_string()
        }
        "get_system_stats" => {
            let snap = stats.lock().map(|s| s.clone()).unwrap_or_default();
            serde_json::json!({
                "ram_used_gb": (snap.ram_used_gb * 100.0).round() / 100.0,
                "ram_total_gb": (snap.ram_total_gb * 100.0).round() / 100.0,
                "gpu_info": snap.gpu_info,
                "loaded_models": snap.loaded_models,
                "ollama_online": snap.ollama_online
            })
            .to_string()
        }
        "get_current_time" => {
            let secs = storage::now_unix_secs();
            serde_json::json!({
                "utc": storage::format_unix_utc(secs),
                "unix_secs": secs
            })
            .to_string()
        }
        "memory_read" => {
            let scope = args["scope"].as_str().unwrap_or("workspace");
            tools_extra::memory_read(workspace, scope).to_string()
        }
        "memory_write" => {
            let scope = args["scope"].as_str().unwrap_or("workspace");
            let content = args["content"].as_str().unwrap_or("");
            let append = args["append"].as_bool().unwrap_or(true);
            tools_extra::memory_write(workspace, scope, content, append).to_string()
        }
        "search_chat_history" => {
            let query = args["query"].as_str().unwrap_or("");
            let limit = args["limit"].as_u64().unwrap_or(5) as usize;
            tools_extra::search_chat_history(query, limit).to_string()
        }
        "semantic_search" => {
            let query = args["query"].as_str().unwrap_or("");
            let top_k = args["top_k"].as_u64().unwrap_or(5) as usize;
            tools_extra::semantic_search(workspace, query, top_k).to_string()
        }
        "read_clipboard" => match arboard::Clipboard::new() {
            Ok(mut cb) => {
                if let Ok(txt) = cb.get_text() {
                    serde_json::json!({
                        "kind": "text",
                        "content": wrap_untrusted("clipboard", &truncate_chars(&txt, 2500))
                    })
                    .to_string()
                } else if let Ok(img) = cb.get_image() {
                    let mut png_bytes = Vec::new();
                    let _ = PngEncoder::new(&mut png_bytes).write_image(
                        &img.bytes,
                        img.width as u32,
                        img.height as u32,
                        ExtendedColorType::Rgba8,
                    );
                    serde_json::json!({
                        "kind": "image_png_base64",
                        "width": img.width,
                        "height": img.height,
                        "base64_prefix": truncate_chars(&B64.encode(&png_bytes), 400)
                    })
                    .to_string()
                } else {
                    serde_json::json!({ "empty": true }).to_string()
                }
            }
            Err(e) => serde_json::json!({ "error": e.to_string() }).to_string(),
        },
        "web_search" => {
            let query = args["query"].as_str().unwrap_or("");
            let max_r = args["max_results"].as_u64().unwrap_or(5) as usize;
            tools_extra::web_search(query, max_r, ollama_api_key).to_string()
        }
        "fetch_page" => {
            let url = args["url"].as_str().unwrap_or("");
            tools_extra::fetch_page(url).to_string()
        }
        other => serde_json::json!({ "error": format!("Unknown tool '{other}'") }).to_string(),
    }
}

pub fn run_powershell_with_timeout(workspace: &Path, command: &str, timeout_secs: u64) -> String {
    let v = run_powershell_json(workspace, command, timeout_secs);
    format!(
        "Exit code: {}\nSTDOUT:\n{}\nSTDERR:\n{}",
        v["exit_code"].as_i64().unwrap_or(-1),
        v["stdout"].as_str().unwrap_or(""),
        v["stderr"].as_str().unwrap_or("")
    )
}

fn run_powershell_json(workspace: &Path, command: &str, timeout_secs: u64) -> serde_json::Value {
    #[cfg(windows)]
    let mut cmd = {
        let mut c = Command::new("powershell.exe");
        c.args(["-NoProfile", "-NonInteractive", "-Command", command]);
        c.creation_flags(CREATE_NO_WINDOW);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = Command::new("sh");
        c.args(["-c", command]);
        c
    };
    cmd.current_dir(workspace)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return serde_json::json!({ "exit_code": -1, "error": e.to_string() }),
    };

    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stdout {
            let _ = s.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).to_string()
    });
    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr {
            let _ = s.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).to_string()
    });

    let start = Instant::now();
    let mut timed_out = false;
    let status_code = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st.code().unwrap_or(-1),
            Ok(None) => {
                if start.elapsed() >= Duration::from_secs(timeout_secs) {
                    timed_out = true;
                    tools_extra::kill_process_tree(pid);
                    let _ = child.kill();
                    let _ = child.wait();
                    break -1;
                }
                thread::sleep(Duration::from_millis(50));
            }
            Err(_) => break -1,
        }
    };

    let out_str = redact_secrets(out_handle.join().unwrap_or_default().trim_end());
    let err_str = redact_secrets(err_handle.join().unwrap_or_default().trim_end());

    serde_json::json!({
        "exit_code": status_code,
        "timed_out": timed_out,
        "stdout": truncate_chars(&out_str, 2200),
        "stderr": truncate_chars(&err_str, 1000)
    })
}

pub fn needs_user_approval(name: &str) -> bool {
    matches!(
        name,
        "write_file"
            | "edit_file"
            | "move_or_delete"
            | "run_powershell"
            | "run_cmd"
            | "run_checks"
            | "start_job"
            | "run_python_calc"
            | "memory_write"
            | "read_clipboard"
            | "web_search"
            | "fetch_page"
    )
}

#[allow(clippy::too_many_arguments)]
pub fn send_agent_chat_async(
    chat_id: String,
    active_model: String,
    prof: ModelProfile,
    base_system_prompt: String,
    history: Vec<ChatMsg>,
    prev_model: Option<String>,
    workspace: PathBuf,
    loadout: ToolLoadout,
    allow_web: bool,
    ollama_api_key: String,
    max_steps: usize,
    stats: Arc<Mutex<SystemStats>>,
    tx: Sender<WorkerEvent>,
    cancel: Arc<AtomicBool>,
    egui_ctx: egui::Context,
) {
    thread::spawn(move || {
        let client = ollama::build_http_client(None);

        if let Some(old) = prev_model {
            let _ = tx.send(WorkerEvent::Unloading(old.clone()));
            egui_ctx.request_repaint();
            ollama::unload_model_sync(&client, &old);
        }

        let _ = tx.send(WorkerEvent::Loading(active_model.clone()));
        egui_ctx.request_repaint();

        // Keep static rules & AGENTS.md at the front for Ollama KV prefix cache stability.
        let mut sys = base_system_prompt;
        if !sys.trim().is_empty() {
            sys.push_str("\n\n");
        }
        sys.push_str(&format!(
            "Workspace root: '{}'. Inspect before editing, use offered tools only, and keep edits minimal.",
            workspace.display()
        ));
        if let Some(agents_md) = load_agents_md(&workspace) {
            sys.push_str("\n\nProject AGENTS.md:\n");
            sys.push_str(&agents_md);
        }
        // Day-granularity date at the tail preserves KV prefix cache all day and prevents false future-date refusals.
        let date_only = storage::today_utc_date();
        sys.push_str(&format!(
            "\n\nToday's date (UTC): {date_only}. Years up to and including {} are current/past, never future.",
            &date_only[..4.min(date_only.len())]
        ));

        let messages = ollama::build_api_messages(&sys, &history);
        let tools = tool_schemas_for(loadout, allow_web);
        let options = serde_json::json!({
            "num_gpu": if prof.use_gpu { 99 } else { 0 },
            "num_ctx": prof.num_ctx,
            "num_thread": prof.num_thread,
            "temperature": prof.temperature,
            "top_p": prof.top_p,
            "repeat_penalty": prof.repeat_penalty,
            "presence_penalty": prof.presence_penalty,
            "num_predict": prof.num_predict
        });

        run_agent_loop(
            &client,
            &chat_id,
            &active_model,
            &prof,
            &workspace,
            messages,
            &tools,
            &options,
            max_steps.clamp(1, 20),
            &ollama_api_key,
            &stats,
            &cancel,
            &tx,
            &egui_ctx,
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn run_agent_loop(
    client: &reqwest::blocking::Client,
    chat_id: &str,
    model: &str,
    prof: &ModelProfile,
    workspace: &Path,
    mut messages: Vec<serde_json::Value>,
    tools: &serde_json::Value,
    options: &serde_json::Value,
    max_steps: usize,
    ollama_api_key: &str,
    stats: &Arc<Mutex<SystemStats>>,
    cancel: &AtomicBool,
    tx: &Sender<WorkerEvent>,
    egui_ctx: &egui::Context,
) {
    let mut got_first = false;
    let mut total_eval_tokens = 0u64;
    let mut total_eval_ns = 0u64;
    let mut last_prompt_tokens = 0u64;
    let mut last_cached_tokens = 0u64;
    let mut first_load_secs: Option<f32> = None;
    let mut last_call_sig: Option<String> = None;
    let mut undo_log: Vec<UndoEntry> = Vec::new();
    let mut telemetry = AgentTelemetry {
        step: 0,
        max_steps,
        tool_tokens: 0,
        dup_blocked: 0,
    };

    for step in 0..max_steps {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        telemetry.step = step + 1;
        let _ = tx.send(WorkerEvent::AgentTelemetry(telemetry.clone()));

        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "tools": tools,
            "options": options,
            "stream": true,
            "keep_alive": "5m"
        });
        match prof.think_mode {
            crate::types::ThinkMode::On => body["think"] = serde_json::json!(true),
            crate::types::ThinkMode::Off => body["think"] = serde_json::json!(false),
            crate::types::ThinkMode::Default => {}
        }

        append_ledger(
            chat_id,
            &serde_json::json!({
                "ts": storage::now_unix_secs(),
                "event": "request",
                "step": step + 1,
                "model": model,
                "message_count": messages.len()
            }),
        );

        let base_url = ollama::api_base();
        let resp = match client.post(format!("{base_url}/api/chat")).json(&body).send() {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                let status = r.status();
                let txt = r.text().unwrap_or_default();
                let _ = tx.send(WorkerEvent::Error(format!("HTTP {status}: {txt}")));
                egui_ctx.request_repaint();
                return;
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Error(format!(
                    "Could not reach Ollama at {base_url}: {e}"
                )));
                egui_ctx.request_repaint();
                return;
            }
        };

        let mut thinking = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<serde_json::Value> = Vec::new();

        for line in BufReader::new(resp).lines().flatten() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            let msg = &val["message"];
            if let Some(th) = msg["thinking"].as_str().filter(|s| !s.is_empty()) {
                if !got_first {
                    got_first = true;
                    let _ = tx.send(WorkerEvent::FirstToken);
                }
                thinking.push_str(th);
                let _ = tx.send(WorkerEvent::ThinkingToken(th.to_string()));
                egui_ctx.request_repaint();
            }
            if let Some(tok) = msg["content"].as_str().filter(|s| !s.is_empty()) {
                if !got_first {
                    got_first = true;
                    let _ = tx.send(WorkerEvent::FirstToken);
                }
                content.push_str(tok);
                let _ = tx.send(WorkerEvent::Token(tok.to_string()));
                egui_ctx.request_repaint();
            }
            if let Some(arr) = msg["tool_calls"].as_array() {
                if !got_first && !arr.is_empty() {
                    got_first = true;
                    let _ = tx.send(WorkerEvent::FirstToken);
                }
                tool_calls.extend(arr.iter().cloned());
            }
            if val["done"].as_bool() == Some(true) {
                let eval_c = val["eval_count"].as_u64().unwrap_or(0);
                let eval_d = val["eval_duration"].as_u64().unwrap_or(0);
                let done_reason = val["done_reason"].as_str().unwrap_or("stop").to_string();
                total_eval_tokens += eval_c;
                total_eval_ns += eval_d;
                last_prompt_tokens = val["prompt_eval_count"].as_u64().unwrap_or(last_prompt_tokens);
                last_cached_tokens = val["prompt_eval_cached_count"].as_u64().unwrap_or(0);
                if first_load_secs.is_none() {
                    let load_ns = val["load_duration"].as_u64().unwrap_or(0);
                    if load_ns > 500_000_000 {
                        first_load_secs = Some(load_ns as f32 / 1e9);
                    }
                }
                append_ledger(
                    chat_id,
                    &serde_json::json!({
                        "ts": storage::now_unix_secs(),
                        "event": "response",
                        "step": step + 1,
                        "eval_count": eval_c,
                        "prompt_eval_count": last_prompt_tokens,
                        "prompt_eval_cached_count": last_cached_tokens,
                        "done_reason": done_reason,
                        "tool_calls": tool_calls.len()
                    }),
                );
                break;
            }
        }

        let mut assistant_msg = serde_json::json!({
            "role": "assistant",
            "content": content,
        });
        if prof.keep_thinking_in_tool_loop && !thinking.is_empty() {
            assistant_msg["thinking"] = serde_json::json!(thinking);
        }
        if !tool_calls.is_empty() {
            assistant_msg["tool_calls"] = serde_json::json!(tool_calls);
        }
        messages.push(assistant_msg);

        if tool_calls.is_empty() || cancel.load(Ordering::Relaxed) {
            break;
        }

        for call in tool_calls {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let name = call["function"]["name"].as_str().unwrap_or("unknown");
            let norm_args = normalize_args(&call["function"]["arguments"]);
            let sig = format!("{name}:{}", norm_args);

            let result = if let Err(val_err) = validate_tool_call(tools, name, &norm_args) {
                serde_json::json!({ "error": val_err }).to_string()
            } else if last_call_sig.as_deref() == Some(sig.as_str()) {
                telemetry.dup_blocked += 1;
                let _ = tx.send(WorkerEvent::AgentTelemetry(telemetry.clone()));
                serde_json::json!({
                    "error": "Duplicate consecutive tool call skipped. Use the previous output or try a different step."
                })
                .to_string()
            } else {
                last_call_sig = Some(sig);
                let gated = needs_user_approval(name);
                let _ = tx.send(WorkerEvent::ToolActivity(format!(
                    "Step {}/{}: {}{}",
                    step + 1,
                    max_steps,
                    name,
                    if gated { " (awaiting approval)" } else { "" }
                )));
                egui_ctx.request_repaint();

                if gated {
                    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                    let pretty = serde_json::to_string_pretty(&norm_args)
                        .unwrap_or_else(|_| norm_args.to_string());
                    let diff_preview = build_diff_for_approval(workspace, name, &norm_args);
                    let _ = tx.send(WorkerEvent::ApprovalNeeded(ApprovalRequest {
                        tool_name: name.to_string(),
                        args_pretty: pretty,
                        diff_preview,
                        reply_tx,
                    }));
                    egui_ctx.request_repaint();

                    match reply_rx.recv() {
                        Ok(ToolDecision::Approve) => {
                            let _ = tx.send(WorkerEvent::ToolActivity(format!("Running {name}…")));
                            egui_ctx.request_repaint();
                            record_undo_snapshot(workspace, name, &norm_args, &mut undo_log);
                            execute_tool(workspace, name, &norm_args, stats, ollama_api_key)
                        }
                        Ok(ToolDecision::Deny(reason)) => {
                            serde_json::json!({ "denied": true, "reason": reason }).to_string()
                        }
                        Err(_) => {
                            serde_json::json!({ "error": "Approval cancelled" }).to_string()
                        }
                    }
                } else {
                    execute_tool(workspace, name, &norm_args, stats, ollama_api_key)
                }
            };

            let truncated = redact_secrets(&truncate_chars(&result, MAX_TOOL_OUTPUT_CHARS));
            telemetry.tool_tokens += attachments::estimate_tokens(&truncated);
            let _ = tx.send(WorkerEvent::AgentTelemetry(telemetry.clone()));

            append_ledger(
                chat_id,
                &serde_json::json!({
                    "ts": storage::now_unix_secs(),
                    "event": "tool_result",
                    "step": step + 1,
                    "tool": name,
                    "args": norm_args,
                    "result": truncated
                }),
            );

            let _ = tx.send(WorkerEvent::ThinkingToken(format!(
                "\n[tool:{name}]\n{}\n",
                truncate_chars(&truncated, 450)
            )));
            egui_ctx.request_repaint();

            messages.push(serde_json::json!({
                "role": "tool",
                "tool_name": name,
                "content": truncated,
            }));
        }

        if step + 1 == max_steps {
            let _ = tx.send(WorkerEvent::Token(format!(
                "\n\n[Reached max_steps={max_steps} tool limit]"
            )));
        }
    }

    if !undo_log.is_empty() {
        let _ = tx.send(WorkerEvent::UndoRecorded(undo_log));
    }

    let dur_s = (total_eval_ns as f64 / 1e9).max(0.001);
    let _ = tx.send(WorkerEvent::Done {
        model: model.to_string(),
        tok_s: total_eval_tokens as f64 / dur_s,
        tokens: total_eval_tokens,
        prompt_tokens: last_prompt_tokens,
        cached_tokens: last_cached_tokens,
        ctx_limit: prof.num_ctx,
        load_secs: first_load_secs,
    });
    egui_ctx.request_repaint();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_resolve_blocks_escapes_and_allows_local() {
        let root = std::env::temp_dir().join("llm_hub_safe_resolve_test");
        let _ = std::fs::create_dir_all(root.join("sub"));
        assert!(safe_resolve(&root, "../secret.txt").is_err());
        assert!(safe_resolve(&root, "C:\\Windows\\System32").is_err());
        assert!(safe_resolve(&root, "sub/new_file.txt").is_ok());
        assert!(safe_resolve(&root, ".").is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn truncate_chars_caps_output() {
        assert_eq!(truncate_chars("abc", 5), "abc");
        let t = truncate_chars("abcdef", 3);
        assert!(t.starts_with("abc\n...[truncated]"));
    }

    #[test]
    fn eval_math_tool_executes_via_loadout() {
        let schemas = tool_schemas_for(ToolLoadout::MathsData, false);
        let args = serde_json::json!({ "expression": "sin(0) + 2^3" });
        assert!(validate_tool_call(&schemas, "eval_math", &args).is_ok());
        let stats = Arc::new(Mutex::new(SystemStats::default()));
        let res = execute_tool(Path::new("."), "eval_math", &args, &stats, "");
        assert!(res.contains("8"));
    }
}
