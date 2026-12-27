use crate::agent::{safe_resolve, truncate_chars};
use crate::ollama;
use crate::safety::{redact_secrets, wrap_untrusted};
use crate::storage;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

// --- 1. Deterministic Pure-Rust Math Evaluator ---

#[derive(Clone, Debug)]
enum Tok {
    Num(f64),
    Ident(String),
    Op(String),
    LParen,
    RParen,
    Comma,
}

fn tokenize_math(expr: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit())
        {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_digit() || chars[i] == '.' || chars[i] == 'e' || chars[i] == 'E')
            {
                if (chars[i] == 'e' || chars[i] == 'E')
                    && i + 1 < chars.len()
                    && (chars[i + 1] == '+' || chars[i + 1] == '-')
                {
                    i += 2;
                    continue;
                }
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            let v: f64 = s.parse().map_err(|_| format!("Invalid number '{s}'"))?;
            out.push(Tok::Num(v));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            out.push(Tok::Ident(s.to_ascii_lowercase()));
            continue;
        }
        if c == '(' {
            out.push(Tok::LParen);
            i += 1;
        } else if c == ')' {
            out.push(Tok::RParen);
            i += 1;
        } else if c == ',' {
            out.push(Tok::Comma);
            i += 1;
        } else if i + 1 < chars.len()
            && matches!(
                (c, chars[i + 1]),
                ('=', '=') | ('!', '=') | ('<', '=') | ('>', '=')
            )
        {
            out.push(Tok::Op(format!("{}{}", c, chars[i + 1])));
            i += 2;
        } else if matches!(c, '+' | '-' | '*' | '/' | '%' | '^' | '<' | '>') {
            out.push(Tok::Op(c.to_string()));
            i += 1;
        } else {
            return Err(format!("Unexpected character '{c}' in expression"));
        }
    }
    Ok(out)
}

struct MathParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl MathParser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn parse_cmp(&mut self) -> Result<f64, String> {
        let lhs = self.parse_add()?;
        if let Some(Tok::Op(op)) = self.peek().cloned() {
            if matches!(op.as_str(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
                self.next();
                let rhs = self.parse_add()?;
                let res = match op.as_str() {
                    "==" => (lhs - rhs).abs() < 1e-12,
                    "!=" => (lhs - rhs).abs() >= 1e-12,
                    "<" => lhs < rhs,
                    "<=" => lhs <= rhs,
                    ">" => lhs > rhs,
                    ">=" => lhs >= rhs,
                    _ => false,
                };
                return Ok(if res { 1.0 } else { 0.0 });
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<f64, String> {
        let mut val = self.parse_mul()?;
        while let Some(Tok::Op(op)) = self.peek().cloned() {
            if op == "+" || op == "-" {
                self.next();
                let rhs = self.parse_mul()?;
                val = if op == "+" { val + rhs } else { val - rhs };
            } else {
                break;
            }
        }
        Ok(val)
    }

    fn parse_mul(&mut self) -> Result<f64, String> {
        let mut val = self.parse_pow()?;
        while let Some(Tok::Op(op)) = self.peek().cloned() {
            if op == "*" || op == "/" || op == "%" {
                self.next();
                let rhs = self.parse_pow()?;
                val = match op.as_str() {
                    "*" => val * rhs,
                    "/" => {
                        if rhs == 0.0 {
                            return Err("Division by zero".into());
                        }
                        val / rhs
                    }
                    _ => val % rhs,
                };
            } else {
                break;
            }
        }
        Ok(val)
    }

    fn parse_pow(&mut self) -> Result<f64, String> {
        let base = self.parse_unary()?;
        if let Some(Tok::Op(op)) = self.peek().cloned() {
            if op == "^" {
                self.next();
                let exp = self.parse_pow()?;
                return Ok(base.powf(exp));
            }
        }
        Ok(base)
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        if let Some(Tok::Op(op)) = self.peek().cloned() {
            if op == "-" {
                self.next();
                return Ok(-self.parse_unary()?);
            }
            if op == "+" {
                self.next();
                return self.parse_unary();
            }
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.next() {
            Some(Tok::Num(n)) => Ok(n),
            Some(Tok::LParen) => {
                let v = self.parse_cmp()?;
                match self.next() {
                    Some(Tok::RParen) => Ok(v),
                    _ => Err("Missing closing ')'".into()),
                }
            }
            Some(Tok::Ident(name)) => {
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_cmp()?);
                            match self.peek() {
                                Some(Tok::Comma) => {
                                    self.next();
                                }
                                Some(Tok::RParen) => break,
                                _ => return Err(format!("Malformed args for '{name}'")),
                            }
                        }
                    }
                    self.next();
                    eval_math_fn(&name, &args)
                } else {
                    match name.as_str() {
                        "pi" => Ok(std::f64::consts::PI),
                        "e" => Ok(std::f64::consts::E),
                        "tau" => Ok(std::f64::consts::TAU),
                        _ => Err(format!("Unknown identifier '{name}'")),
                    }
                }
            }
            _ => Err("Unexpected end of expression".into()),
        }
    }
}

fn eval_math_fn(name: &str, args: &[f64]) -> Result<f64, String> {
    let one = || -> Result<f64, String> {
        args.first()
            .copied()
            .filter(|_| args.len() == 1)
            .ok_or_else(|| format!("'{name}' takes 1 argument"))
    };
    match name {
        "sin" => Ok(one()?.sin()),
        "cos" => Ok(one()?.cos()),
        "tan" => Ok(one()?.tan()),
        "asin" => Ok(one()?.asin()),
        "acos" => Ok(one()?.acos()),
        "atan" => Ok(one()?.atan()),
        "sqrt" => Ok(one()?.sqrt()),
        "abs" => Ok(one()?.abs()),
        "ln" => Ok(one()?.ln()),
        "log" | "log10" => Ok(one()?.log10()),
        "log2" => Ok(one()?.log2()),
        "exp" => Ok(one()?.exp()),
        "floor" => Ok(one()?.floor()),
        "ceil" => Ok(one()?.ceil()),
        "round" => Ok(one()?.round()),
        "min" if args.len() == 2 => Ok(args[0].min(args[1])),
        "max" if args.len() == 2 => Ok(args[0].max(args[1])),
        "pow" if args.len() == 2 => Ok(args[0].powf(args[1])),
        _ => Err(format!("Unknown function '{name}' or wrong arg count")),
    }
}

pub fn eval_math(expr: &str) -> serde_json::Value {
    match tokenize_math(expr).and_then(|toks| {
        let mut p = MathParser { toks, pos: 0 };
        let v = p.parse_cmp()?;
        if p.pos < p.toks.len() {
            return Err("Trailing tokens in expression".into());
        }
        Ok(v)
    }) {
        Ok(v) => serde_json::json!({ "expression": expr, "result": v }),
        Err(e) => serde_json::json!({ "expression": expr, "error": e }),
    }
}

// --- 2. CSV Inspector ---

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if in_quotes {
            if c == '"' {
                if i + 1 < chars.len() && chars[i + 1] == '"' {
                    cur.push('"');
                    i += 2;
                    continue;
                }
                in_quotes = false;
            } else {
                cur.push(c);
            }
        } else if c == '"' {
            in_quotes = true;
        } else if c == ',' {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
        i += 1;
    }
    fields.push(cur.trim().to_string());
    fields
}

pub fn inspect_csv(workspace: &Path, rel: &str) -> serde_json::Value {
    let target = match safe_resolve(workspace, rel) {
        Ok(p) => p,
        Err(e) => return serde_json::json!({ "error": e }),
    };
    let raw = match std::fs::read_to_string(&target) {
        Ok(s) => s,
        Err(e) => return serde_json::json!({ "error": format!("Read error: {e}") }),
    };
    let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
    let Some(header_line) = lines.next() else {
        return serde_json::json!({ "error": "Empty CSV file" });
    };
    let headers = parse_csv_line(header_line);
    let rows: Vec<Vec<String>> = lines.map(parse_csv_line).collect();

    let mut col_stats = Vec::new();
    for (col_idx, name) in headers.iter().enumerate() {
        let mut int_ok = true;
        let mut float_ok = true;
        let mut non_empty = 0usize;
        let mut nums = Vec::new();
        for r in &rows {
            if let Some(cell) = r.get(col_idx) {
                if cell.is_empty() {
                    continue;
                }
                non_empty += 1;
                if cell.parse::<i64>().is_err() {
                    int_ok = false;
                }
                if let Ok(f) = cell.parse::<f64>() {
                    nums.push(f);
                } else {
                    float_ok = false;
                }
            }
        }
        let col_type = if non_empty == 0 {
            "empty"
        } else if int_ok {
            "integer"
        } else if float_ok {
            "float"
        } else {
            "text"
        };
        let mut info = serde_json::json!({
            "column": name,
            "type": col_type,
            "non_empty": non_empty
        });
        if float_ok && !nums.is_empty() {
            let min = nums.iter().copied().fold(f64::INFINITY, f64::min);
            let max = nums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mean = nums.iter().sum::<f64>() / nums.len() as f64;
            info["min"] = serde_json::json!(min);
            info["max"] = serde_json::json!(max);
            info["mean"] = serde_json::json!((mean * 1000.0).round() / 1000.0);
        }
        col_stats.push(info);
    }

    let head: Vec<Vec<String>> = rows.iter().take(5).cloned().collect();
    let tail: Vec<Vec<String>> = if rows.len() > 5 {
        rows.iter().rev().take(3).rev().cloned().collect()
    } else {
        Vec::new()
    };

    serde_json::json!({
        "path": rel,
        "row_count": rows.len(),
        "columns": col_stats,
        "head": head,
        "tail": tail
    })
}

// --- 3. LaTeX Validator ---

pub fn validate_latex(text: &str) -> serde_json::Value {
    let mut errors = Vec::new();
    let mut brace_depth = 0i32;
    let mut env_stack: Vec<(String, usize)> = Vec::new();
    let env_re = Regex::new(r"\\(begin|end)\{([A-Za-z0-9_*]+)\}").unwrap();

    for (line_idx, line) in text.lines().enumerate() {
        let ln = line_idx + 1;
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if chars[i] == '\\' {
                i += 2;
                continue;
            }
            if chars[i] == '{' {
                brace_depth += 1;
            } else if chars[i] == '}' {
                brace_depth -= 1;
                if brace_depth < 0 {
                    errors.push(format!("Line {ln}: unmatched closing '}}'"));
                    brace_depth = 0;
                }
            }
            i += 1;
        }

        for cap in env_re.captures_iter(line) {
            let kind = &cap[1];
            let env = cap[2].to_string();
            if kind == "begin" {
                env_stack.push((env, ln));
            } else if let Some((open_env, open_ln)) = env_stack.pop() {
                if open_env != env {
                    errors.push(format!(
                        "Line {ln}: \\end{{{env}}} does not match \\begin{{{open_env}}} from line {open_ln}"
                    ));
                }
            } else {
                errors.push(format!("Line {ln}: stray \\end{{{env}}}"));
            }
        }
    }

    if brace_depth > 0 {
        errors.push(format!("Unclosed '{{' (depth {brace_depth} at EOF)"));
    }
    for (env, ln) in env_stack {
        errors.push(format!("Unclosed \\begin{{{env}}} opened at line {ln}"));
    }

    let dd_count = text.matches("$$").count();
    if dd_count % 2 != 0 {
        errors.push("Unmatched '$$' display math delimiter".into());
    }

    serde_json::json!({
        "valid": errors.is_empty(),
        "errors": errors
    })
}

// --- 4. Persistent Hub Memory ---

#[derive(Default, Serialize, Deserialize)]
struct HubMemory {
    global: String,
    workspaces: HashMap<String, String>,
}

fn memory_path() -> PathBuf {
    storage::app_base_dir().join("llm_hub_memory.json")
}

fn load_memory() -> HubMemory {
    std::fs::read_to_string(memory_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_memory(mem: &HubMemory) -> Result<(), String> {
    let json = serde_json::to_string_pretty(mem).map_err(|e| e.to_string())?;
    std::fs::write(memory_path(), json).map_err(|e| e.to_string())
}

pub fn memory_read(workspace: &Path, scope: &str) -> serde_json::Value {
    let mem = load_memory();
    let key = workspace.to_string_lossy().to_string();
    let content = if scope == "global" {
        mem.global
    } else {
        mem.workspaces.get(&key).cloned().unwrap_or_default()
    };
    serde_json::json!({ "scope": scope, "content": content })
}

pub fn memory_write(workspace: &Path, scope: &str, content: &str, append: bool) -> serde_json::Value {
    let mut mem = load_memory();
    let key = workspace.to_string_lossy().to_string();
    let updated = if scope == "global" {
        if append && !mem.global.is_empty() {
            format!("{}\n{}", mem.global.trim_end(), content)
        } else {
            content.to_string()
        }
    } else {
        let prev = mem.workspaces.get(&key).cloned().unwrap_or_default();
        if append && !prev.is_empty() {
            format!("{}\n{}", prev.trim_end(), content)
        } else {
            content.to_string()
        }
    };
    let capped = truncate_chars(&updated, 4000);
    if scope == "global" {
        mem.global = capped.clone();
    } else {
        mem.workspaces.insert(key, capped.clone());
    }
    match save_memory(&mem) {
        Ok(_) => serde_json::json!({ "saved": true, "scope": scope, "chars": capped.len() }),
        Err(e) => serde_json::json!({ "error": e }),
    }
}

// --- 5. Search Saved Chat History ---

pub fn search_chat_history(query: &str, limit: usize) -> serde_json::Value {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return serde_json::json!({ "error": "Empty query" });
    }
    let sessions = storage::load_all_sessions();
    let mut hits = Vec::new();
    for s in sessions {
        for (idx, m) in s.messages.iter().enumerate() {
            if let Some(pos) = m.content.to_lowercase().find(&q) {
                let start = pos.saturating_sub(60);
                let snippet: String = m.content.chars().skip(start).take(220).collect();
                hits.push(serde_json::json!({
                    "chat_id": s.id,
                    "title": s.title,
                    "msg_idx": idx,
                    "role": m.role,
                    "snippet": snippet
                }));
                if hits.len() >= limit.clamp(1, 12) {
                    return serde_json::json!({ "query": query, "matches": hits });
                }
            }
        }
    }
    serde_json::json!({ "query": query, "matches": hits })
}

// --- 6. Hybrid Semantic + Keyword Local RAG ---

fn cosine_dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn fetch_embeddings(texts: &[String]) -> Option<Vec<Vec<f32>>> {
    let client = ollama::build_http_client(Some(Duration::from_secs(8)));
    for model in ["nomic-embed-text", "embeddinggemma", "all-minilm"] {
        let body = serde_json::json!({ "model": model, "input": texts });
        if let Ok(resp) = client
            .post(format!("{}/api/embed", ollama::api_base()))
            .json(&body)
            .send()
        {
            if resp.status().is_success() {
                if let Ok(v) = resp.json::<serde_json::Value>() {
                    if let Some(arr) = v["embeddings"].as_array() {
                        let vecs: Vec<Vec<f32>> = arr
                            .iter()
                            .filter_map(|e| {
                                e.as_array().map(|nums| {
                                    nums.iter()
                                        .filter_map(|n| n.as_f64().map(|f| f as f32))
                                        .collect()
                                })
                            })
                            .collect();
                        if vecs.len() == texts.len() {
                            return Some(vecs);
                        }
                    }
                }
            }
        }
    }
    None
}

pub fn semantic_search(workspace: &Path, query: &str, top_k: usize) -> serde_json::Value {
    let mut chunks: Vec<(String, usize, String, usize)> = Vec::new();
    let terms: Vec<String> = query
        .split_whitespace()
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| s.len() >= 2)
        .collect();

    let mut stack = vec![workspace.to_path_buf()];
    let mut files_seen = 0usize;
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if p.is_dir() {
                if !matches!(
                    name.as_str(),
                    ".git" | "target" | "node_modules" | ".llm_trash" | "assets"
                ) {
                    stack.push(p);
                }
                continue;
            }
            files_seen += 1;
            if files_seen > 250 {
                break;
            }
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !matches!(
                ext.as_str(),
                "rs" | "py" | "md" | "txt" | "tex" | "toml" | "json" | "ts" | "js" | "csv"
            ) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&p) else {
                continue;
            };
            let rel = p
                .strip_prefix(workspace)
                .unwrap_or(&p)
                .to_string_lossy()
                .to_string();
            let lines: Vec<&str> = text.lines().collect();
            for (i, win) in lines.chunks(30).enumerate() {
                let snippet = win.join("\n");
                let lower = snippet.to_ascii_lowercase();
                let kw_score = terms.iter().filter(|t| lower.contains(t.as_str())).count();
                chunks.push((rel.clone(), i * 30 + 1, snippet, kw_score));
            }
        }
    }

    if chunks.is_empty() {
        return serde_json::json!({ "matches": [], "mode": "empty" });
    }

    // Rank by keyword hits and take top 20 candidates for optional embedding RRF rerank
    let mut kw_ranked: Vec<(usize, usize)> = chunks
        .iter()
        .enumerate()
        .map(|(i, (_, _, _, s))| (i, *s))
        .collect();
    kw_ranked.sort_by(|a, b| b.1.cmp(&a.1));
    let candidates: Vec<usize> = kw_ranked.iter().take(16).map(|(i, _)| *i).collect();

    let mut embed_inputs = vec![query.to_string()];
    for &idx in &candidates {
        embed_inputs.push(truncate_chars(&chunks[idx].2, 700));
    }

    let mut mode = "keyword";
    let mut scored: Vec<(usize, f64)> = candidates
        .iter()
        .enumerate()
        .map(|(rank, &idx)| (idx, 1.0 / (60.0 + rank as f64)))
        .collect();

    if let Some(vecs) = fetch_embeddings(&embed_inputs) {
        mode = "hybrid_rrf";
        let q_vec = &vecs[0];
        let mut vec_ranks: Vec<(usize, f32)> = candidates
            .iter()
            .enumerate()
            .map(|(j, &idx)| (idx, cosine_dot(q_vec, &vecs[j + 1])))
            .collect();
        vec_ranks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (v_rank, (idx, _)) in vec_ranks.iter().enumerate() {
            if let Some(entry) = scored.iter_mut().find(|(i, _)| i == idx) {
                entry.1 += 1.0 / (60.0 + v_rank as f64);
            }
        }
    }

    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let out: Vec<serde_json::Value> = scored
        .into_iter()
        .take(top_k.clamp(1, 8))
        .filter(|(idx, _)| chunks[*idx].3 > 0 || mode == "hybrid_rrf")
        .map(|(idx, rrf)| {
            let (path, start_line, snippet, kw) = &chunks[idx];
            serde_json::json!({
                "path": path,
                "start_line": start_line,
                "kw_hits": kw,
                "rrf_score": (rrf * 10000.0).round() / 10000.0,
                "snippet": redact_secrets(&truncate_chars(snippet, 500))
            })
        })
        .collect();

    serde_json::json!({ "mode": mode, "matches": out })
}

// --- 7. Async Background Jobs (with Windows Process-Tree Kill) ---

struct BgJob {
    command: String,
    pid: u32,
    done: Arc<AtomicBool>,
    output: Arc<Mutex<String>>,
    exit_code: Arc<Mutex<Option<i32>>>,
}

fn job_registry() -> &'static Mutex<HashMap<u64, BgJob>> {
    static REG: OnceLock<Mutex<HashMap<u64, BgJob>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn kill_process_tree(pid: u32) {
    #[cfg(windows)]
    {
        let mut k = Command::new("taskkill");
        k.args(["/F", "/T", "/PID", &pid.to_string()]);
        k.creation_flags(CREATE_NO_WINDOW);
        let _ = k.output();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .output();
    }
}

pub fn start_job(workspace: &Path, command: &str) -> serde_json::Value {
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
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
        Err(e) => return serde_json::json!({ "error": format!("Spawn failed: {e}") }),
    };

    let pid = child.id();
    let job_id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let done = Arc::new(AtomicBool::new(false));
    let output = Arc::new(Mutex::new(String::new()));
    let exit_code = Arc::new(Mutex::new(None));

    let done_bg = Arc::clone(&done);
    let out_bg = Arc::clone(&output);
    let code_bg = Arc::clone(&exit_code);

    thread::spawn(move || {
        let mut stdout = child.stdout.take();
        let mut stderr = child.stderr.take();
        let status = child.wait().ok().and_then(|s| s.code());
        let mut buf = Vec::new();
        if let Some(ref mut s) = stdout {
            let _ = s.read_to_end(&mut buf);
        }
        let mut err_buf = Vec::new();
        if let Some(ref mut s) = stderr {
            let _ = s.read_to_end(&mut err_buf);
        }
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&buf),
            String::from_utf8_lossy(&err_buf)
        );
        if let Ok(mut o) = out_bg.lock() {
            *o = redact_secrets(&truncate_chars(&combined, 3200));
        }
        if let Ok(mut c) = code_bg.lock() {
            *c = status;
        }
        done_bg.store(true, Ordering::Release);
    });

    if let Ok(mut reg) = job_registry().lock() {
        reg.insert(
            job_id,
            BgJob {
                command: command.to_string(),
                pid,
                done,
                output,
                exit_code,
            },
        );
    }

    serde_json::json!({ "job_id": job_id, "pid": pid, "status": "running" })
}

pub fn poll_job(job_id: u64) -> serde_json::Value {
    let Ok(reg) = job_registry().lock() else {
        return serde_json::json!({ "error": "Job registry lock error" });
    };
    let Some(job) = reg.get(&job_id) else {
        return serde_json::json!({ "error": format!("Unknown job_id {job_id}") });
    };
    let is_done = job.done.load(Ordering::Acquire);
    let out = job.output.lock().map(|s| s.clone()).unwrap_or_default();
    let code = job.exit_code.lock().ok().and_then(|c| *c);
    serde_json::json!({
        "job_id": job_id,
        "command": job.command,
        "status": if is_done { "finished" } else { "running" },
        "exit_code": code,
        "output": out
    })
}

pub fn cancel_job(job_id: u64) -> serde_json::Value {
    let Ok(reg) = job_registry().lock() else {
        return serde_json::json!({ "error": "Job registry lock error" });
    };
    let Some(job) = reg.get(&job_id) else {
        return serde_json::json!({ "error": format!("Unknown job_id {job_id}") });
    };
    kill_process_tree(job.pid);
    serde_json::json!({ "job_id": job_id, "cancelled": true })
}

// --- 8. Optional Web Research Tools ---

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else if b == b' ' {
            out.push('+');
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn clean_xml_text(s: &str) -> String {
    let ws_re = Regex::new(r"\s+").unwrap();
    let unescaped = s
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    ws_re.replace_all(&unescaped, " ").trim().to_string()
}

fn parse_arxiv_atom(xml: &str) -> Vec<serde_json::Value> {
    let entry_re = Regex::new(r"(?s)<entry>(.*?)</entry>").unwrap();
    let tag = |name: &str| Regex::new(&format!(r"(?s)<{name}[^>]*>(.*?)</{name}>")).unwrap();
    let title_re = tag("title");
    let id_re = tag("id");
    let sum_re = tag("summary");
    let pub_re = tag("published");
    let auth_re = Regex::new(r"(?s)<author>\s*<name>(.*?)</name>\s*</author>").unwrap();

    let mut out = Vec::new();
    for cap in entry_re.captures_iter(xml) {
        let block = &cap[1];
        let title = title_re
            .captures(block)
            .map(|c| clean_xml_text(&c[1]))
            .unwrap_or_default();
        let url = id_re
            .captures(block)
            .map(|c| clean_xml_text(&c[1]))
            .unwrap_or_default();
        let summary = sum_re
            .captures(block)
            .map(|c| truncate_chars(&clean_xml_text(&c[1]), 320))
            .unwrap_or_default();
        let published = pub_re
            .captures(block)
            .map(|c| clean_xml_text(&c[1]).chars().take(10).collect::<String>())
            .unwrap_or_default();
        let authors: Vec<String> = auth_re
            .captures_iter(block)
            .take(3)
            .map(|c| clean_xml_text(&c[1]))
            .collect();
        if !title.is_empty() && !url.is_empty() {
            out.push(serde_json::json!({
                "source": "arXiv",
                "title": title,
                "url": url,
                "published": published,
                "authors": authors.join(", "),
                "snippet": summary
            }));
        }
    }
    out
}

fn search_arxiv(query: &str, max_results: usize) -> Vec<serde_json::Value> {
    let lower = query.to_ascii_lowercase();
    let wants_recent = lower.contains("2025")
        || lower.contains("2026")
        || lower.contains("recent")
        || lower.contains("latest");
    let keywords: Vec<&str> = query
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
        .filter(|w| {
            let lw = w.to_ascii_lowercase();
            !lw.is_empty()
                && !matches!(
                    lw.as_str(),
                    "paper" | "papers" | "preprint" | "study" | "research" | "from" | "in" | "for"
                        | "the" | "of" | "and" | "or" | "2024" | "2025" | "2026" | "recent"
                        | "latest" | "outlook"
                )
        })
        .collect();
    let clean_q = if keywords.is_empty() {
        query.to_string()
    } else {
        keywords.join(" ")
    };

    let sort_by = if wants_recent { "submittedDate" } else { "relevance" };
    let fetch_n = (max_results * 2).clamp(4, 15);
    let url = format!(
        "https://export.arxiv.org/api/query?search_query=all:{}&start=0&max_results={}&sortBy={}&sortOrder=descending",
        url_encode(&clean_q),
        fetch_n,
        sort_by
    );
    let client = ollama::build_http_client(Some(Duration::from_secs(12)));
    let Ok(resp) = client.get(&url).send() else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let xml = resp.text().unwrap_or_default();
    let all = parse_arxiv_atom(&xml);
    if wants_recent {
        let filtered: Vec<serde_json::Value> = all
            .iter()
            .filter(|item| {
                let p = item["published"].as_str().unwrap_or("");
                p.starts_with("2025") || p.starts_with("2026")
            })
            .take(max_results)
            .cloned()
            .collect();
        if !filtered.is_empty() {
            return filtered;
        }
    }
    all.into_iter().take(max_results).collect()
}

fn search_crossref(query: &str, max_results: usize) -> Vec<serde_json::Value> {
    let lower = query.to_ascii_lowercase();
    let wants_2025_2026 = lower.contains("2025") || lower.contains("2026");
    let clean_q: Vec<&str> = query
        .split_whitespace()
        .filter(|w| !matches!(*w, "2025" | "2026" | "2025/2026" | "paper" | "papers"))
        .collect();
    let q_str = if clean_q.is_empty() {
        query.to_string()
    } else {
        clean_q.join(" ")
    };

    let mut url = format!(
        "https://api.crossref.org/works?query={}&rows={}",
        url_encode(&q_str),
        max_results.clamp(1, 8)
    );
    if wants_2025_2026 {
        url.push_str("&filter=from-pub-date:2025-01-01&sort=published&order=desc");
    }

    let client = ollama::build_http_client(Some(Duration::from_secs(12)));
    let Ok(resp) = client.get(&url).send() else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(v) = resp.json::<serde_json::Value>() else {
        return Vec::new();
    };
    let Some(items) = v["message"]["items"].as_array() else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for item in items {
        let title = item["title"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let url_str = item["URL"]
            .as_str()
            .map(String::from)
            .or_else(|| item["DOI"].as_str().map(|d| format!("https://doi.org/{d}")))
            .unwrap_or_default();
        let venue = item["container-title"]
            .as_array()
            .and_then(|a| a.first())
            .and_then(|t| t.as_str())
            .unwrap_or("");
        let date_parts = item["published"]["date-parts"]
            .as_array()
            .or_else(|| item["published-print"]["date-parts"].as_array())
            .or_else(|| item["created"]["date-parts"].as_array())
            .and_then(|a| a.first())
            .and_then(|p| p.as_array())
            .map(|parts| {
                parts
                    .iter()
                    .filter_map(|n| n.as_u64().map(|x| x.to_string()))
                    .collect::<Vec<_>>()
                    .join("-")
            })
            .unwrap_or_default();
        let authors: Vec<String> = item["author"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .take(3)
                    .filter_map(|a| {
                        let g = a["given"].as_str().unwrap_or("");
                        let f = a["family"].as_str().unwrap_or("");
                        let full = format!("{g} {f}").trim().to_string();
                        if full.is_empty() { None } else { Some(full) }
                    })
                    .collect()
            })
            .unwrap_or_default();
        if !title.is_empty() && !url_str.is_empty() {
            out.push(serde_json::json!({
                "source": "Crossref",
                "title": title,
                "url": url_str,
                "published": date_parts,
                "authors": authors.join(", "),
                "snippet": if venue.is_empty() { "Academic publication".into() } else { format!("Published in {venue}") }
            }));
        }
    }
    out
}

fn search_wikipedia(query: &str, max_results: usize) -> Vec<serde_json::Value> {
    let url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&format=json&srlimit={}",
        url_encode(query),
        max_results.clamp(1, 8)
    );
    let client = ollama::build_http_client(Some(Duration::from_secs(10)));
    let Ok(resp) = client.get(&url).send() else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(v) = resp.json::<serde_json::Value>() else {
        return Vec::new();
    };
    let Some(items) = v["query"]["search"].as_array() else {
        return Vec::new();
    };
    let tag_re = Regex::new(r"<[^>]+>").unwrap();
    items
        .iter()
        .filter_map(|it| {
            let title = it["title"].as_str()?;
            let pageid = it["pageid"].as_u64()?;
            let snip = tag_re.replace_all(it["snippet"].as_str().unwrap_or(""), "");
            Some(serde_json::json!({
                "source": "Wikipedia",
                "title": title,
                "url": format!("https://en.wikipedia.org/?curid={pageid}"),
                "snippet": clean_xml_text(&snip)
            }))
        })
        .collect()
}

pub fn web_search(query: &str, max_results: usize, configured_key: &str) -> serde_json::Value {
    let api_key = if !configured_key.trim().is_empty() {
        Some(configured_key.trim().to_string())
    } else {
        std::env::var("OLLAMA_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
    };

    if let Some(key) = api_key {
        let client = ollama::build_http_client(Some(Duration::from_secs(12)));
        let body = serde_json::json!({
            "query": query,
            "max_results": max_results.clamp(1, 10)
        });
        if let Ok(resp) = client
            .post("https://ollama.com/api/web_search")
            .bearer_auth(key)
            .json(&body)
            .send()
        {
            if resp.status().is_success() {
                if let Ok(v) = resp.json::<serde_json::Value>() {
                    return v;
                }
            }
        }
    }

    // Keyless live fallback: arXiv + Crossref for research/recent papers, Wikipedia for general queries
    let lower = query.to_ascii_lowercase();
    let is_academic = lower.contains("paper")
        || lower.contains("arxiv")
        || lower.contains("preprint")
        || lower.contains("journal")
        || lower.contains("research")
        || lower.contains("study")
        || lower.contains("quant")
        || lower.contains("finance")
        || lower.contains("2025")
        || lower.contains("2026");

    let mut results = Vec::new();
    let cap = max_results.clamp(1, 10);
    if is_academic {
        let arxiv_n = (cap + 1) / 2;
        results.extend(search_arxiv(query, arxiv_n));
        let rem = cap.saturating_sub(results.len()).max(2);
        results.extend(search_crossref(query, rem));
    }
    if results.is_empty() {
        results.extend(search_wikipedia(query, cap));
        if results.is_empty() {
            results.extend(search_arxiv(query, cap));
        }
    }
    results.truncate(cap);

    if results.is_empty() {
        serde_json::json!({
            "provider": "keyless_fallback",
            "query": query,
            "results": [],
            "note": "No results returned from arXiv/Crossref/Wikipedia (check internet access or set OLLAMA_API_KEY)."
        })
    } else {
        serde_json::json!({
            "provider": if is_academic { "arxiv+crossref (no-key)" } else { "wikipedia (no-key)" },
            "query": query,
            "results": results
        })
    }
}

pub fn fetch_page(url: &str) -> serde_json::Value {
    let client = ollama::build_http_client(Some(Duration::from_secs(12)));
    match client.get(url).send() {
        Ok(resp) if resp.status().is_success() => {
            let html = resp.text().unwrap_or_default();
            let script_re = Regex::new(r"(?is)<(script|style)[^>]*>.*?</\1>").unwrap();
            let tag_re = Regex::new(r"(?s)<[^>]+>").unwrap();
            let ws_re = Regex::new(r"\s{2,}").unwrap();
            let stripped = script_re.replace_all(&html, " ");
            let plain = tag_re.replace_all(&stripped, " ");
            let clean = ws_re.replace_all(&plain, " ").trim().to_string();
            let wrapped = wrap_untrusted(url, &truncate_chars(&clean, 2800));
            serde_json::json!({ "url": url, "content": wrapped })
        }
        Ok(resp) => serde_json::json!({ "error": format!("HTTP {}", resp.status()) }),
        Err(e) => serde_json::json!({ "error": e.to_string() }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_math_handles_trig_powers_and_comparisons() {
        let v = eval_math("2 + 3 * 4^2");
        assert_eq!(v["result"].as_f64(), Some(50.0));
        let cmp = eval_math("sqrt(16) == 4");
        assert_eq!(cmp["result"].as_f64(), Some(1.0));
    }

    #[test]
    fn validate_latex_catches_unmatched_env_and_braces() {
        let ok = validate_latex("\\begin{equation} x^2 + \\frac{1}{2} \\end{equation}");
        assert_eq!(ok["valid"].as_bool(), Some(true));
        let bad = validate_latex("\\begin{align} x^2 + {1 \\end{equation}");
        assert_eq!(bad["valid"].as_bool(), Some(false));
    }

    #[test]
    fn parses_arxiv_atom_feed() {
        let sample = r#"<feed><entry>
            <id>https://arxiv.org/abs/2601.12345v1</id>
            <title>Stochastic Volatility in 2026</title>
            <published>2026-01-15T00:00:00Z</published>
            <summary>We study rough volatility models.</summary>
            <author><name>Jane Doe</name></author>
        </entry></feed>"#;
        let parsed = parse_arxiv_atom(sample);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0]["published"].as_str(), Some("2026-01-15"));
        assert_eq!(parsed[0]["authors"].as_str(), Some("Jane Doe"));
    }
}
