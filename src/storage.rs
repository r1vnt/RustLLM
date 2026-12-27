use crate::types::{ChatMsg, ChatSession, SavedConfig};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

const CONFIG_FILE: &str = "llm_hub_config.json";
const CHATS_DIR: &str = "llm_hub_chats";
const EXPORTS_DIR: &str = "llm_hub_exports";

pub fn app_base_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn config_path() -> PathBuf {
    app_base_dir().join(CONFIG_FILE)
}

pub fn chats_dir() -> PathBuf {
    app_base_dir().join(CHATS_DIR)
}

pub fn exports_dir() -> PathBuf {
    app_base_dir().join(EXPORTS_DIR)
}

pub fn load_config() -> SavedConfig {
    std::fs::read_to_string(config_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save_config(cfg: &SavedConfig) {
    if let Ok(json) = serde_json::to_string_pretty(cfg) {
        let _ = std::fs::write(config_path(), json);
    }
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn now_unix_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

pub fn new_session_id() -> String {
    format!("chat_{}", now_unix_millis())
}

pub fn derive_title(messages: &[ChatMsg]) -> String {
    for m in messages {
        if m.role == "user" {
            let line = m.content.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                let mut out: String = trimmed.chars().take(48).collect();
                if trimmed.chars().count() > 48 {
                    out.push('…');
                }
                return out;
            }
        }
    }
    "New Chat".to_string()
}

pub fn save_session(session: &ChatSession) {
    if session.messages.is_empty() {
        return;
    }
    let dir = chats_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let path = dir.join(format!("{}.json", sanitize_filename(&session.id)));
    if let Ok(json) = serde_json::to_string_pretty(session) {
        let _ = std::fs::write(path, json);
    }
}

pub fn load_all_sessions() -> Vec<ChatSession> {
    let dir = chats_dir();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut sessions = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Ok(sess) = serde_json::from_str::<ChatSession>(&raw) {
                    sessions.push(sess);
                }
            }
        }
    }
    sessions.sort_by(|a, b| b.updated_unix.cmp(&a.updated_unix));
    sessions
}

pub fn delete_session(id: &str) {
    let path = chats_dir().join(format!("{}.json", sanitize_filename(id)));
    let _ = std::fs::remove_file(path);
}

pub fn sanitize_filename(s: &str) -> String {
    let clean: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "chat".to_string()
    } else {
        clean
    }
}

pub fn today_utc_date() -> String {
    let full = format_unix_utc(now_unix_secs());
    full.split_whitespace().next().unwrap_or("2026-12-27").to_string()
}

/// Formats a UTC date-time string `YYYY-MM-DD HH:MM` from a UNIX timestamp.
pub fn format_unix_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86400) as i64;
    let rem = unix_secs % 86400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;

    // Howard Hinnant's civil-from-days algorithm
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{:04}-{:02}-{:02} {:02}:{:02} UTC", year, m, d, hour, min)
}

pub fn export_markdown(title: &str, messages: &[ChatMsg]) -> String {
    let mut out = format!("# {}\n\n", title);
    for m in messages {
        let heading = if m.role == "user" { "You" } else { "Assistant" };
        out.push_str(&format!("## {}\n\n", heading));
        if !m.attachments.is_empty() {
            out.push_str(&format!("*Attachments: {}*\n\n", m.attachments.join(", ")));
        }
        if !m.thinking.trim().is_empty() {
            out.push_str("<details>\n<summary>Thinking Process</summary>\n\n");
            out.push_str(m.thinking.trim());
            out.push_str("\n\n</details>\n\n");
        }
        out.push_str(m.content.trim());
        out.push_str("\n\n");
        if !m.meta.trim().is_empty() {
            out.push_str(&format!("*{}*\n\n", m.meta.trim()));
        }
        out.push_str("---\n\n");
    }
    out
}

fn escape_latex_prose(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 32);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\textbackslash{}"),
            '&' => out.push_str("\\&"),
            '%' => out.push_str("\\%"),
            '#' => out.push_str("\\#"),
            '_' => out.push_str("\\_"),
            '{' => out.push_str("\\{"),
            '}' => out.push_str("\\}"),
            '~' => out.push_str("\\textasciitilde{}"),
            '^' => out.push_str("\\textasciicircum{}"),
            _ => out.push(ch),
        }
    }
    out
}

/// Preserves `$...$`, `$$...$$`, `\(...\)`, `\[...\]`, and fenced code blocks while escaping prose.
fn format_latex_body(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 64);
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut prose_start = 0;

    while i < bytes.len() {
        if text[i..].starts_with("```") {
            out.push_str(&escape_latex_prose(&text[prose_start..i]));
            let after_ticks = i + 3;
            let nl = text[after_ticks..].find('\n').map(|p| after_ticks + p + 1).unwrap_or(after_ticks);
            if let Some(end_rel) = text[nl..].find("```") {
                let code = &text[nl..nl + end_rel];
                out.push_str("\n\\begin{verbatim}\n");
                out.push_str(code.trim_end());
                out.push_str("\n\\end{verbatim}\n");
                i = nl + end_rel + 3;
                prose_start = i;
                continue;
            }
        } else if text[i..].starts_with("$$") {
            if let Some(end_rel) = text[i + 2..].find("$$") {
                out.push_str(&escape_latex_prose(&text[prose_start..i]));
                out.push_str(&text[i..i + 2 + end_rel + 2]);
                i = i + 2 + end_rel + 2;
                prose_start = i;
                continue;
            }
        } else if text[i..].starts_with("\\[") {
            if let Some(end_rel) = text[i + 2..].find("\\]") {
                out.push_str(&escape_latex_prose(&text[prose_start..i]));
                out.push_str(&text[i..i + 2 + end_rel + 2]);
                i = i + 2 + end_rel + 2;
                prose_start = i;
                continue;
            }
        } else if text[i..].starts_with("\\(") {
            if let Some(end_rel) = text[i + 2..].find("\\)") {
                out.push_str(&escape_latex_prose(&text[prose_start..i]));
                out.push_str(&text[i..i + 2 + end_rel + 2]);
                i = i + 2 + end_rel + 2;
                prose_start = i;
                continue;
            }
        } else if bytes[i] == b'$' {
            if let Some(end_rel) = text[i + 1..].find('$') {
                if !text[i + 1..i + 1 + end_rel].contains('\n') {
                    out.push_str(&escape_latex_prose(&text[prose_start..i]));
                    out.push_str(&text[i..i + 1 + end_rel + 1]);
                    i = i + 1 + end_rel + 1;
                    prose_start = i;
                    continue;
                }
            }
        }

        let ch_len = text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        i += ch_len;
    }

    if prose_start < text.len() {
        out.push_str(&escape_latex_prose(&text[prose_start..]));
    }
    out
}

pub fn export_latex(title: &str, messages: &[ChatMsg]) -> String {
    let mut out = String::from(
        "\\documentclass[11pt]{article}\n\
         \\usepackage[utf8]{inputenc}\n\
         \\usepackage[margin=1in]{geometry}\n\
         \\usepackage{amsmath,amssymb}\n\
         \\usepackage{xcolor}\n\
         \\title{",
    );
    out.push_str(&escape_latex_prose(title));
    out.push_str(
        "}\n\\date{}\n\\begin{document}\n\\maketitle\n\n",
    );

    for m in messages {
        let heading = if m.role == "user" { "You" } else { "Assistant" };
        out.push_str(&format!("\\section*{{{}}}\n", heading));
        if !m.attachments.is_empty() {
            out.push_str(&format!(
                "\\textit{{Attachments: {}}}\n\n",
                escape_latex_prose(&m.attachments.join(", "))
            ));
        }
        out.push_str(&format_latex_body(m.content.trim()));
        out.push_str("\n\n");
        if !m.meta.trim().is_empty() {
            out.push_str(&format!(
                "\\noindent\\small\\textcolor{{gray}}{{{}}}\\normalsize\n\n",
                escape_latex_prose(m.meta.trim())
            ));
        }
        out.push_str("\\hrulefill\n\n");
    }

    out.push_str("\\end{document}\n");
    out
}

pub fn write_export_file(title: &str, ext: &str, content: &str) -> Result<PathBuf, String> {
    let dir = exports_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Could not create exports dir: {}", e))?;
    let clean_title: String = sanitize_filename(title).chars().take(36).collect();
    let path = dir.join(format!("{}_{}.{}", clean_title, now_unix_secs(), ext));
    std::fs::write(&path, content).map_err(|e| format!("Failed to write export: {}", e))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latex_export_preserves_math_and_escapes_prose() {
        let msgs = vec![
            ChatMsg {
                role: "user".into(),
                content: "Compute 50% of $x^2 + y_1$ & explain.".into(),
                thinking: String::new(),
                meta: String::new(),
                images: Vec::new(),
                attachments: Vec::new(),
            },
            ChatMsg {
                role: "assistant".into(),
                content: "Result: $$\\int_0^1 x^2\\,dx = \\frac{1}{3}$$\n```rust\nlet x_1 = 10;\n```".into(),
                thinking: String::new(),
                meta: "gemma4 · 42.0 tok/s".into(),
                images: Vec::new(),
                attachments: Vec::new(),
            },
        ];
        let tex = export_latex("Test & Quiz", &msgs);
        assert!(tex.contains("50\\% of $x^2 + y_1$ \\& explain."));
        assert!(tex.contains("$$\\int_0^1 x^2\\,dx = \\frac{1}{3}$$"));
        assert!(tex.contains("\\begin{verbatim}\nlet x_1 = 10;\n\\end{verbatim}"));
    }
}
