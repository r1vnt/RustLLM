use crate::agent;
use crate::buddy;
use crate::ollama;
use crate::safety::{redact_secrets, validate_tool_call};
use crate::storage;
use crate::types::{ModelProfile, SystemStats, ThinkMode, ToolLoadout};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

struct PiConfig {
    model: Option<String>,
    workspace: PathBuf,
    max_steps: usize,
    num_ctx: Option<u32>,
    auto_approve: bool,
    force_cpu: bool,
    prompt: Option<String>,
}

fn print_help() {
    println!(
        "RustLLM — Direct Pi Minimal Harness\n\n\
         USAGE:\n\
         \tllm_hub --pi [OPTIONS] [PROMPT...]\n\n\
         OPTIONS:\n\
         \t--model <name>      Ollama model tag (defaults to first installed model)\n\
         \t--workspace <dir>   Sandboxed workspace root (default: .)\n\
         \t--max-steps <n>     Tool loop step cap (default: 8)\n\
         \t--num-ctx <n>       Context window override (default: profile or 4096)\n\
         \t--url <url>         Ollama server URL (default: config / OLLAMA_HOST / 127.0.0.1:11434)\n\
         \t--cpu               Force CPU inference (num_gpu = 0)\n\
         \t-y, --auto-approve  Auto-approve mutating/shell tools without prompting\n\
         \t-h, --help          Show this help\n\n\
         INTERACTIVE COMMANDS (when started with no prompt):\n\
         \t/buddy [msg]        Summon Ferris the Crab ASCII buddy\n\
         \t/clear              Clear conversation history\n\
         \t/exit, /quit        Exit Pi harness\n"
    );
}

fn parse_args(args: &[String]) -> Result<Option<PiConfig>, String> {
    let mut cfg = PiConfig {
        model: std::env::var("OLLAMA_MODEL").ok().filter(|s| !s.is_empty()),
        workspace: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        max_steps: 8,
        num_ctx: None,
        auto_approve: false,
        force_cpu: false,
        prompt: None,
    };

    let mut pos = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "--auto-approve" | "-y" => cfg.auto_approve = true,
            "--cpu" => cfg.force_cpu = true,
            "--model" if i + 1 < args.len() => {
                i += 1;
                cfg.model = Some(args[i].clone());
            }
            "--workspace" if i + 1 < args.len() => {
                i += 1;
                cfg.workspace = PathBuf::from(&args[i]);
            }
            "--max-steps" if i + 1 < args.len() => {
                i += 1;
                cfg.max_steps = args[i]
                    .parse::<usize>()
                    .map_err(|_| "Invalid --max-steps integer")?
                    .clamp(1, 20);
            }
            "--num-ctx" if i + 1 < args.len() => {
                i += 1;
                cfg.num_ctx = Some(
                    args[i]
                        .parse::<u32>()
                        .map_err(|_| "Invalid --num-ctx integer")?,
                );
            }
            "--url" if i + 1 < args.len() => {
                i += 1;
                ollama::set_api_base(&args[i]);
            }
            other => pos.push(other.to_string()),
        }
        i += 1;
    }

    if !pos.is_empty() {
        cfg.prompt = Some(pos.join(" "));
    }
    Ok(Some(cfg))
}

fn fetch_first_model_sync(client: &reqwest::blocking::Client) -> Result<String, String> {
    let base = ollama::api_base();
    let resp = client
        .get(format!("{base}/api/tags"))
        .send()
        .map_err(|e| format!("Could not reach Ollama at {base}: {e}"))?;
    let v: serde_json::Value = resp.json().map_err(|e| format!("Invalid /api/tags JSON: {e}"))?;
    let first = v["models"]
        .as_array()
        .and_then(|arr| arr.first())
        .and_then(|m| m["name"].as_str())
        .map(String::from)
        .ok_or_else(|| "No Ollama models installed. Pull one with `ollama pull qwen3.5:4b`.".to_string())?;
    Ok(first)
}

fn prompt_terminal_approval(tool: &str, args: &serde_json::Value, diff: Option<&str>) -> bool {
    println!("\n[Approval Required] tool: {tool}");
    println!(
        "{}",
        serde_json::to_string_pretty(args).unwrap_or_else(|_| args.to_string())
    );
    if let Some(d) = diff {
        println!("--- Diff Preview ---\n{d}");
    }
    print!("Approve? [y/N]: ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    if std::io::stdin().read_line(&mut line).is_ok() {
        matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes")
    } else {
        false
    }
}

fn run_pi_turn(
    client: &reqwest::blocking::Client,
    chat_id: &str,
    model: &str,
    prof: &ModelProfile,
    workspace: &Path,
    messages: &mut Vec<serde_json::Value>,
    tools: &serde_json::Value,
    max_steps: usize,
    auto_approve: bool,
    stats: &Arc<Mutex<SystemStats>>,
) {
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

    let base = ollama::api_base();
    let mut last_call_sig: Option<String> = None;

    for step in 0..max_steps {
        let mut body = serde_json::json!({
            "model": model,
            "messages": messages,
            "tools": tools,
            "options": options,
            "stream": true,
            "keep_alive": "5m"
        });
        match prof.think_mode {
            ThinkMode::On => body["think"] = serde_json::json!(true),
            ThinkMode::Off => body["think"] = serde_json::json!(false),
            ThinkMode::Default => {}
        }

        let resp = match client.post(format!("{base}/api/chat")).json(&body).send() {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                eprintln!("\n[HTTP {}]: {}", r.status(), r.text().unwrap_or_default());
                return;
            }
            Err(e) => {
                eprintln!("\n[Ollama Error]: {e}");
                return;
            }
        };

        let mut thinking = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<serde_json::Value> = Vec::new();
        let mut printed_think_hdr = false;
        let mut printed_content_hdr = false;

        for line in BufReader::new(resp).lines().flatten() {
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            let msg = &val["message"];
            if let Some(th) = msg["thinking"].as_str().filter(|s| !s.is_empty()) {
                if !printed_think_hdr {
                    printed_think_hdr = true;
                    print!("\n[thinking] ");
                }
                thinking.push_str(th);
                print!("{th}");
                let _ = std::io::stdout().flush();
            }
            if let Some(tok) = msg["content"].as_str().filter(|s| !s.is_empty()) {
                if printed_think_hdr && !printed_content_hdr {
                    println!();
                }
                printed_content_hdr = true;
                content.push_str(tok);
                print!("{tok}");
                let _ = std::io::stdout().flush();
            }
            if let Some(arr) = msg["tool_calls"].as_array() {
                tool_calls.extend(arr.iter().cloned());
            }
            if val["done"].as_bool() == Some(true) {
                let eval_c = val["eval_count"].as_u64().unwrap_or(0);
                let dur = val["eval_duration"].as_u64().unwrap_or(1) as f64 / 1e9;
                if eval_c > 0 && tool_calls.is_empty() {
                    println!(
                        "\n[{:.1} tok/s · {} tokens]",
                        eval_c as f64 / dur.max(0.001),
                        eval_c
                    );
                }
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

        if tool_calls.is_empty() {
            break;
        }

        for call in tool_calls {
            let name = call["function"]["name"].as_str().unwrap_or("unknown");
            let norm_args = agent::normalize_args(&call["function"]["arguments"]);
            let sig = format!("{name}:{}", norm_args);

            let result = if let Err(err) = validate_tool_call(tools, name, &norm_args) {
                serde_json::json!({ "error": err }).to_string()
            } else if last_call_sig.as_deref() == Some(sig.as_str()) {
                serde_json::json!({ "error": "Duplicate consecutive tool call skipped." }).to_string()
            } else {
                last_call_sig = Some(sig);
                println!("\n[step {}/{} · tool:{name}]", step + 1, max_steps);
                if agent::needs_user_approval(name) && !auto_approve {
                    let diff = agent::build_diff_for_approval(workspace, name, &norm_args);
                    if prompt_terminal_approval(name, &norm_args, diff.as_deref()) {
                        agent::execute_tool(workspace, name, &norm_args, stats, "")
                    } else {
                        serde_json::json!({ "denied": true }).to_string()
                    }
                } else {
                    agent::execute_tool(workspace, name, &norm_args, stats, "")
                }
            };

            let clean = redact_secrets(&agent::truncate_chars(&result, 3400));
            agent::append_ledger(
                chat_id,
                &serde_json::json!({
                    "ts": storage::now_unix_secs(),
                    "event": "pi_cli_tool",
                    "step": step + 1,
                    "tool": name,
                    "args": norm_args,
                    "result": clean
                }),
            );
            messages.push(serde_json::json!({
                "role": "tool",
                "tool_name": name,
                "content": clean
            }));
        }
    }
}

pub fn run_pi_cli(raw_args: &[String]) {
    let saved = storage::load_config();
    if !saved.ollama_url.trim().is_empty() {
        ollama::set_api_base(&saved.ollama_url);
    }

    let cfg = match parse_args(raw_args) {
        Ok(Some(c)) => c,
        Ok(None) => return,
        Err(e) => {
            eprintln!("Error: {e}");
            return;
        }
    };

    let client = ollama::build_http_client(None);
    let model = match cfg.model {
        Some(m) => m,
        None => match fetch_first_model_sync(&client) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        },
    };

    let mut prof = saved
        .profiles
        .get(&model)
        .cloned()
        .unwrap_or_else(|| ModelProfile::default_for(&model));
    if let Some(ctx) = cfg.num_ctx {
        prof.num_ctx = ctx;
    } else if prof.num_ctx < 4096 {
        prof.num_ctx = 4096;
    }
    if cfg.force_cpu {
        prof.use_gpu = false;
    }

    let stats = Arc::new(Mutex::new(SystemStats::default()));
    let tools = agent::tool_schemas_for(ToolLoadout::PiMinimal, false);

    let mut sys = format!(
        "You are Pi, a minimal coding agent scoped to '{}'. \
         Inspect files before editing, keep answers concise, and only use offered tools.",
        cfg.workspace.display()
    );
    if let Some(agents_md) = agent::load_agents_md(&cfg.workspace) {
        sys.push_str("\n\nProject AGENTS.md:\n");
        sys.push_str(&agents_md);
    }
    sys.push_str(&format!(
        "\n\nToday's date (UTC): {}.",
        storage::today_utc_date()
    ));

    let chat_id = format!("pi_{}", storage::now_unix_secs());
    let mut messages = vec![serde_json::json!({ "role": "system", "content": sys })];

    if let Some(prompt) = cfg.prompt {
        if prompt.eq_ignore_ascii_case("/buddy") || prompt.to_ascii_lowercase().starts_with("/buddy ") {
            let arg = prompt[6..].trim();
            println!("{}", buddy::render_ferris_buddy(arg, &SystemStats::default()));
            return;
        }
        messages.push(serde_json::json!({ "role": "user", "content": prompt }));
        run_pi_turn(
            &client,
            &chat_id,
            &model,
            &prof,
            &cfg.workspace,
            &mut messages,
            &tools,
            cfg.max_steps,
            cfg.auto_approve,
            &stats,
        );
        return;
    }

    println!(
        "Pi Harness (model: {model} | workspace: {} | ledger: {})",
        cfg.workspace.display(),
        agent::ledger_path(&chat_id).display()
    );
    println!("Type a prompt, `/buddy`, `/clear`, or `/exit`.\n");

    let stdin = std::io::stdin();
    loop {
        print!("pi> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit") {
            break;
        }
        if trimmed == "/clear" {
            messages.truncate(1);
            println!("(cleared history)");
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower == "/buddy" || lower.starts_with("/buddy ") {
            let arg = trimmed[6..].trim();
            println!("{}\n", buddy::render_ferris_buddy(arg, &SystemStats::default()));
            continue;
        }

        messages.push(serde_json::json!({ "role": "user", "content": trimmed }));
        run_pi_turn(
            &client,
            &chat_id,
            &model,
            &prof,
            &cfg.workspace,
            &mut messages,
            &tools,
            cfg.max_steps,
            cfg.auto_approve,
            &stats,
        );
        println!();
    }
}

fn has_external_pi() -> bool {
    #[cfg(windows)]
    let check = Command::new("where").arg("pi").output();
    #[cfg(not(windows))]
    let check = Command::new("which").arg("pi").output();
    check.map(|o| o.status.success()).unwrap_or(false)
}

/// Launches either an installed external `pi` CLI or `llm_hub --pi` in a terminal window.
pub fn launch_pi_terminal(workspace: &str, model: &str, ollama_url: &str) -> Result<String, String> {
    let ws = if workspace.trim().is_empty() { "." } else { workspace.trim() };
    let use_ext = has_external_pi();
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;

    #[cfg(windows)]
    {
        let cmd_str = if use_ext {
            if model.is_empty() {
                "pi".to_string()
            } else {
                format!("pi --model \"{}\"", model)
            }
        } else if model.is_empty() {
            format!("\"{}\" --pi --workspace \"{}\"", exe.display(), ws)
        } else {
            format!(
                "\"{}\" --pi --model \"{}\" --workspace \"{}\"",
                exe.display(),
                model,
                ws
            )
        };

        let mut c = Command::new("cmd");
        c.args(["/C", "start", "Pi Harness", "cmd", "/K", &cmd_str])
            .current_dir(ws)
            .env("OLLAMA_HOST", ollama_url)
            .env("OPENAI_BASE_URL", format!("{}/v1", ollama_url.trim_end_matches('/')))
            .env("OPENAI_API_KEY", "ollama");
        c.spawn().map_err(|e| format!("Failed to open terminal: {e}"))?;
        Ok(if use_ext {
            "Launched external `pi` CLI in terminal".into()
        } else {
            "Launched built-in `llm_hub --pi` terminal harness".into()
        })
    }

    #[cfg(not(windows))]
    {
        let arg_line = if use_ext {
            if model.is_empty() {
                "pi".to_string()
            } else {
                format!("pi --model '{model}'")
            }
        } else if model.is_empty() {
            format!("'{}' --pi --workspace '{ws}'", exe.display())
        } else {
            format!("'{}' --pi --model '{model}' --workspace '{ws}'", exe.display())
        };
        #[cfg(target_os = "macos")]
        {
            Command::new("osascript")
                .args([
                    "-e",
                    &format!("tell application \"Terminal\" to do script \"cd '{ws}' && OLLAMA_HOST='{ollama_url}' {arg_line}\""),
                ])
                .spawn()
                .map_err(|e| format!("Failed to launch Terminal: {e}"))?;
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            let launched = ["x-terminal-emulator", "gnome-terminal", "konsole", "xterm"]
                .iter()
                .any(|term| {
                    Command::new(term)
                        .args(["-e", "sh", "-c", &format!("cd '{ws}' && OLLAMA_HOST='{ollama_url}' {arg_line}; exec sh")])
                        .spawn()
                        .is_ok()
                });
            if !launched {
                return Err("No terminal emulator found; run `llm_hub --pi` from a shell.".into());
            }
        }
        Ok(if use_ext {
            "Launched external `pi` CLI in terminal".into()
        } else {
            "Launched built-in `llm_hub --pi` terminal harness".into()
        })
    }
}
