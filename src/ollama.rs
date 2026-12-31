use crate::types::{
    resolve_default_ollama_url, ChatMsg, ModelDetails, ModelProfile, SystemStats, ThinkMode,
    WorkerEvent,
};
use eframe::egui;
use regex::Regex;
use std::io::{BufRead, BufReader};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::thread;
use std::time::{Duration, Instant};
use sysinfo::System;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

fn url_store() -> &'static RwLock<String> {
    static STORE: OnceLock<RwLock<String>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(resolve_default_ollama_url()))
}

pub fn api_base() -> String {
    url_store()
        .read()
        .map(|s| s.clone())
        .unwrap_or_else(|_| resolve_default_ollama_url())
}

pub fn set_api_base(url: &str) {
    let trimmed = url.trim().trim_end_matches('/');
    let normalized = if trimmed.is_empty() {
        resolve_default_ollama_url()
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    };
    if let Ok(mut w) = url_store().write() {
        *w = normalized;
    }
}

pub fn build_http_client(timeout: Option<Duration>) -> reqwest::blocking::Client {
    let mut builder = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .no_proxy();
    builder = match timeout {
        Some(t) => builder.timeout(t),
        None => builder.timeout(None),
    };
    builder.build().unwrap_or_else(|_| reqwest::blocking::Client::new())
}

pub fn contains_latex(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(
            r"(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\\(frac|int|sum|sqrt|begin|alpha|beta|gamma|theta|partial|infty)\b|\$[^$\n]+\$)",
        )
        .unwrap()
    });
    re.is_match(text)
}

pub fn fetch_gpu_stats_bg() -> String {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=name,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    if let Some(s) = cmd
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
    {
        let p: Vec<&str> = s.trim().split(',').map(str::trim).collect();
        if p.len() == 4 {
            return format!("{}: {} / {} MB ({}°C)", p[0], p[1], p[2], p[3]);
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        return "GPU: Apple Metal (Unified Memory)".into();
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        "GPU: Managed by Ollama (/api/ps)".into()
    }
}

pub fn spawn_telemetry_thread(stats: Arc<Mutex<SystemStats>>) {
    thread::spawn(move || {
        let mut sys = System::new();
        let client = build_http_client(Some(Duration::from_secs(2)));
        loop {
            sys.refresh_memory();
            let ram_used = sys.used_memory() as f64 / 1073741824.0;
            let ram_total = sys.total_memory() as f64 / 1073741824.0;
            let gpu_info = fetch_gpu_stats_bg();

            let mut loaded_models = Vec::new();
            let mut ollama_online = false;

            if let Ok(resp) = client.get(format!("{}/api/ps", api_base())).send() {
                ollama_online = resp.status().is_success();
                if let Ok(v) = resp.json::<serde_json::Value>() {
                    if let Some(arr) = v["models"].as_array() {
                        for m in arr {
                            if let Some(name) = m["name"].as_str() {
                                let sz = m["size"].as_u64().unwrap_or(0);
                                let vr = m["size_vram"].as_u64().unwrap_or(0);
                                let pct = if sz > 0 { (vr * 100) / sz } else { 0 };
                                loaded_models.push(format!("{} ({}% GPU)", name, pct));
                            }
                        }
                    }
                }
            }

            if let Ok(mut s) = stats.lock() {
                s.ram_used_gb = ram_used;
                s.ram_total_gb = ram_total;
                s.gpu_info = gpu_info;
                s.loaded_models = loaded_models;
                s.ollama_online = ollama_online;
            }
            thread::sleep(Duration::from_secs(3));
        }
    });
}

pub fn refresh_models_async(tx: Sender<WorkerEvent>) {
    thread::spawn(move || {
        let client = build_http_client(Some(Duration::from_secs(5)));
        if let Ok(resp) = client.get(format!("{}/api/tags", api_base())).send() {
            if let Ok(v) = resp.json::<serde_json::Value>() {
                let mut list = Vec::new();
                if let Some(arr) = v["models"].as_array() {
                    for m in arr {
                        if let Some(name) = m["name"].as_str() {
                            let size = m["size"].as_u64().unwrap_or(0);
                            list.push((name.to_string(), size));
                        }
                    }
                }
                list.sort_by(|a, b| a.0.cmp(&b.0));
                let _ = tx.send(WorkerEvent::ModelsFetched(list));
            }
        }
    });
}

pub fn unload_model_sync(client: &reqwest::blocking::Client, model: &str) {
    let _ = client
        .post(format!("{}/api/chat", api_base()))
        .json(&serde_json::json!({"model": model, "messages": [], "keep_alive": 0}))
        .send();
}

pub fn list_loaded_models_sync() -> Vec<String> {
    let client = build_http_client(Some(Duration::from_secs(2)));
    let Ok(resp) = client.get(format!("{}/api/ps", api_base())).send() else {
        return Vec::new();
    };
    let Ok(v) = resp.json::<serde_json::Value>() else {
        return Vec::new();
    };
    v["models"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m["name"].as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

/// Unloads any currently loaded Ollama models other than `keep_model` to free RAM/CUDA_Host buffers.
pub fn unload_other_models_sync(
    client: &reqwest::blocking::Client,
    keep_model: Option<&str>,
    tx: Option<&Sender<WorkerEvent>>,
    egui_ctx: Option<&egui::Context>,
) {
    for loaded in list_loaded_models_sync() {
        if keep_model == Some(loaded.as_str()) {
            continue;
        }
        if let Some(t) = tx {
            let _ = t.send(WorkerEvent::Unloading(loaded.clone()));
        }
        if let Some(c) = egui_ctx {
            c.request_repaint();
        }
        unload_model_sync(client, &loaded);
    }
}

pub fn unload_all_async(tx: Sender<WorkerEvent>, egui_ctx: egui::Context) {
    thread::spawn(move || {
        let client = build_http_client(Some(Duration::from_secs(10)));
        unload_other_models_sync(&client, None, Some(&tx), Some(&egui_ctx));
        let _ = tx.send(WorkerEvent::PreloadDone {
            model: "All models unloaded".into(),
            load_secs: 0.0,
        });
        egui_ctx.request_repaint();
    });
}

pub fn preload_model_async(
    model: String,
    prof: ModelProfile,
    auto_unload: bool,
    tx: Sender<WorkerEvent>,
    egui_ctx: egui::Context,
) {
    thread::spawn(move || {
        let client = build_http_client(None);
        if auto_unload {
            unload_other_models_sync(&client, Some(&model), Some(&tx), Some(&egui_ctx));
        }
        let _ = tx.send(WorkerEvent::Loading(model.clone()));
        egui_ctx.request_repaint();
        let t0 = Instant::now();
        let body = serde_json::json!({
            "model": model,
            "messages": [],
            "keep_alive": "5m",
            "options": build_options_json(&prof)
        });
        match client.post(format!("{}/api/chat", api_base())).json(&body).send() {
            Ok(r) if r.status().is_success() => {
                let _ = tx.send(WorkerEvent::PreloadDone {
                    model,
                    load_secs: t0.elapsed().as_secs_f32(),
                });
            }
            Ok(r) => {
                let txt = r.text().unwrap_or_default();
                let _ = tx.send(WorkerEvent::Error(format!("Preload failed: {txt}")));
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Error(format!("Preload failed: {}", e)));
            }
        }
        egui_ctx.request_repaint();
    });
}

pub fn build_api_messages(system_prompt: &str, history: &[ChatMsg]) -> Vec<serde_json::Value> {
    let mut api_msgs = Vec::new();
    if !system_prompt.trim().is_empty() {
        api_msgs.push(serde_json::json!({
            "role": "system",
            "content": system_prompt.trim()
        }));
    }
    for m in history {
        let mut obj = serde_json::json!({
            "role": m.role,
            "content": m.content
        });
        if !m.images.is_empty() {
            obj["images"] = serde_json::json!(m.images);
        }
        api_msgs.push(obj);
    }
    api_msgs
}

pub fn build_options_json(prof: &ModelProfile) -> serde_json::Value {
    let num_gpu = if !prof.use_gpu {
        0
    } else if prof.num_gpu_layers < 0 {
        99
    } else {
        prof.num_gpu_layers
    };
    let mut options = serde_json::json!({
        "num_gpu": num_gpu,
        "num_ctx": prof.num_ctx,
        "num_thread": prof.num_thread,
        "num_batch": prof.num_batch.max(32),
        "temperature": prof.temperature,
        "top_p": prof.top_p,
        "repeat_penalty": prof.repeat_penalty,
        "presence_penalty": prof.presence_penalty,
        "num_predict": prof.num_predict
    });
    if prof.low_vram {
        options["low_vram"] = serde_json::json!(true);
    }
    options
}

pub fn build_chat_body(
    model: &str,
    api_msgs: &[serde_json::Value],
    prof: &ModelProfile,
    seed: Option<i64>,
) -> serde_json::Value {
    let mut options = build_options_json(prof);
    if let Some(s) = seed {
        options["seed"] = serde_json::json!(s);
    }
    let mut body = serde_json::json!({
        "model": model,
        "messages": api_msgs,
        "stream": true,
        "keep_alive": "5m",
        "options": options
    });
    match prof.think_mode {
        ThinkMode::On => body["think"] = serde_json::json!(true),
        ThinkMode::Off => body["think"] = serde_json::json!(false),
        ThinkMode::Default => {}
    }
    body
}

pub fn is_oom_error(status: reqwest::StatusCode, err_text: &str) -> bool {
    if !status.is_server_error() {
        return false;
    }
    let l = err_text.to_ascii_lowercase();
    l.contains("out-of-memory")
        || l.contains("out of memory")
        || l.contains("cuda_host")
        || l.contains("alloc_buffer")
        || l.contains("unable to allocate")
        || l.contains("not enough memory")
}

/// Posts `/api/chat` and automatically recovers from startup OOM / `CUDA_Host` allocation failures
/// by unloading resident models, trimming `num_batch`/`num_ctx` with `low_vram`, and finally falling back to CPU.
#[allow(clippy::too_many_arguments)]
pub fn post_chat_with_oom_fallback(
    client: &reqwest::blocking::Client,
    model: &str,
    api_msgs: &[serde_json::Value],
    tools: Option<&serde_json::Value>,
    format_schema: Option<&serde_json::Value>,
    prof: &ModelProfile,
    seed: Option<i64>,
    stream: bool,
    tx: Option<&Sender<WorkerEvent>>,
    egui_ctx: Option<&egui::Context>,
) -> Result<(reqwest::blocking::Response, ModelProfile, Option<&'static str>), String> {
    let build_for = |p: &ModelProfile| {
        let mut body = build_chat_body(model, api_msgs, p, seed);
        body["stream"] = serde_json::json!(stream);
        if let Some(t) = tools {
            body["tools"] = t.clone();
        }
        if let Some(fmt) = format_schema {
            body["format"] = fmt.clone();
        }
        body
    };

    let url = format!("{}/api/chat", api_base());
    let resp = client
        .post(&url)
        .json(&build_for(prof))
        .send()
        .map_err(|e| format!("Could not reach Ollama at {}: {e}", api_base()))?;

    if resp.status().is_success() {
        return Ok((resp, prof.clone(), None));
    }

    let status = resp.status();
    let txt = resp.text().unwrap_or_default();
    if !is_oom_error(status, &txt) {
        return Err(format!("HTTP {status}: {txt}"));
    }

    // Fallback 1: unload any resident models, enable low_vram, cap batch=128 & ctx<=2048
    unload_other_models_sync(client, None, tx, egui_ctx);
    if let Some(t) = tx {
        let _ = t.send(WorkerEvent::Loading(format!("{model} (low_vram retry)")));
    }
    if let Some(c) = egui_ctx {
        c.request_repaint();
    }

    let mut p1 = prof.clone();
    p1.low_vram = true;
    p1.num_batch = p1.num_batch.min(128);
    p1.num_ctx = p1.num_ctx.min(2048);
    if p1.use_gpu && p1.num_gpu_layers < 0 {
        p1.num_gpu_layers = 16;
    }

    let resp1 = client
        .post(&url)
        .json(&build_for(&p1))
        .send()
        .map_err(|e| format!("Could not reach Ollama at {}: {e}", api_base()))?;
    if resp1.status().is_success() {
        return Ok((resp1, p1, Some("OOM fallback: low_vram + batch=128")));
    }

    let status1 = resp1.status();
    let txt1 = resp1.text().unwrap_or_default();
    if !is_oom_error(status1, &txt1) || !prof.use_gpu {
        return Err(format!("HTTP {status1}: {txt1}"));
    }

    // Fallback 2: CPU-only avoids CUDA_Host pinned allocation completely
    if let Some(t) = tx {
        let _ = t.send(WorkerEvent::Loading(format!("{model} (CPU fallback)")));
    }
    if let Some(c) = egui_ctx {
        c.request_repaint();
    }

    let mut p2 = p1;
    p2.use_gpu = false;
    p2.num_gpu_layers = 0;

    let resp2 = client
        .post(&url)
        .json(&build_for(&p2))
        .send()
        .map_err(|e| format!("Could not reach Ollama at {}: {e}", api_base()))?;
    if resp2.status().is_success() {
        return Ok((resp2, p2, Some("OOM fallback: CPU mode")));
    }
    let status2 = resp2.status();
    let txt2 = resp2.text().unwrap_or_default();
    Err(format!("HTTP {status2}: {txt2}"))
}

pub fn send_chat_async(
    active_model: String,
    prof: ModelProfile,
    system_prompt: String,
    history: Vec<ChatMsg>,
    auto_unload: bool,
    tx: Sender<WorkerEvent>,
    cancel: Arc<AtomicBool>,
    egui_ctx: egui::Context,
) {
    thread::spawn(move || {
        let client = build_http_client(None);

        if auto_unload {
            unload_other_models_sync(&client, Some(&active_model), Some(&tx), Some(&egui_ctx));
        }

        let _ = tx.send(WorkerEvent::Loading(active_model.clone()));
        egui_ctx.request_repaint();

        let today = crate::storage::today_utc_date();
        let sys_with_date = if system_prompt.trim().is_empty() {
            format!("Today's date (UTC): {today}.")
        } else {
            format!("{}\n\nToday's date (UTC): {today}.", system_prompt.trim())
        };
        let api_msgs = build_api_messages(&sys_with_date, &history);

        match post_chat_with_oom_fallback(
            &client,
            &active_model,
            &api_msgs,
            None,
            None,
            &prof,
            None,
            true,
            Some(&tx),
            Some(&egui_ctx),
        ) {
            Ok((resp, eff_prof, fallback_note)) => {
                let reader = BufReader::new(resp);
                let mut got_first = false;
                for line in reader.lines().flatten() {
                    if cancel.load(Ordering::Relaxed) {
                        let _ = tx.send(WorkerEvent::Done {
                            model: active_model,
                            tok_s: 0.0,
                            tokens: 0,
                            prompt_tokens: 0,
                            cached_tokens: 0,
                            ctx_limit: eff_prof.num_ctx,
                            load_secs: None,
                        });
                        egui_ctx.request_repaint();
                        return;
                    }
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                        if let Some(think) = val["message"]["thinking"].as_str() {
                            if !think.is_empty() {
                                if !got_first {
                                    got_first = true;
                                    let _ = tx.send(WorkerEvent::FirstToken);
                                }
                                let _ = tx.send(WorkerEvent::ThinkingToken(think.to_string()));
                                egui_ctx.request_repaint();
                            }
                        }
                        if let Some(tok) = val["message"]["content"].as_str() {
                            if !tok.is_empty() {
                                if !got_first {
                                    got_first = true;
                                    let _ = tx.send(WorkerEvent::FirstToken);
                                }
                                let _ = tx.send(WorkerEvent::Token(tok.to_string()));
                                egui_ctx.request_repaint();
                            }
                        }
                        if val["done"].as_bool() == Some(true) {
                            let count = val["eval_count"].as_u64().unwrap_or(0);
                            let prompt_count = val["prompt_eval_count"].as_u64().unwrap_or(0);
                            let cached_count = val["prompt_eval_cached_count"].as_u64().unwrap_or(0);
                            let dur = val["eval_duration"].as_u64().unwrap_or(1) as f64 / 1e9;
                            let load_ns = val["load_duration"].as_u64().unwrap_or(0);
                            let load_secs = if load_ns > 500_000_000 {
                                Some(load_ns as f32 / 1e9)
                            } else {
                                None
                            };
                            if let Some(note) = fallback_note {
                                let _ = tx.send(WorkerEvent::ToolActivity(note.to_string()));
                            }
                            let _ = tx.send(WorkerEvent::Done {
                                model: active_model,
                                tok_s: count as f64 / dur.max(0.001),
                                tokens: count,
                                prompt_tokens: prompt_count,
                                cached_tokens: cached_count,
                                ctx_limit: eff_prof.num_ctx,
                                load_secs,
                            });
                            egui_ctx.request_repaint();
                            return;
                        }
                    }
                }
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::Error(e));
                egui_ctx.request_repaint();
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn run_arena_comparison_async(
    model_a: String,
    prof_a: ModelProfile,
    model_b: String,
    prof_b: ModelProfile,
    prompt: String,
    images: Vec<String>,
    seed: Option<i64>,
    _prev_loaded: Option<String>,
    tx: Sender<WorkerEvent>,
    cancel: Arc<AtomicBool>,
    egui_ctx: egui::Context,
) {
    thread::spawn(move || {
        let client = build_http_client(None);

        unload_other_models_sync(&client, Some(&model_a), None, Some(&egui_ctx));

        let user_msg = ChatMsg {
            role: "user".into(),
            content: prompt,
            thinking: String::new(),
            meta: String::new(),
            images,
            attachments: Vec::new(),
        };
        let api_msgs_a = build_api_messages(&prof_a.system_prompt, std::slice::from_ref(&user_msg));
        let api_msgs_b = build_api_messages(&prof_b.system_prompt, std::slice::from_ref(&user_msg));

        let slots = [
            (0u8, &model_a, &prof_a, &api_msgs_a, true),
            (1u8, &model_b, &prof_b, &api_msgs_b, false),
        ];

        for (slot_idx, model, prof, msgs, unload_after) in slots {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let _ = tx.send(WorkerEvent::ArenaPhase {
                slot: slot_idx,
                text: format!("Loading {}…", model),
            });
            egui_ctx.request_repaint();

            match post_chat_with_oom_fallback(
                &client,
                model,
                msgs,
                None,
                None,
                prof,
                seed,
                true,
                None,
                Some(&egui_ctx),
            ) {
                Ok((resp, eff_prof, fallback_note)) => {
                    let reader = BufReader::new(resp);
                    let mut generating = false;
                    for line in reader.lines().flatten() {
                        if cancel.load(Ordering::Relaxed) {
                            let _ = tx.send(WorkerEvent::ArenaSlotDone {
                                slot: slot_idx,
                                meta: "Cancelled".into(),
                            });
                            break;
                        }
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                            if let Some(think) = val["message"]["thinking"].as_str() {
                                if !think.is_empty() {
                                    if !generating {
                                        generating = true;
                                        let _ = tx.send(WorkerEvent::ArenaPhase {
                                            slot: slot_idx,
                                            text: "Generating…".into(),
                                        });
                                    }
                                    let _ = tx.send(WorkerEvent::ArenaThinking {
                                        slot: slot_idx,
                                        text: think.to_string(),
                                    });
                                    egui_ctx.request_repaint();
                                }
                            }
                            if let Some(tok) = val["message"]["content"].as_str() {
                                if !tok.is_empty() {
                                    if !generating {
                                        generating = true;
                                        let _ = tx.send(WorkerEvent::ArenaPhase {
                                            slot: slot_idx,
                                            text: "Generating…".into(),
                                        });
                                    }
                                    let _ = tx.send(WorkerEvent::ArenaToken {
                                        slot: slot_idx,
                                        text: tok.to_string(),
                                    });
                                    egui_ctx.request_repaint();
                                }
                            }
                            if val["done"].as_bool() == Some(true) {
                                let count = val["eval_count"].as_u64().unwrap_or(0);
                                let dur = val["eval_duration"].as_u64().unwrap_or(1) as f64 / 1e9;
                                let tok_s = count as f64 / dur.max(0.001);
                                let load_ns = val["load_duration"].as_u64().unwrap_or(0);
                                let load_str = if load_ns > 500_000_000 {
                                    format!(" · loaded in {:.1}s", load_ns as f32 / 1e9)
                                } else {
                                    String::new()
                                };
                                let dev = if eff_prof.use_gpu { "GPU" } else { "CPU" };
                                let fb = fallback_note
                                    .map(|n| format!(" · {n}"))
                                    .unwrap_or_default();
                                let meta = format!(
                                    "{:.1} tok/s · {} tokens · {}{}{}",
                                    tok_s, count, dev, load_str, fb
                                );
                                let _ = tx.send(WorkerEvent::ArenaSlotDone {
                                    slot: slot_idx,
                                    meta,
                                });
                                egui_ctx.request_repaint();
                                break;
                            }
                        }
                    }
                }
                Err(e) => {
                    let _ = tx.send(WorkerEvent::ArenaError {
                        slot: slot_idx,
                        err: e,
                    });
                    egui_ctx.request_repaint();
                }
            }

            if unload_after && model != &model_b && !cancel.load(Ordering::Relaxed) {
                let _ = tx.send(WorkerEvent::ArenaPhase {
                    slot: 1,
                    text: format!("Unloading {} (RAM-safe sequential)…", model),
                });
                egui_ctx.request_repaint();
                unload_model_sync(&client, model);
            }
        }

        let _ = tx.send(WorkerEvent::ArenaFinished);
        egui_ctx.request_repaint();
    });
}

pub fn pull_model_async(model: String, tx: Sender<WorkerEvent>, egui_ctx: egui::Context) {
    thread::spawn(move || {
        let client = build_http_client(None);
        let body = serde_json::json!({ "model": model, "stream": true });
        match client.post(format!("{}/api/pull", api_base())).json(&body).send() {
            Ok(resp) => {
                if !resp.status().is_success() {
                    let txt = resp.text().unwrap_or_default();
                    let _ = tx.send(WorkerEvent::PullFinished {
                        model,
                        ok: false,
                        msg: format!("Pull failed: {}", txt),
                    });
                    egui_ctx.request_repaint();
                    return;
                }
                let reader = BufReader::new(resp);
                for line in reader.lines().flatten() {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line) {
                        if let Some(err) = val["error"].as_str() {
                            let _ = tx.send(WorkerEvent::PullFinished {
                                model,
                                ok: false,
                                msg: err.to_string(),
                            });
                            egui_ctx.request_repaint();
                            return;
                        }
                        let status = val["status"].as_str().unwrap_or("Pulling…").to_string();
                        let completed = val["completed"].as_u64().unwrap_or(0);
                        let total = val["total"].as_u64().unwrap_or(0);
                        let _ = tx.send(WorkerEvent::PullProgress {
                            status,
                            completed,
                            total,
                        });
                        egui_ctx.request_repaint();
                    }
                }
                let _ = tx.send(WorkerEvent::PullFinished {
                    model: model.clone(),
                    ok: true,
                    msg: format!("Pulled {}", model),
                });
                egui_ctx.request_repaint();
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::PullFinished {
                    model,
                    ok: false,
                    msg: format!("Pull error: {}", e),
                });
                egui_ctx.request_repaint();
            }
        }
    });
}

pub fn delete_model_async(model: String, tx: Sender<WorkerEvent>, egui_ctx: egui::Context) {
    thread::spawn(move || {
        let client = build_http_client(Some(Duration::from_secs(15)));
        let body = serde_json::json!({ "model": model });
        match client.delete(format!("{}/api/delete", api_base())).json(&body).send() {
            Ok(resp) if resp.status().is_success() => {
                let _ = tx.send(WorkerEvent::ModelDeleted {
                    model: model.clone(),
                    ok: true,
                    msg: format!("Deleted {}", model),
                });
            }
            Ok(resp) => {
                let txt = resp.text().unwrap_or_default();
                let _ = tx.send(WorkerEvent::ModelDeleted {
                    model,
                    ok: false,
                    msg: format!("Delete failed: {}", txt),
                });
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::ModelDeleted {
                    model,
                    ok: false,
                    msg: format!("Delete error: {}", e),
                });
            }
        }
        egui_ctx.request_repaint();
    });
}

pub fn show_model_async(model: String, tx: Sender<WorkerEvent>, egui_ctx: egui::Context) {
    thread::spawn(move || {
        let client = build_http_client(Some(Duration::from_secs(10)));
        let body = serde_json::json!({ "model": model });
        match client.post(format!("{}/api/show", api_base())).json(&body).send() {
            Ok(resp) => {
                if !resp.status().is_success() {
                    let _ = tx.send(WorkerEvent::ModelDetailsLoaded(Err(format!(
                        "HTTP {}: {}",
                        resp.status(),
                        resp.text().unwrap_or_default()
                    ))));
                    egui_ctx.request_repaint();
                    return;
                }
                match resp.json::<serde_json::Value>() {
                    Ok(v) => {
                        let details = &v["details"];
                        let mut ctx_len = None;
                        if let Some(obj) = v["model_info"].as_object() {
                            for (k, val) in obj {
                                if k.ends_with(".context_length") {
                                    ctx_len = val.as_u64();
                                    break;
                                }
                            }
                        }
                        let caps = v["capabilities"]
                            .as_array()
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|x| x.as_str().map(String::from))
                                    .collect()
                            })
                            .unwrap_or_default();

                        let md = ModelDetails {
                            name: model,
                            parameter_size: details["parameter_size"]
                                .as_str()
                                .unwrap_or("Unknown")
                                .to_string(),
                            quantization_level: details["quantization_level"]
                                .as_str()
                                .unwrap_or("Unknown")
                                .to_string(),
                            family: details["family"].as_str().unwrap_or("Unknown").to_string(),
                            format: details["format"].as_str().unwrap_or("Unknown").to_string(),
                            context_length: ctx_len,
                            capabilities: caps,
                            template: v["template"].as_str().unwrap_or("").to_string(),
                            parameters: v["parameters"].as_str().unwrap_or("").to_string(),
                            license: v["license"].as_str().unwrap_or("").to_string(),
                        };
                        let _ = tx.send(WorkerEvent::ModelDetailsLoaded(Ok(md)));
                    }
                    Err(e) => {
                        let _ = tx.send(WorkerEvent::ModelDetailsLoaded(Err(e.to_string())));
                    }
                }
            }
            Err(e) => {
                let _ = tx.send(WorkerEvent::ModelDetailsLoaded(Err(e.to_string())));
            }
        }
        egui_ctx.request_repaint();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oom_detector_catches_cuda_host_allocation_failure() {
        let err = r#"{"error":"llama-server reported out-of-memory during startup: ggml_backend_buft_alloc_buffer_n_default: failed to allocate CUDA_Host buffer of size 323205120"}"#;
        assert!(is_oom_error(reqwest::StatusCode::INTERNAL_SERVER_ERROR, err));
        assert!(!is_oom_error(reqwest::StatusCode::BAD_REQUEST, err));
    }

    #[test]
    fn options_respect_low_vram_batch_and_gpu_layers() {
        let mut p = ModelProfile::default_for("llama3.2:3b");
        assert_eq!(p.num_ctx, 2048);
        assert_eq!(p.num_batch, 256);
        p.low_vram = true;
        p.num_gpu_layers = 12;
        let opts = build_options_json(&p);
        assert_eq!(opts["num_gpu"].as_i64(), Some(12));
        assert_eq!(opts["num_batch"].as_u64(), Some(256));
        assert_eq!(opts["low_vram"].as_bool(), Some(true));
    }
}
