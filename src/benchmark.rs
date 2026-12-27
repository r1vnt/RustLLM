use crate::agent;
use crate::ollama;
use crate::storage;
use crate::types::{EvalCase, EvalResult, ModelProfile, ThinkMode, WorkerEvent};
use eframe::egui;
use regex::Regex;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread;

const EVAL_SUITE_FILE: &str = "eval_suite.json";

pub fn eval_suite_path() -> PathBuf {
    storage::app_base_dir().join(EVAL_SUITE_FILE)
}

pub fn default_eval_suite() -> Vec<EvalCase> {
    vec![
        EvalCase {
            id: "math_integral".into(),
            prompt: "Evaluate $\\int_0^1 x^2\\,dx$ concisely and state the final fraction.".into(),
            json_schema: None,
            must_contain: vec!["1/3".into()],
            regex_match: Some(r"(\\frac\{1\}\{3\}|1/3)".into()),
            json_parse: false,
            verify_cmd: None,
        },
        EvalCase {
            id: "json_schema_extract".into(),
            prompt: "Extract into JSON: Local GPU has 8 GB VRAM and 3072 cores.".into(),
            json_schema: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "gpu": { "type": "string" },
                    "vram_gb": { "type": "integer" }
                },
                "required": ["gpu", "vram_gb"]
            })),
            must_contain: vec!["3050".into(), "4".into()],
            regex_match: None,
            json_parse: true,
            verify_cmd: None,
        },
        EvalCase {
            id: "rust_ownership".into(),
            prompt: "In one short sentence, explain why cloning or splitting borrows fixes E0502 in Rust.".into(),
            json_schema: None,
            must_contain: vec!["borrow".into()],
            regex_match: None,
            json_parse: false,
            verify_cmd: None,
        },
    ]
}

pub fn load_or_init_eval_suite() -> Vec<EvalCase> {
    let path = eval_suite_path();
    if let Ok(raw) = std::fs::read_to_string(&path) {
        if let Ok(cases) = serde_json::from_str::<Vec<EvalCase>>(&raw) {
            if !cases.is_empty() {
                return cases;
            }
        }
    }
    let defaults = default_eval_suite();
    let _ = save_eval_suite(&defaults);
    defaults
}

pub fn save_eval_suite(cases: &[EvalCase]) -> Result<(), String> {
    let json = serde_json::to_string_pretty(cases).map_err(|e| e.to_string())?;
    std::fs::write(eval_suite_path(), json).map_err(|e| e.to_string())
}

pub fn evaluate_checks(case: &EvalCase, response: &str, workspace: &Path) -> (bool, String) {
    let mut notes = Vec::new();
    let mut passed = true;

    for needle in &case.must_contain {
        if !needle.is_empty() && !response.contains(needle) {
            passed = false;
            notes.push(format!("missing '{needle}'"));
        }
    }

    if let Some(pat) = &case.regex_match {
        if !pat.trim().is_empty() {
            match Regex::new(pat) {
                Ok(re) => {
                    if !re.is_match(response) {
                        passed = false;
                        notes.push("regex mismatch".into());
                    }
                }
                Err(e) => {
                    passed = false;
                    notes.push(format!("bad regex: {e}"));
                }
            }
        }
    }

    if case.json_parse {
        if serde_json::from_str::<serde_json::Value>(response.trim()).is_err() {
            passed = false;
            notes.push("invalid JSON".into());
        }
    }

    if let Some(cmd) = &case.verify_cmd {
        if !cmd.trim().is_empty() {
            let out = agent::run_powershell_with_timeout(workspace, cmd, 15);
            if !out.starts_with("Exit code: 0") {
                passed = false;
                notes.push("verify_cmd failed".into());
            }
        }
    }

    if passed {
        (true, "OK".into())
    } else {
        (false, notes.join("; "))
    }
}

pub fn compute_eval_metrics(
    prompt_eval_count: u64,
    prompt_eval_cached_count: u64,
    prompt_eval_duration_ns: u64,
    eval_count: u64,
    eval_duration_ns: u64,
) -> (f64, f64, f64) {
    let uncached_prompt = prompt_eval_count.saturating_sub(prompt_eval_cached_count);
    let prompt_tok_s = if prompt_eval_duration_ns > 0 {
        uncached_prompt as f64 / (prompt_eval_duration_ns as f64 / 1e9)
    } else {
        0.0
    };
    let eval_tok_s = if eval_duration_ns > 0 {
        eval_count as f64 / (eval_duration_ns as f64 / 1e9)
    } else {
        0.0
    };
    let cache_hit_pct = if prompt_eval_count > 0 {
        ((prompt_eval_cached_count as f64 / prompt_eval_count as f64) * 100.0).min(100.0)
    } else {
        0.0
    };
    (prompt_tok_s, eval_tok_s, cache_hit_pct)
}

#[allow(clippy::too_many_arguments)]
pub fn run_benchmark_suite_async(
    suite: Vec<EvalCase>,
    models_and_profiles: Vec<(String, ModelProfile)>,
    seed: Option<i64>,
    warmup: bool,
    repetitions: u32,
    prev_loaded: Option<String>,
    workspace: PathBuf,
    tx: Sender<WorkerEvent>,
    cancel: Arc<AtomicBool>,
    egui_ctx: egui::Context,
) {
    thread::spawn(move || {
        let client = ollama::build_http_client(None);

        if let Some(old) = prev_loaded {
            if models_and_profiles.first().map(|(m, _)| m.as_str()) != Some(old.as_str()) {
                let _ = tx.send(WorkerEvent::BenchProgress(format!("Unloading {old}…")));
                egui_ctx.request_repaint();
                ollama::unload_model_sync(&client, &old);
            }
        }

        let reps = repetitions.max(1);
        for (m_idx, (model, prof)) in models_and_profiles.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }

            if warmup && !suite.is_empty() {
                let _ = tx.send(WorkerEvent::BenchProgress(format!(
                    "Warming up {model}…"
                )));
                egui_ctx.request_repaint();
                let _ = run_single_eval_call(&client, model, prof, &suite[0], seed);
            }

            for (c_idx, case) in suite.iter().enumerate() {
                for rep in 1..=reps {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let _ = tx.send(WorkerEvent::BenchProgress(format!(
                        "{model} · Case {}/{} ({}) · Rep {rep}/{reps}",
                        c_idx + 1,
                        suite.len(),
                        case.id
                    )));
                    egui_ctx.request_repaint();

                    let res = match run_single_eval_call(&client, model, prof, case, seed) {
                        Ok(raw) => {
                            let (passed, check_detail) =
                                evaluate_checks(case, &raw.content, &workspace);
                            let (prompt_tok_s, eval_tok_s, cache_hit_pct) = compute_eval_metrics(
                                raw.prompt_eval_count,
                                raw.prompt_eval_cached_count,
                                raw.prompt_eval_duration_ns,
                                raw.eval_count,
                                raw.eval_duration_ns,
                            );
                            EvalResult {
                                case_id: case.id.clone(),
                                model: model.clone(),
                                repetition: rep,
                                passed,
                                check_detail,
                                load_secs: raw.load_duration_ns as f64 / 1e9,
                                prompt_eval_count: raw.prompt_eval_count,
                                prompt_eval_cached_count: raw.prompt_eval_cached_count,
                                prompt_tok_s,
                                eval_count: raw.eval_count,
                                eval_tok_s,
                                cache_hit_pct,
                                done_reason: raw.done_reason,
                                response_preview: agent::truncate_chars(raw.content.trim(), 160),
                            }
                        }
                        Err(e) => EvalResult {
                            case_id: case.id.clone(),
                            model: model.clone(),
                            repetition: rep,
                            passed: false,
                            check_detail: e,
                            load_secs: 0.0,
                            prompt_eval_count: 0,
                            prompt_eval_cached_count: 0,
                            prompt_tok_s: 0.0,
                            eval_count: 0,
                            eval_tok_s: 0.0,
                            cache_hit_pct: 0.0,
                            done_reason: "error".into(),
                            response_preview: String::new(),
                        },
                    };
                    let _ = tx.send(WorkerEvent::BenchCaseDone(res));
                    egui_ctx.request_repaint();
                }
            }

            if m_idx + 1 < models_and_profiles.len() && !cancel.load(Ordering::Relaxed) {
                let next_model = &models_and_profiles[m_idx + 1].0;
                if next_model != model {
                    let _ = tx.send(WorkerEvent::BenchProgress(format!(
                        "Unloading {model} before {next_model} (RAM-safe sequential)…"
                    )));
                    egui_ctx.request_repaint();
                    ollama::unload_model_sync(&client, model);
                }
            }
        }

        let _ = tx.send(WorkerEvent::BenchFinished);
        egui_ctx.request_repaint();
    });
}

struct RawEvalResponse {
    content: String,
    load_duration_ns: u64,
    prompt_eval_count: u64,
    prompt_eval_cached_count: u64,
    prompt_eval_duration_ns: u64,
    eval_count: u64,
    eval_duration_ns: u64,
    done_reason: String,
}

fn run_single_eval_call(
    client: &reqwest::blocking::Client,
    model: &str,
    prof: &ModelProfile,
    case: &EvalCase,
    seed: Option<i64>,
) -> Result<RawEvalResponse, String> {
    let mut options = serde_json::json!({
        "num_gpu": if prof.use_gpu { 99 } else { 0 },
        "num_ctx": prof.num_ctx,
        "num_thread": prof.num_thread,
        "temperature": prof.temperature,
        "top_p": prof.top_p,
        "repeat_penalty": prof.repeat_penalty,
        "presence_penalty": prof.presence_penalty,
        "num_predict": prof.num_predict
    });
    if let Some(s) = seed {
        options["seed"] = serde_json::json!(s);
    }

    let mut body = serde_json::json!({
        "model": model,
        "messages": [
            { "role": "user", "content": case.prompt }
        ],
        "stream": false,
        "keep_alive": "5m",
        "options": options
    });
    if let Some(schema) = &case.json_schema {
        body["format"] = schema.clone();
    }
    match prof.think_mode {
        ThinkMode::On => body["think"] = serde_json::json!(true),
        ThinkMode::Off => body["think"] = serde_json::json!(false),
        ThinkMode::Default => {}
    }

    let resp = client
        .post(format!("{}/api/chat", ollama::api_base()))
        .json(&body)
        .send()
        .map_err(|e| format!("Request error: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }

    let v: serde_json::Value = resp.json().map_err(|e| format!("JSON decode error: {e}"))?;
    Ok(RawEvalResponse {
        content: v["message"]["content"].as_str().unwrap_or("").to_string(),
        load_duration_ns: v["load_duration"].as_u64().unwrap_or(0),
        prompt_eval_count: v["prompt_eval_count"].as_u64().unwrap_or(0),
        prompt_eval_cached_count: v["prompt_eval_cached_count"].as_u64().unwrap_or(0),
        prompt_eval_duration_ns: v["prompt_eval_duration"].as_u64().unwrap_or(0),
        eval_count: v["eval_count"].as_u64().unwrap_or(0),
        eval_duration_ns: v["eval_duration"].as_u64().unwrap_or(0),
        done_reason: v["done_reason"].as_str().unwrap_or("stop").to_string(),
    })
}

pub fn export_results_csv(results: &[EvalResult]) -> String {
    let mut out = String::from(
        "case_id,model,rep,passed,check_detail,load_secs,prompt_eval_count,prompt_eval_cached_count,prompt_tok_s,eval_count,eval_tok_s,cache_hit_pct,done_reason\n",
    );
    for r in results {
        let detail = r.check_detail.replace('"', "\"\"");
        out.push_str(&format!(
            "{},{},{},{},\"{}\",{:.3},{},{},{:.2},{},{:.2},{:.1},{}\n",
            r.case_id,
            r.model,
            r.repetition,
            r.passed,
            detail,
            r.load_secs,
            r.prompt_eval_count,
            r.prompt_eval_cached_count,
            r.prompt_tok_s,
            r.eval_count,
            r.eval_tok_s,
            r.cache_hit_pct,
            r.done_reason
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_checks_and_metrics_work() {
        let case = EvalCase {
            id: "json_test".into(),
            prompt: "p".into(),
            json_schema: None,
            must_contain: vec!["3050".into()],
            regex_match: Some(r"4\b".into()),
            json_parse: true,
            verify_cmd: None,
        };
        let (ok, _) = evaluate_checks(&case, r#"{"gpu":"RTX 3050","vram_gb":4}"#, Path::new("."));
        assert!(ok);

        let (p_tps, e_tps, hit) = compute_eval_metrics(1000, 800, 2_000_000_000, 100, 2_000_000_000);
        assert!((p_tps - 100.0).abs() < 0.01);
        assert!((e_tps - 50.0).abs() < 0.01);
        assert!((hit - 80.0).abs() < 0.01);
    }
}
