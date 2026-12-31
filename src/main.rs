#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

mod agent;
mod attachments;
mod benchmark;
mod buddy;
mod latex_view;
mod ollama;
mod pi_cli;
mod presets;
mod safety;
mod storage;
mod tools_extra;
mod types;

use eframe::egui;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use presets::PROMPT_PRESETS;
use types::{
    AgentTelemetry, AppTab, ApprovalRequest, ArenaSlot, ArenaState, BenchmarkState, ChatMsg,
    ChatSession, EvalCase, LoadPhase, ModelDetails, ModelProfile, PendingAttachment, PullState,
    SavedConfig, SystemStats, ThinkMode, ToolDecision, ToolLoadout, UndoEntry, WorkerEvent,
};

enum PaneAction {
    None,
    Send { chat_id: String },
    SplitAt { chat_id: String, msg_idx: usize },
    CloseRightPane,
    Regenerate { chat_id: String, msg_idx: usize },
    SaveEdit { chat_id: String, msg_idx: usize, new_text: String },
    OpenLatex { chat_id: String },
    PasteClipboard { chat_id: String },
    SpawnBuddy { chat_id: String },
    PersistChat { chat_id: String },
    Focused(String),
    SetStatus(String),
}

fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn extract_fenced_code(text: &str) -> Option<String> {
    let mut blocks = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        let after_start = &rest[start + 3..];
        let body_start = after_start.find('\n').map(|n| n + 1).unwrap_or(0);
        let after_lang = &after_start[body_start..];
        if let Some(end) = after_lang.find("```") {
            blocks.push(after_lang[..end].trim_end().to_string());
            rest = &after_lang[end + 3..];
        } else {
            break;
        }
    }
    if blocks.is_empty() {
        None
    } else {
        Some(blocks.join("\n\n"))
    }
}

struct LlmHubApp {
    active_tab: AppTab,
    models: Vec<String>,
    model_sizes: HashMap<String, u64>,
    selected_model: String,
    config: SavedConfig,
    active_preset_idx: usize,

    auto_route: bool,
    auto_unload: bool,
    auto_latex_popup: bool,
    last_model: Option<String>,

    // Session store & split-pane state
    chats: Vec<ChatSession>,
    next_chat_counter: u64,
    left_chat_id: String,
    right_chat_id: Option<String>,
    active_target_chat: Option<String>,
    focused_chat_id: String,
    show_history: bool,
    history_search: String,

    thumb_textures: HashMap<String, egui::TextureHandle>,

    // Arena / Compare state
    arena: ArenaState,
    arena_cancel: Arc<AtomicBool>,

    // Model manager state
    pull_state: PullState,
    inspected_model: Option<ModelDetails>,
    inspect_error: Option<String>,
    confirm_delete_model: Option<String>,

    // Agent harness state
    agent_enabled: bool,
    tool_loadout: ToolLoadout,
    allow_web_tools: bool,
    ollama_url_input: String,
    workspace_root: String,
    max_tool_steps: usize,
    pending_approval: Option<ApprovalRequest>,
    deny_reason: String,
    tool_activity: String,
    agent_telemetry: Option<AgentTelemetry>,
    last_undo: Vec<UndoEntry>,

    // Benchmark harness state
    benchmark: BenchmarkState,
    bench_cancel: Arc<AtomicBool>,

    // Worker & telemetry
    load_phase: LoadPhase,
    cancel_flag: Arc<AtomicBool>,
    tx: Sender<WorkerEvent>,
    rx: Receiver<WorkerEvent>,
    stats: Arc<Mutex<SystemStats>>,
    status_note: String,
}

impl LlmHubApp {
    fn new() -> Self {
        let config = storage::load_config();
        if !config.ollama_url.trim().is_empty() {
            ollama::set_api_base(&config.ollama_url);
        }
        let ollama_url_input = ollama::api_base();

        let (tx, rx) = mpsc::channel();
        let stats = Arc::new(Mutex::new(SystemStats::default()));
        ollama::spawn_telemetry_thread(Arc::clone(&stats));
        ollama::refresh_models_async(tx.clone());

        let mut chats = storage::load_all_sessions();
        let mut next_chat_counter = (chats.len() as u64) + 1;
        if chats.is_empty() {
            chats.push(ChatSession {
                id: storage::new_session_id(),
                title: "Chat #1".into(),
                updated_unix: storage::now_unix_secs(),
                parent_id: None,
                fork_msg_idx: None,
                messages: Vec::new(),
                draft_input: String::new(),
                model_override: None,
                pending_attachments: Vec::new(),
                editing_msg_idx: None,
                editing_text: String::new(),
                last_ctx_used: 0,
                last_ctx_limit: 0,
                last_kv_hit_pct: None,
            });
            next_chat_counter = 2;
        }
        let left_chat_id = chats[0].id.clone();

        Self {
            active_tab: AppTab::Chat,
            models: Vec::new(),
            model_sizes: HashMap::new(),
            selected_model: String::new(),
            config,
            active_preset_idx: 0,
            auto_route: false,
            auto_unload: true,
            auto_latex_popup: true,
            last_model: None,
            chats,
            next_chat_counter,
            left_chat_id: left_chat_id.clone(),
            right_chat_id: None,
            active_target_chat: None,
            focused_chat_id: left_chat_id,
            show_history: false,
            history_search: String::new(),
            thumb_textures: HashMap::new(),
            arena: ArenaState::default(),
            arena_cancel: Arc::new(AtomicBool::new(false)),
            pull_state: PullState::default(),
            inspected_model: None,
            inspect_error: None,
            confirm_delete_model: None,
            agent_enabled: false,
            tool_loadout: ToolLoadout::CoreCode,
            allow_web_tools: false,
            ollama_url_input,
            workspace_root: std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .to_string_lossy()
                .to_string(),
            max_tool_steps: 8,
            pending_approval: None,
            deny_reason: String::new(),
            tool_activity: String::new(),
            agent_telemetry: None,
            last_undo: Vec::new(),
            benchmark: BenchmarkState {
                suite: benchmark::load_or_init_eval_suite(),
                ..Default::default()
            },
            bench_cancel: Arc::new(AtomicBool::new(false)),
            load_phase: LoadPhase::Idle,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            tx,
            rx,
            stats,
            status_note: String::new(),
        }
    }

    fn create_new_chat(&mut self) -> String {
        let id = storage::new_session_id();
        let num = self.next_chat_counter;
        self.next_chat_counter += 1;
        self.chats.insert(
            0,
            ChatSession {
                id: id.clone(),
                title: format!("Chat #{}", num),
                updated_unix: storage::now_unix_secs(),
                parent_id: None,
                fork_msg_idx: None,
                messages: Vec::new(),
                draft_input: String::new(),
                model_override: None,
                pending_attachments: Vec::new(),
                editing_msg_idx: None,
                editing_text: String::new(),
                last_ctx_used: 0,
                last_ctx_limit: 0,
                last_kv_hit_pct: None,
            },
        );
        self.focused_chat_id = id.clone();
        id
    }

    fn split_chat_at(&mut self, source_id: &str, msg_idx: usize) {
        let Some(src) = self.chats.iter().find(|c| c.id == source_id).cloned() else {
            return;
        };
        let end = (msg_idx + 1).min(src.messages.len());
        let new_id = storage::new_session_id();
        let base_title = if src.title.starts_with("Chat #") {
            storage::derive_title(&src.messages[..end])
        } else {
            src.title.clone()
        };
        let branch = ChatSession {
            id: new_id.clone(),
            title: format!("{} ↳ branch #{}", base_title, msg_idx + 1),
            updated_unix: storage::now_unix_secs(),
            parent_id: Some(source_id.to_string()),
            fork_msg_idx: Some(msg_idx),
            messages: src.messages[..end].to_vec(),
            draft_input: String::new(),
            model_override: src.model_override.clone(),
            pending_attachments: Vec::new(),
            editing_msg_idx: None,
            editing_text: String::new(),
            last_ctx_used: src.last_ctx_used,
            last_ctx_limit: src.last_ctx_limit,
            last_kv_hit_pct: src.last_kv_hit_pct,
        };
        storage::save_session(&branch);
        self.chats.push(branch);
        self.left_chat_id = source_id.to_string();
        self.right_chat_id = Some(new_id.clone());
        self.focused_chat_id = new_id;
        self.status_note = format!("Split branch #{} into right pane", msg_idx + 1);
    }

    fn delete_chat(&mut self, id: &str) {
        storage::delete_session(id);
        self.chats.retain(|c| c.id != id);
        if self.chats.is_empty() {
            let new_id = self.create_new_chat();
            self.left_chat_id = new_id;
        } else if self.left_chat_id == id {
            self.left_chat_id = self.chats[0].id.clone();
        }
        if self.right_chat_id.as_deref() == Some(id) {
            self.right_chat_id = None;
        }
        if self.focused_chat_id == id {
            self.focused_chat_id = self.left_chat_id.clone();
        }
    }

    fn chat_by_id(&self, id: &str) -> Option<&ChatSession> {
        self.chats.iter().find(|c| c.id == id)
    }

    fn chat_by_id_mut(&mut self, id: &str) -> Option<&mut ChatSession> {
        self.chats.iter_mut().find(|c| c.id == id)
    }

    fn persist_chat(&mut self, id: &str) {
        if let Some(chat) = self.chat_by_id_mut(id) {
            if !chat.messages.is_empty() {
                if chat.title.starts_with("Chat #") || chat.title == "New Chat" {
                    chat.title = storage::derive_title(&chat.messages);
                }
                chat.updated_unix = storage::now_unix_secs();
                storage::save_session(chat);
            }
        }
    }

    fn current_profile_mut(&mut self) -> Option<&mut ModelProfile> {
        if self.selected_model.is_empty() {
            return None;
        }
        let key = self.selected_model.clone();
        Some(
            self.config
                .profiles
                .entry(key.clone())
                .or_insert_with(|| ModelProfile::default_for(&key)),
        )
    }

    fn profile_for(&mut self, model: &str) -> ModelProfile {
        self.config
            .profiles
            .entry(model.to_string())
            .or_insert_with(|| ModelProfile::default_for(model))
            .clone()
    }

    fn effective_system_prompt(&self, prof: &ModelProfile) -> String {
        if let Some(preset) = PROMPT_PRESETS.get(self.active_preset_idx) {
            if let Some(p) = preset.prompt {
                return p.to_string();
            }
        }
        prof.system_prompt.clone()
    }

    fn estimate_load_secs(&self, model: &str) -> f32 {
        if let Some(p) = self.config.profiles.get(model) {
            if let Some(secs) = p.last_load_secs {
                return secs.max(1.5);
            }
        }
        let bytes = self.model_sizes.get(model).copied().unwrap_or(3_000_000_000);
        ((bytes as f32) / 280_000_000.0).clamp(3.0, 45.0)
    }

    fn pick_model(&self, prompt: &str, override_model: Option<&str>) -> (String, &'static str) {
        if let Some(m) = override_model {
            if !m.is_empty() {
                return (m.to_string(), "BRANCH");
            }
        }
        if !self.auto_route {
            return (self.selected_model.clone(), "MANUAL");
        }
        let p = prompt.to_lowercase();
        let first_match = |prefs: &[&str]| -> String {
            for pref in prefs {
                if let Some(m) = self.models.iter().find(|x| x.to_lowercase().contains(pref)) {
                    return m.clone();
                }
            }
            self.selected_model.clone()
        };

        if p.contains("python") || p.contains("rust") || p.contains("code") || p.contains("```") {
            (
                first_match(&["qwen3.5:4b", "coder", "qwen", "deepseek", "codellama", "gemma4:e4b"]),
                "CODE",
            )
        } else if p.contains("prove")
            || p.contains("derive")
            || p.contains("integral")
            || ollama::contains_latex(prompt)
        {
            (
                first_match(&["gemma4:e4b", "r1", "qwen", "gemma", "llama"]),
                "DEEP",
            )
        } else if p.split_whitespace().count() < 10 {
            (
                first_match(&["llama3.2:3b", "1b", "2b", "3b", "mini", "nano", "flash", "gemma4:e2b"]),
                "FAST",
            )
        } else {
            (
                first_match(&["gemma4:e2b", "gemma4:e4b", "gemma", "llama", "qwen"]),
                "GENERAL",
            )
        }
    }

    fn open_latex_window_for(&self, chat_id: &str) {
        let Some(chat) = self.chat_by_id(chat_id) else {
            return;
        };
        let tmp = std::env::temp_dir().join("llm_hub_latex.json");
        if let Ok(json) = serde_json::to_string(&chat.messages) {
            if std::fs::write(&tmp, json).is_ok() {
                if let Ok(exe) = std::env::current_exe() {
                    let _ = Command::new(exe)
                        .arg("--latex-view")
                        .arg(tmp.to_string_lossy().to_string())
                        .spawn();
                }
            }
        }
    }

    fn preload_selected(&mut self, ctx: &egui::Context) {
        if self.selected_model.is_empty() || !matches!(self.load_phase, LoadPhase::Idle) {
            return;
        }
        let model = self.selected_model.clone();
        let prof = self.profile_for(&model);

        self.load_phase = LoadPhase::Loading {
            model: model.clone(),
            started: std::time::Instant::now(),
            est_secs: self.estimate_load_secs(&model),
        };
        self.last_model = Some(model.clone());
        ollama::preload_model_async(model, prof, self.auto_unload, self.tx.clone(), ctx.clone());
    }

    fn dispatch_generation(&mut self, chat_id: &str, ctx: &egui::Context, route_hint: &str) {
        if !matches!(self.load_phase, LoadPhase::Idle) {
            return;
        }
        let (last_user_text, override_model) = {
            let Some(chat) = self.chat_by_id(chat_id) else {
                return;
            };
            let txt = chat
                .messages
                .iter()
                .rev()
                .find(|m| m.role == "user")
                .map(|m| m.content.clone())
                .unwrap_or_default();
            (txt, chat.model_override.clone())
        };

        let (active_model, route_tag) =
            self.pick_model(&last_user_text, override_model.as_deref());
        if active_model.is_empty() {
            return;
        }
        let tag = if route_hint.is_empty() {
            route_tag
        } else {
            route_hint
        };
        let prof = self.profile_for(&active_model);
        let sys_prompt = self.effective_system_prompt(&prof);
        let est = self.estimate_load_secs(&active_model);

        let history_for_api = {
            let Some(chat) = self.chat_by_id_mut(chat_id) else {
                return;
            };
            let hist = chat.messages.clone();
            chat.messages.push(ChatMsg {
                role: "assistant".into(),
                content: String::new(),
                thinking: String::new(),
                meta: format!("[{}] {} · Waiting for model...", tag, active_model),
                images: Vec::new(),
                attachments: Vec::new(),
            });
            hist
        };

        self.active_target_chat = Some(chat_id.to_string());
        self.last_model = Some(active_model.clone());
        self.load_phase = LoadPhase::Loading {
            model: active_model.clone(),
            started: std::time::Instant::now(),
            est_secs: est,
        };
        self.cancel_flag.store(false, Ordering::Relaxed);
        self.tool_activity.clear();
        self.persist_chat(chat_id);

        if self.agent_enabled {
            self.last_undo.clear();
            agent::send_agent_chat_async(
                chat_id.to_string(),
                active_model,
                prof,
                sys_prompt,
                history_for_api,
                self.auto_unload,
                PathBuf::from(&self.workspace_root),
                self.tool_loadout,
                self.allow_web_tools,
                self.config.ollama_api_key.clone(),
                self.max_tool_steps,
                Arc::clone(&self.stats),
                self.tx.clone(),
                Arc::clone(&self.cancel_flag),
                ctx.clone(),
            );
        } else {
            ollama::send_chat_async(
                active_model,
                prof,
                sys_prompt,
                history_for_api,
                self.auto_unload,
                self.tx.clone(),
                Arc::clone(&self.cancel_flag),
                ctx.clone(),
            );
        }
    }

    fn spawn_buddy_in_chat(&mut self, chat_id: &str, arg: &str) {
        let stats_snap = self.stats.lock().map(|s| s.clone()).unwrap_or_default();
        let ferris = buddy::render_ferris_buddy(arg, &stats_snap);
        if let Some(chat) = self.chat_by_id_mut(chat_id) {
            let user_line = if arg.trim().is_empty() {
                "/buddy".to_string()
            } else {
                format!("/buddy {}", arg.trim())
            };
            chat.messages.push(ChatMsg {
                role: "user".into(),
                content: user_line,
                thinking: String::new(),
                meta: String::new(),
                images: Vec::new(),
                attachments: Vec::new(),
            });
            chat.messages.push(ChatMsg {
                role: "assistant".into(),
                content: ferris,
                thinking: String::new(),
                meta: "🦀 Ferris Buddy".into(),
                images: Vec::new(),
                attachments: Vec::new(),
            });
        }
        self.persist_chat(chat_id);
    }

    fn undo_last_turn(&mut self) {
        let count = self.last_undo.len();
        for entry in self.last_undo.drain(..).rev() {
            match entry.original_bytes {
                Some(bytes) => {
                    if let Some(p) = entry.path.parent() {
                        let _ = std::fs::create_dir_all(p);
                    }
                    let _ = std::fs::write(&entry.path, bytes);
                }
                None => {
                    let _ = std::fs::remove_file(&entry.path);
                }
            }
        }
        self.status_note = format!("Reverted {count} file(s) from last agent turn");
    }

    fn send_prompt_for_chat(&mut self, chat_id: &str, ctx: &egui::Context) {
        if let Some(raw) = self.chat_by_id(chat_id).map(|c| c.draft_input.trim().to_string()) {
            let lower = raw.to_ascii_lowercase();
            if lower == "/buddy" || lower.starts_with("/buddy ") {
                let arg = raw[6..].trim().to_string();
                if let Some(chat) = self.chat_by_id_mut(chat_id) {
                    chat.draft_input.clear();
                }
                self.spawn_buddy_in_chat(chat_id, &arg);
                return;
            }
        }

        if !matches!(self.load_phase, LoadPhase::Idle) {
            return;
        }
        storage::save_config(&self.config);

        let has_model = {
            let ov = self
                .chat_by_id(chat_id)
                .and_then(|c| c.model_override.as_ref())
                .map(|m| !m.is_empty())
                .unwrap_or(false);
            ov || !self.selected_model.is_empty()
        };
        if !has_model {
            return;
        }

        let ready = {
            let Some(chat) = self.chat_by_id_mut(chat_id) else {
                return;
            };
            let raw_prompt = chat.draft_input.trim().to_string();
            if raw_prompt.is_empty() && chat.pending_attachments.is_empty() {
                false
            } else {
                chat.draft_input.clear();
                let (full_content, images, attach_labels) =
                    attachments::format_prompt_with_attachments(
                        &raw_prompt,
                        &chat.pending_attachments,
                    );
                chat.pending_attachments.clear();
                chat.messages.push(ChatMsg {
                    role: "user".into(),
                    content: full_content,
                    thinking: String::new(),
                    meta: String::new(),
                    images,
                    attachments: attach_labels,
                });
                true
            }
        };

        if ready {
            self.dispatch_generation(chat_id, ctx, "");
        }
    }

    fn regenerate_at(&mut self, chat_id: &str, assistant_idx: usize, ctx: &egui::Context) {
        if !matches!(self.load_phase, LoadPhase::Idle) {
            return;
        }
        let can_regen = {
            let Some(chat) = self.chat_by_id_mut(chat_id) else {
                return;
            };
            if assistant_idx >= chat.messages.len() {
                false
            } else {
                chat.messages.truncate(assistant_idx);
                chat.messages.last().map(|m| m.role.as_str()) == Some("user")
            }
        };
        if can_regen {
            self.dispatch_generation(chat_id, ctx, "REGEN");
        }
    }

    fn rerun_edited_user(
        &mut self,
        chat_id: &str,
        user_idx: usize,
        new_text: String,
        ctx: &egui::Context,
    ) {
        if !matches!(self.load_phase, LoadPhase::Idle) {
            return;
        }
        let trimmed = new_text.trim();
        if trimmed.is_empty() {
            return;
        }
        let ok = {
            let Some(chat) = self.chat_by_id_mut(chat_id) else {
                return;
            };
            if user_idx >= chat.messages.len() {
                false
            } else {
                chat.messages[user_idx].content = trimmed.to_string();
                chat.messages.truncate(user_idx + 1);
                true
            }
        };
        if ok {
            self.dispatch_generation(chat_id, ctx, "EDITED");
        }
    }

    fn process_worker_events(&mut self) {
        let mut trigger_latex_chat: Option<String> = None;
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                WorkerEvent::ModelsFetched(list) => {
                    self.models = list.iter().map(|(n, _)| n.clone()).collect();
                    self.model_sizes = list.into_iter().collect();
                    if self.selected_model.is_empty() || !self.models.contains(&self.selected_model) {
                        self.selected_model = self.models.first().cloned().unwrap_or_default();
                    }
                    if self.arena.model_a.is_empty() || !self.models.contains(&self.arena.model_a) {
                        self.arena.model_a = self.models.first().cloned().unwrap_or_default();
                    }
                    if self.arena.model_b.is_empty() || !self.models.contains(&self.arena.model_b) {
                        self.arena.model_b = self
                            .models
                            .get(1)
                            .or_else(|| self.models.first())
                            .cloned()
                            .unwrap_or_default();
                    }
                    if self.benchmark.model_a.is_empty()
                        || !self.models.contains(&self.benchmark.model_a)
                    {
                        self.benchmark.model_a = self.models.first().cloned().unwrap_or_default();
                    }
                    if self.benchmark.model_b.is_empty()
                        || !self.models.contains(&self.benchmark.model_b)
                    {
                        self.benchmark.model_b = self
                            .models
                            .get(1)
                            .or_else(|| self.models.first())
                            .cloned()
                            .unwrap_or_default();
                    }
                }
                WorkerEvent::Unloading(m) => {
                    self.load_phase = LoadPhase::Unloading {
                        model: m,
                        started: std::time::Instant::now(),
                    };
                }
                WorkerEvent::Loading(m) => {
                    let est = self.estimate_load_secs(&m);
                    self.load_phase = LoadPhase::Loading {
                        model: m,
                        started: std::time::Instant::now(),
                        est_secs: est,
                    };
                }
                WorkerEvent::FirstToken => {
                    let m = self.last_model.clone().unwrap_or_default();
                    self.load_phase = LoadPhase::Generating {
                        model: m,
                        started: std::time::Instant::now(),
                    };
                }
                WorkerEvent::ThinkingToken(t) => {
                    if let Some(tid) = self.active_target_chat.clone() {
                        if let Some(chat) = self.chat_by_id_mut(&tid) {
                            if let Some(last) = chat.messages.last_mut() {
                                last.thinking.push_str(&t);
                            }
                        }
                    }
                }
                WorkerEvent::Token(t) => {
                    if let Some(tid) = self.active_target_chat.clone() {
                        if let Some(chat) = self.chat_by_id_mut(&tid) {
                            if let Some(last) = chat.messages.last_mut() {
                                last.content.push_str(&t);
                            }
                        }
                    }
                }
                WorkerEvent::ApprovalNeeded(req) => {
                    self.pending_approval = Some(req);
                }
                WorkerEvent::ToolActivity(msg) => {
                    self.tool_activity = msg;
                }
                WorkerEvent::AgentTelemetry(t) => {
                    self.agent_telemetry = Some(t);
                }
                WorkerEvent::UndoRecorded(entries) => {
                    self.last_undo = entries;
                }
                WorkerEvent::Done {
                    model,
                    tok_s,
                    tokens,
                    prompt_tokens,
                    cached_tokens,
                    ctx_limit,
                    load_secs,
                } => {
                    self.load_phase = LoadPhase::Idle;
                    self.tool_activity.clear();
                    self.agent_telemetry = None;
                    if let Some(req) = self.pending_approval.take() {
                        let _ = req.reply_tx.send(ToolDecision::Deny("Run finished".into()));
                    }
                    let target_id = self.active_target_chat.take();
                    if let Some(ls) = load_secs {
                        if let Some(p) = self.config.profiles.get_mut(&model) {
                            p.last_load_secs = Some(ls);
                        }
                        storage::save_config(&self.config);
                    }
                    let dev = self
                        .config
                        .profiles
                        .get(&model)
                        .map(|p| if p.use_gpu { "GPU" } else { "CPU" })
                        .unwrap_or("GPU");
                    let load_str = load_secs
                        .map(|s| format!(" · loaded in {:.1}s", s))
                        .unwrap_or_default();

                    if let Some(tid) = target_id {
                        let auto_latex = self.auto_latex_popup;
                        if let Some(chat) = self.chat_by_id_mut(&tid) {
                            if prompt_tokens > 0 || tokens > 0 {
                                let total_prompt = if cached_tokens > prompt_tokens {
                                    prompt_tokens + cached_tokens
                                } else {
                                    prompt_tokens
                                };
                                chat.last_ctx_used = total_prompt + tokens;
                                chat.last_ctx_limit = ctx_limit;
                                chat.last_kv_hit_pct = if cached_tokens > 0 && total_prompt > 0 {
                                    Some(
                                        ((cached_tokens as f32 / total_prompt as f32) * 100.0)
                                            .min(100.0),
                                    )
                                } else {
                                    None
                                };
                            }
                            if let Some(last) = chat.messages.last_mut() {
                                last.meta = format!(
                                    "{} · {:.1} tok/s · {} tokens · {}{}",
                                    model, tok_s, tokens, dev, load_str
                                );
                                if auto_latex && ollama::contains_latex(&last.content) {
                                    trigger_latex_chat = Some(tid.clone());
                                }
                            }
                        }
                        self.persist_chat(&tid);
                    }
                }
                WorkerEvent::PreloadDone { model, load_secs } => {
                    self.load_phase = LoadPhase::Idle;
                    if load_secs == 0.0 && model == "All models unloaded" {
                        self.last_model = None;
                        self.status_note = model;
                    } else {
                        if let Some(p) = self.config.profiles.get_mut(&model) {
                            p.last_load_secs = Some(load_secs);
                        }
                        storage::save_config(&self.config);
                        self.status_note = format!("{} ready (loaded in {:.1}s)", model, load_secs);
                    }
                }
                WorkerEvent::ArenaPhase { slot, text } => {
                    let s = if slot == 0 {
                        &mut self.arena.slot_a
                    } else {
                        &mut self.arena.slot_b
                    };
                    s.phase = text;
                }
                WorkerEvent::ArenaThinking { slot, text } => {
                    let s = if slot == 0 {
                        &mut self.arena.slot_a
                    } else {
                        &mut self.arena.slot_b
                    };
                    s.thinking.push_str(&text);
                }
                WorkerEvent::ArenaToken { slot, text } => {
                    let s = if slot == 0 {
                        &mut self.arena.slot_a
                    } else {
                        &mut self.arena.slot_b
                    };
                    s.content.push_str(&text);
                }
                WorkerEvent::ArenaSlotDone { slot, meta } => {
                    let s = if slot == 0 {
                        &mut self.arena.slot_a
                    } else {
                        &mut self.arena.slot_b
                    };
                    s.meta = meta;
                    s.phase = "Done".into();
                    s.done = true;
                }
                WorkerEvent::ArenaError { slot, err } => {
                    let s = if slot == 0 {
                        &mut self.arena.slot_a
                    } else {
                        &mut self.arena.slot_b
                    };
                    s.error = Some(err);
                    s.phase = "Error".into();
                    s.done = true;
                }
                WorkerEvent::ArenaFinished => {
                    self.arena.running = false;
                    if !self.arena.model_b.is_empty() {
                        self.last_model = Some(self.arena.model_b.clone());
                    }
                }
                WorkerEvent::PullProgress {
                    status,
                    completed,
                    total,
                } => {
                    self.pull_state.status = status;
                    self.pull_state.completed = completed;
                    self.pull_state.total = total;
                }
                WorkerEvent::PullFinished { model, ok, msg } => {
                    self.pull_state.active = false;
                    self.pull_state.status = msg.clone();
                    self.status_note = msg;
                    if ok {
                        self.selected_model = model;
                        ollama::refresh_models_async(self.tx.clone());
                    }
                }
                WorkerEvent::ModelDeleted { model, ok, msg } => {
                    self.confirm_delete_model = None;
                    self.status_note = msg;
                    if ok {
                        if self.selected_model == model {
                            self.selected_model.clear();
                        }
                        if self.inspected_model.as_ref().map(|d| d.name.as_str()) == Some(&model) {
                            self.inspected_model = None;
                        }
                        ollama::refresh_models_async(self.tx.clone());
                    }
                }
                WorkerEvent::ModelDetailsLoaded(res) => match res {
                    Ok(d) => {
                        self.inspected_model = Some(d);
                        self.inspect_error = None;
                    }
                    Err(e) => {
                        self.inspect_error = Some(e);
                    }
                },
                WorkerEvent::BenchProgress(s) => {
                    self.benchmark.status = s;
                }
                WorkerEvent::BenchCaseDone(r) => {
                    self.benchmark.results.push(r);
                }
                WorkerEvent::BenchFinished => {
                    self.benchmark.running = false;
                    self.benchmark.status = "Benchmark suite finished.".into();
                }
                WorkerEvent::Error(e) => {
                    self.load_phase = LoadPhase::Idle;
                    self.tool_activity.clear();
                    self.agent_telemetry = None;
                    if let Some(req) = self.pending_approval.take() {
                        let _ = req.reply_tx.send(ToolDecision::Deny("Error".into()));
                    }
                    let tid = self.active_target_chat.take();
                    if let Some(id) = tid {
                        if let Some(chat) = self.chat_by_id_mut(&id) {
                            if let Some(last) = chat.messages.last_mut() {
                                if last.role == "assistant" && last.content.is_empty() {
                                    last.content = format!("[Error: {}]", e);
                                    continue;
                                }
                            }
                        }
                    }
                    self.status_note = e;
                }
            }
        }
        if let Some(tid) = trigger_latex_chat {
            self.open_latex_window_for(&tid);
        }
    }

    fn attach_clipboard_to(&mut self, chat_id: &str) {
        match attachments::paste_clipboard_image() {
            Ok(Some(att)) => {
                if let Some(chat) = self.chat_by_id_mut(chat_id) {
                    chat.pending_attachments.push(att);
                    self.status_note = "Attached screenshot from clipboard".into();
                }
            }
            Ok(None) => {
                self.status_note = "No image in clipboard".into();
            }
            Err(e) => self.status_note = e,
        }
    }

    fn handle_paste_and_drops(&mut self, ctx: &egui::Context) {
        if self.active_tab != AppTab::Chat {
            return;
        }
        let target_id = if self.chat_by_id(&self.focused_chat_id).is_some() {
            self.focused_chat_id.clone()
        } else {
            self.left_chat_id.clone()
        };

        let paste_shortcut =
            ctx.input(|i| (i.modifiers.ctrl || i.modifiers.command) && i.key_pressed(egui::Key::V));
        if paste_shortcut {
            if let Ok(Some(att)) = attachments::paste_clipboard_image() {
                if let Some(chat) = self.chat_by_id_mut(&target_id) {
                    chat.pending_attachments.push(att);
                    self.status_note = "Attached screenshot from clipboard".into();
                }
            }
        }

        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for f in dropped {
            match attachments::handle_dropped_file(&f) {
                Ok(att) => {
                    if let Some(chat) = self.chat_by_id_mut(&target_id) {
                        chat.pending_attachments.push(att);
                        self.status_note = "Attached dropped file".into();
                    }
                }
                Err(e) => {
                    self.status_note = e;
                }
            }
        }
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("sidebar").min_size(275.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("RustLLM");
                let stats_snap = self.stats.lock().map(|s| s.clone()).unwrap_or_default();
                if stats_snap.ollama_online {
                    ui.colored_label(
                        egui::Color32::from_rgb(74, 222, 128),
                        "● Ollama Connected",
                    );
                } else {
                    ui.colored_label(
                        egui::Color32::from_rgb(248, 113, 113),
                        "● Ollama Offline (start Ollama)",
                    );
                }
                ui.separator();

                // Sidebar Chat Selector + Split Pin
                ui.horizontal(|ui| {
                    ui.strong("Chats");
                    if ui.button("+ New").clicked() {
                        let id = self.create_new_chat();
                        self.left_chat_id = id;
                        self.active_tab = AppTab::Chat;
                    }
                });

                let chat_headers: Vec<(String, String, bool, usize)> = self
                    .chats
                    .iter()
                    .map(|c| {
                        (
                            c.id.clone(),
                            c.title.clone(),
                            c.parent_id.is_some(),
                            c.messages.len(),
                        )
                    })
                    .collect();

                let mut pin_right: Option<String> = None;
                let mut del_chat: Option<String> = None;

                egui::ScrollArea::vertical()
                    .id_salt("sidebar_chats_scroll")
                    .max_height(155.0)
                    .show(ui, |ui| {
                        for (id, title, is_branch, msg_count) in &chat_headers {
                            ui.horizontal(|ui| {
                                let prefix = if *is_branch { "  ↳ " } else { "" };
                                let selected = self.left_chat_id == *id;
                                let label = if *msg_count > 0 {
                                    format!("{}{} ({})", prefix, title, msg_count)
                                } else {
                                    format!("{}{}", prefix, title)
                                };
                                if ui.selectable_label(selected, label).clicked() {
                                    self.left_chat_id = id.clone();
                                    self.focused_chat_id = id.clone();
                                    self.active_tab = AppTab::Chat;
                                }
                                if ui
                                    .small_button("◫")
                                    .on_hover_text("Open in right split pane")
                                    .clicked()
                                {
                                    pin_right = Some(id.clone());
                                }
                                if chat_headers.len() > 1
                                    && ui.small_button("×").on_hover_text("Delete chat").clicked()
                                {
                                    del_chat = Some(id.clone());
                                }
                            });
                        }
                    });

                if let Some(id) = pin_right {
                    self.right_chat_id = Some(id.clone());
                    self.focused_chat_id = id;
                    self.active_tab = AppTab::Chat;
                }
                if let Some(id) = del_chat {
                    self.delete_chat(&id);
                }

                ui.separator();
                ui.checkbox(&mut self.auto_route, "Auto-Route by Task");
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("model_select")
                        .selected_text(if self.selected_model.is_empty() {
                            "No models found"
                        } else {
                            &self.selected_model
                        })
                        .show_ui(ui, |ui| {
                            for m in &self.models {
                                ui.selectable_value(&mut self.selected_model, m.clone(), m);
                            }
                        });
                    if ui.button("↻").on_hover_text("Refresh model list").clicked() {
                        ollama::refresh_models_async(self.tx.clone());
                    }
                });

                if ui.button("Preload Selected Model").clicked() {
                    let ctx = ui.ctx().clone();
                    self.preload_selected(&ctx);
                }

                ui.checkbox(&mut self.auto_unload, "Auto-unload on switch");
                ui.checkbox(&mut self.auto_latex_popup, "Auto-open LaTeX (WebView2)");

                ui.separator();
                let active_label = self.selected_model.clone();
                ui.strong(format!("Settings for: {}", active_label));

                let mut do_save = false;
                let mut do_reset = false;
                let mut apply_preset_to_profile = false;
                let active_preset_idx = self.active_preset_idx;

                ui.horizontal(|ui| {
                    ui.label("Preset:");
                    egui::ComboBox::from_id_salt("system_preset_combo")
                        .selected_text(
                            PROMPT_PRESETS
                                .get(self.active_preset_idx)
                                .map(|p| p.name)
                                .unwrap_or("Profile Default"),
                        )
                        .show_ui(ui, |ui| {
                            for (i, preset) in PROMPT_PRESETS.iter().enumerate() {
                                ui.selectable_value(&mut self.active_preset_idx, i, preset.name);
                            }
                        });
                });

                let cpu_max = types::logical_cpu_count().max(1);
                let max_ctx: u32 = if stats_snap.ram_total_gb >= 24.0 {
                    65536
                } else if stats_snap.ram_total_gb >= 12.0 {
                    32768
                } else {
                    16384
                };

                ui.horizontal(|ui| {
                    ui.label("Ollama:");
                    let url_resp = ui.add(
                        egui::TextEdit::singleline(&mut self.ollama_url_input)
                            .desired_width(145.0),
                    );
                    if (url_resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        || ui.small_button("Set").clicked()
                    {
                        ollama::set_api_base(&self.ollama_url_input);
                        self.ollama_url_input = ollama::api_base();
                        self.config.ollama_url = self.ollama_url_input.clone();
                        storage::save_config(&self.config);
                        ollama::refresh_models_async(self.tx.clone());
                    }
                });

                if let Some(prof) = self.current_profile_mut() {
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut prof.use_gpu, true, "GPU (Offload)");
                        ui.selectable_value(&mut prof.use_gpu, false, "CPU Only");
                    });
                    if prof.use_gpu {
                        ui.add(
                            egui::Slider::new(&mut prof.num_gpu_layers, -1..=99)
                                .text("GPU Layers (-1=All)"),
                        );
                        ui.checkbox(&mut prof.low_vram, "Low VRAM Mode (saves RAM/CUDA_Host)");
                    }
                    ui.add(
                        egui::Slider::new(&mut prof.num_ctx, 512..=max_ctx)
                            .step_by(512.0)
                            .text("Context"),
                    );
                    ui.add(
                        egui::Slider::new(&mut prof.num_batch, 64..=1024)
                            .step_by(64.0)
                            .text("Batch Size"),
                    );
                    ui.add(
                        egui::Slider::new(&mut prof.num_thread, 1..=cpu_max).text("CPU Threads"),
                    );
                    ui.add(egui::Slider::new(&mut prof.temperature, 0.0..=2.0).text("Temp"));
                    ui.add(egui::Slider::new(&mut prof.top_p, 0.0..=1.0).text("Top P"));
                    ui.add(
                        egui::Slider::new(&mut prof.repeat_penalty, 1.0..=2.0).text("Repeat Pen"),
                    );
                    ui.add(
                        egui::Slider::new(&mut prof.presence_penalty, 0.0..=2.0)
                            .text("Presence Pen"),
                    );
                    ui.add(
                        egui::Slider::new(&mut prof.num_predict, -1..=4096).text("Max Tokens"),
                    );

                    ui.horizontal(|ui| {
                        ui.label("Think:");
                        ui.selectable_value(&mut prof.think_mode, ThinkMode::Default, "Auto");
                        ui.selectable_value(&mut prof.think_mode, ThinkMode::Off, "Off");
                        ui.selectable_value(&mut prof.think_mode, ThinkMode::On, "On");
                    });
                    ui.checkbox(
                        &mut prof.keep_thinking_in_tool_loop,
                        "Keep thinking in tool loop",
                    )
                    .on_hover_text("Off for gemma4 (recommended by model card), On for qwen3.5");

                    if let Some(preset_txt) =
                        PROMPT_PRESETS.get(active_preset_idx).and_then(|p| p.prompt)
                    {
                        ui.label("Active Preset Prompt (override):");
                        let mut preview = preset_txt.to_string();
                        ui.add_enabled(
                            false,
                            egui::TextEdit::multiline(&mut preview).desired_rows(2),
                        );
                        if ui.small_button("Apply Preset to Profile").clicked() {
                            prof.system_prompt = preset_txt.to_string();
                            apply_preset_to_profile = true;
                        }
                    } else {
                        ui.label("System Prompt:");
                        ui.add(egui::TextEdit::multiline(&mut prof.system_prompt).desired_rows(2));
                    }

                    ui.horizontal(|ui| {
                        if ui.button("Save Profile").clicked() {
                            do_save = true;
                        }
                        if ui.button("Reset").clicked() {
                            *prof = ModelProfile::default_for(&active_label);
                            do_reset = true;
                        }
                    });
                }

                if apply_preset_to_profile {
                    storage::save_config(&self.config);
                    self.active_preset_idx = 0;
                    self.status_note = format!("Applied preset to {} profile", active_label);
                } else if do_save {
                    storage::save_config(&self.config);
                    self.status_note = format!("Saved profile for {}", active_label);
                } else if do_reset {
                    storage::save_config(&self.config);
                    self.status_note = format!("Reset profile for {}", active_label);
                }

                ui.separator();
                ui.strong("Agent & Pi Harness");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.agent_enabled, "Agent Tools");
                    if ui
                        .small_button("⚡ Pi Minimal")
                        .on_hover_text("Enable minimal 4-tool Pi harness")
                        .clicked()
                    {
                        self.agent_enabled = true;
                        self.tool_loadout = ToolLoadout::PiMinimal;
                    }
                    if ui
                        .small_button("🖥 Pi CLI")
                        .on_hover_text("Open direct Pi Harness in terminal (external `pi` or built-in `--pi`)")
                        .clicked()
                    {
                        match pi_cli::launch_pi_terminal(
                            &self.workspace_root,
                            &self.selected_model,
                            &ollama::api_base(),
                        ) {
                            Ok(msg) => self.status_note = msg,
                            Err(e) => self.status_note = e,
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Loadout:");
                    egui::ComboBox::from_id_salt("tool_loadout_combo")
                        .selected_text(self.tool_loadout.label())
                        .show_ui(ui, |ui| {
                            for &lo in ToolLoadout::ALL {
                                ui.selectable_value(&mut self.tool_loadout, lo, lo.label());
                            }
                        });
                });
                ui.checkbox(&mut self.allow_web_tools, "Allow Web Tools (Online)");
                if self.allow_web_tools {
                    ui.horizontal(|ui| {
                        ui.label("Key:");
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.config.ollama_api_key)
                                .password(true)
                                .hint_text("Optional OLLAMA_API_KEY (blank = free arXiv/Crossref/Wiki)")
                                .desired_width(175.0),
                        );
                        if resp.lost_focus() {
                            storage::save_config(&self.config);
                        }
                    });
                }
                ui.horizontal(|ui| {
                    ui.label("Root:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.workspace_root)
                            .desired_width(160.0),
                    );
                    if ui.small_button("CWD").clicked() {
                        self.workspace_root = std::env::current_dir()
                            .unwrap_or_else(|_| PathBuf::from("."))
                            .to_string_lossy()
                            .to_string();
                    }
                });
                let has_agents_md = Path::new(&self.workspace_root).join("AGENTS.md").exists();
                if has_agents_md {
                    ui.colored_label(
                        egui::Color32::from_rgb(74, 222, 128),
                        "● AGENTS.md detected",
                    );
                } else {
                    ui.small("No AGENTS.md in root (optional)");
                }
                ui.add(egui::Slider::new(&mut self.max_tool_steps, 1..=16).text("Max Steps"));
                let ledger = agent::ledger_path(&self.focused_chat_id);
                if ledger.exists() && ui.small_button("Open Run Ledger (.jsonl)").clicked() {
                    open_path_in_os(&ledger);
                }

                ui.separator();
                ui.strong("Live Usage (Zero-Lag)");
                ui.label(format!(
                    "RAM: {:.2} / {:.2} GB",
                    stats_snap.ram_used_gb, stats_snap.ram_total_gb
                ));
                ui.label(&stats_snap.gpu_info);
                if stats_snap.loaded_models.is_empty() {
                    ui.small("Loaded: None");
                } else {
                    for lm in &stats_snap.loaded_models {
                        ui.small(format!("Loaded: {}", lm));
                    }
                    if ui.small_button("Unload All Models").clicked() {
                        ollama::unload_all_async(self.tx.clone(), ui.ctx().clone());
                    }
                }

                if !self.status_note.is_empty() {
                    ui.separator();
                    ui.small(&self.status_note);
                }

                ui.separator();
                if ui.button("Open LaTeX View (WebView2)").clicked() {
                    let target = self.focused_chat_id.clone();
                    self.open_latex_window_for(&target);
                }
            });
        });
    }

    fn render_history_drawer(&mut self, ui: &mut egui::Ui) {
        if !self.show_history {
            return;
        }
        egui::Panel::left("history_drawer").min_size(250.0).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.strong("Chat History & Export");
                if ui.button("+ New").clicked() {
                    let id = self.create_new_chat();
                    self.left_chat_id = id;
                    self.active_tab = AppTab::Chat;
                }
            });

            let export_target_id = if self.chat_by_id(&self.focused_chat_id).is_some() {
                self.focused_chat_id.clone()
            } else {
                self.left_chat_id.clone()
            };
            if let Some(chat) = self.chat_by_id(&export_target_id).cloned() {
                ui.horizontal(|ui| {
                    if ui.small_button("Export .md").clicked() && !chat.messages.is_empty() {
                        let md = storage::export_markdown(&chat.title, &chat.messages);
                        match storage::write_export_file(&chat.title, "md", &md) {
                            Ok(p) => {
                                ui.ctx().copy_text(md);
                                self.status_note =
                                    format!("Exported Markdown (and copied): {}", p.display());
                            }
                            Err(e) => self.status_note = e,
                        }
                    }
                    if ui.small_button("Export .tex").clicked() && !chat.messages.is_empty() {
                        let tex = storage::export_latex(&chat.title, &chat.messages);
                        match storage::write_export_file(&chat.title, "tex", &tex) {
                            Ok(p) => {
                                ui.ctx().copy_text(tex);
                                self.status_note =
                                    format!("Exported LaTeX (and copied): {}", p.display());
                            }
                            Err(e) => self.status_note = e,
                        }
                    }
                    if ui
                        .small_button("Folder")
                        .on_hover_text("Open exports folder")
                        .clicked()
                    {
                        let dir = storage::exports_dir();
                        let _ = std::fs::create_dir_all(&dir);
                        open_path_in_os(&dir);
                    }
                });
            }

            ui.add(
                egui::TextEdit::singleline(&mut self.history_search)
                    .hint_text("Search history...")
                    .desired_width(f32::INFINITY),
            );
            ui.separator();

            let q = self.history_search.trim().to_lowercase();
            let sessions = self.chats.clone();
            let mut load_left: Option<String> = None;
            let mut load_right: Option<String> = None;
            let mut delete_target: Option<String> = None;

            egui::ScrollArea::vertical()
                .id_salt("history_drawer_scroll")
                .show(ui, |ui| {
                    for sess in sessions {
                        if !q.is_empty() {
                            let title_match = sess.title.to_lowercase().contains(&q);
                            let msg_match = sess
                                .messages
                                .iter()
                                .any(|m| m.content.to_lowercase().contains(&q));
                            if !title_match && !msg_match {
                                continue;
                            }
                        }
                        let is_left = sess.id == self.left_chat_id;
                        let is_right = self.right_chat_id.as_deref() == Some(sess.id.as_str());
                        ui.horizontal(|ui| {
                            let prefix = if sess.parent_id.is_some() { "↳ " } else { "" };
                            let label = format!("{}{} ({})", prefix, sess.title, sess.messages.len());
                            if ui.selectable_label(is_left, label).clicked() {
                                load_left = Some(sess.id.clone());
                            }
                            if ui
                                .selectable_label(is_right, "◫")
                                .on_hover_text("Pin to right split pane")
                                .clicked()
                            {
                                load_right = Some(sess.id.clone());
                            }
                            if self.chats.len() > 1
                                && ui.small_button("×").on_hover_text("Delete chat").clicked()
                            {
                                delete_target = Some(sess.id.clone());
                            }
                        });
                        ui.small(storage::format_unix_utc(sess.updated_unix));
                        ui.separator();
                    }
                });

            if let Some(id) = load_left {
                self.left_chat_id = id.clone();
                self.focused_chat_id = id;
                self.active_tab = AppTab::Chat;
            }
            if let Some(id) = load_right {
                self.right_chat_id = Some(id.clone());
                self.focused_chat_id = id;
                self.active_tab = AppTab::Chat;
            }
            if let Some(id) = delete_target {
                self.delete_chat(&id);
            }
        });
    }

    fn render_chat_tab(&mut self, ui: &mut egui::Ui) {
        let busy = !matches!(self.load_phase, LoadPhase::Idle);

        // Hover drop-zone banner
        let is_hovering = ui.ctx().input(|i| !i.raw.hovered_files.is_empty());
        if is_hovering {
            egui::Frame::group(ui.style())
                .fill(egui::Color32::from_rgba_unmultiplied(206, 66, 43, 42))
                .show(ui, |ui| {
                    ui.strong(
                        "Drop images (.png/.jpg/.webp) or code/text files (.py/.rs/.tex/.csv/.md) to attach",
                    );
                });
        }

        let mut pending_action = PaneAction::None;
        let default_model = self.selected_model.clone();
        let default_ctx_limit = self
            .config
            .profiles
            .get(&default_model)
            .map(|p| p.num_ctx)
            .unwrap_or(2048);
        let sys_prompt_tokens = self
            .config
            .profiles
            .get(&default_model)
            .map(|p| attachments::estimate_tokens(&self.effective_system_prompt(p)))
            .unwrap_or(0);
        let models = self.models.clone();
        let active_target = self.active_target_chat.clone();

        if let Some(right_id) = self.right_chat_id.clone() {
            let left_id = self.left_chat_id.clone();
            ui.columns(2, |cols| {
                if let Some(chat) = self.chats.iter_mut().find(|c| c.id == left_id) {
                    let streaming_here =
                        busy && active_target.as_deref() == Some(chat.id.as_str());
                    let a = render_chat_pane(
                        &mut cols[0],
                        chat,
                        busy,
                        streaming_here,
                        false,
                        &default_model,
                        default_ctx_limit,
                        sys_prompt_tokens,
                        &models,
                        &self.config,
                        &mut self.thumb_textures,
                        &self.load_phase,
                        &self.cancel_flag,
                    );
                    if !matches!(a, PaneAction::None) {
                        pending_action = a;
                    }
                }

                if right_id == left_id {
                    cols[1].centered_and_justified(|ui| {
                        ui.vertical_centered(|ui| {
                            ui.label("Same chat is open in the left pane.");
                            ui.small("Click ⑂ Split here on any message or ◫ in the sidebar to compare a branch.");
                            if ui.button("✕ Close Split").clicked() {
                                pending_action = PaneAction::CloseRightPane;
                            }
                        });
                    });
                } else if let Some(chat) = self.chats.iter_mut().find(|c| c.id == right_id) {
                    let streaming_here =
                        busy && active_target.as_deref() == Some(chat.id.as_str());
                    let a = render_chat_pane(
                        &mut cols[1],
                        chat,
                        busy,
                        streaming_here,
                        true,
                        &default_model,
                        default_ctx_limit,
                        sys_prompt_tokens,
                        &models,
                        &self.config,
                        &mut self.thumb_textures,
                        &self.load_phase,
                        &self.cancel_flag,
                    );
                    if !matches!(a, PaneAction::None) {
                        pending_action = a;
                    }
                }
            });
        } else {
            let left_id = self.left_chat_id.clone();
            if let Some(chat) = self.chats.iter_mut().find(|c| c.id == left_id) {
                let streaming_here = busy && active_target.as_deref() == Some(chat.id.as_str());
                pending_action = render_chat_pane(
                    ui,
                    chat,
                    busy,
                    streaming_here,
                    false,
                    &default_model,
                    default_ctx_limit,
                    sys_prompt_tokens,
                    &models,
                    &self.config,
                    &mut self.thumb_textures,
                    &self.load_phase,
                    &self.cancel_flag,
                );
            }
        }

        match pending_action {
            PaneAction::Send { chat_id } => {
                self.focused_chat_id = chat_id.clone();
                let ctx = ui.ctx().clone();
                self.send_prompt_for_chat(&chat_id, &ctx);
            }
            PaneAction::SplitAt { chat_id, msg_idx } => {
                self.split_chat_at(&chat_id, msg_idx);
            }
            PaneAction::CloseRightPane => {
                self.right_chat_id = None;
                self.focused_chat_id = self.left_chat_id.clone();
            }
            PaneAction::Regenerate { chat_id, msg_idx } => {
                self.focused_chat_id = chat_id.clone();
                let ctx = ui.ctx().clone();
                self.regenerate_at(&chat_id, msg_idx, &ctx);
            }
            PaneAction::SaveEdit {
                chat_id,
                msg_idx,
                new_text,
            } => {
                self.focused_chat_id = chat_id.clone();
                let ctx = ui.ctx().clone();
                self.rerun_edited_user(&chat_id, msg_idx, new_text, &ctx);
            }
            PaneAction::OpenLatex { chat_id } => {
                self.open_latex_window_for(&chat_id);
            }
            PaneAction::PasteClipboard { chat_id } => {
                self.focused_chat_id = chat_id.clone();
                self.attach_clipboard_to(&chat_id);
            }
            PaneAction::SpawnBuddy { chat_id } => {
                self.focused_chat_id = chat_id.clone();
                self.spawn_buddy_in_chat(&chat_id, "");
            }
            PaneAction::PersistChat { chat_id } => {
                self.persist_chat(&chat_id);
            }
            PaneAction::Focused(chat_id) => {
                self.focused_chat_id = chat_id;
            }
            PaneAction::SetStatus(msg) => {
                self.status_note = msg;
            }
            PaneAction::None => {}
        }
    }

    fn render_arena_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Sequential Side-by-Side Arena (RAM-Safe)");
        ui.small("Runs Model A, auto-unloads it (keep_alive: 0), then runs Model B.");
        ui.separator();

        ui.horizontal_wrapped(|ui| {
            ui.label("Model A:");
            egui::ComboBox::from_id_salt("arena_model_a")
                .selected_text(&self.arena.model_a)
                .show_ui(ui, |ui| {
                    for m in &self.models {
                        ui.selectable_value(&mut self.arena.model_a, m.clone(), m);
                    }
                });

            ui.label("Model B:");
            egui::ComboBox::from_id_salt("arena_model_b")
                .selected_text(&self.arena.model_b)
                .show_ui(ui, |ui| {
                    for m in &self.models {
                        ui.selectable_value(&mut self.arena.model_b, m.clone(), m);
                    }
                });

            ui.checkbox(&mut self.arena.use_seed, "Fixed Seed");
            if self.arena.use_seed {
                ui.add(egui::DragValue::new(&mut self.arena.seed));
            }
        });

        ui.horizontal(|ui| {
            let _resp = ui.add_sized(
                [ui.available_width() - 140.0, 52.0],
                egui::TextEdit::multiline(&mut self.arena.prompt)
                    .hint_text("Enter prompt to compare Model A vs Model B..."),
            );
            if self.arena.running {
                if ui.button("Stop Arena").clicked() {
                    self.arena_cancel.store(true, Ordering::Relaxed);
                }
            } else if ui.button("Run Comparison").clicked()
                && !self.arena.prompt.trim().is_empty()
                && !self.arena.model_a.is_empty()
                && !self.arena.model_b.is_empty()
            {
                let model_a = self.arena.model_a.clone();
                let model_b = self.arena.model_b.clone();
                let prof_a = self.profile_for(&model_a);
                let prof_b = self.profile_for(&model_b);
                let seed = if self.arena.use_seed {
                    Some(self.arena.seed)
                } else {
                    None
                };
                self.arena.running = true;
                self.arena.slot_a = ArenaSlot {
                    model: model_a.clone(),
                    phase: "Queued…".into(),
                    ..Default::default()
                };
                self.arena.slot_b = ArenaSlot {
                    model: model_b.clone(),
                    phase: "Waiting for Model A…".into(),
                    ..Default::default()
                };
                self.arena_cancel.store(false, Ordering::Relaxed);

                let images: Vec<String> = self
                    .chat_by_id(&self.left_chat_id)
                    .map(|c| {
                        c.pending_attachments
                            .iter()
                            .filter_map(|a| match a {
                                PendingAttachment::Image { base64, .. } => Some(base64.clone()),
                                _ => None,
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                ollama::run_arena_comparison_async(
                    model_a,
                    prof_a,
                    model_b,
                    prof_b,
                    self.arena.prompt.trim().to_string(),
                    images,
                    seed,
                    self.last_model.clone(),
                    self.tx.clone(),
                    Arc::clone(&self.arena_cancel),
                    ui.ctx().clone(),
                );
            }
        });

        ui.separator();

        let slot_a = self.arena.slot_a.clone();
        let slot_b = self.arena.slot_b.clone();

        ui.columns(2, |cols| {
            for (col_idx, (label, slot)) in
                [("Model A", &slot_a), ("Model B", &slot_b)].into_iter().enumerate()
            {
                let ui = &mut cols[col_idx];
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong(format!("{}: {}", label, slot.model));
                        if !slot.phase.is_empty() {
                            ui.small(format!("({})", slot.phase));
                        }
                    });
                    ui.separator();

                    egui::ScrollArea::vertical()
                        .id_salt(("arena_scroll", col_idx))
                        .max_height(ui.available_height() - 48.0)
                        .show(ui, |ui| {
                            if !slot.thinking.is_empty() {
                                egui::CollapsingHeader::new("Thinking Process")
                                    .id_salt(("arena_think", col_idx))
                                    .default_open(false)
                                    .show(ui, |ui| {
                                        ui.colored_label(egui::Color32::GRAY, &slot.thinking);
                                    });
                            }
                            if let Some(err) = &slot.error {
                                ui.colored_label(
                                    egui::Color32::from_rgb(248, 113, 113),
                                    format!("[Error: {}]", err),
                                );
                            } else {
                                ui.label(&slot.content);
                            }
                        });

                    if !slot.meta.is_empty() {
                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.small(&slot.meta);
                            if ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(slot.content.clone());
                            }
                        });
                    }
                });
            }
        });
    }

    fn render_models_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Model Manager (/api/pull · /api/show · /api/delete)");
        ui.separator();

        ui.horizontal(|ui| {
            ui.label("Pull Model:");
            ui.add(
                egui::TextEdit::singleline(&mut self.pull_state.model_input)
                    .hint_text("e.g. qwen3.5:4b or gemma4:e2b")
                    .desired_width(260.0),
            );
            if !self.pull_state.active {
                if ui.button("Download / Pull").clicked()
                    && !self.pull_state.model_input.trim().is_empty()
                {
                    let name = self.pull_state.model_input.trim().to_string();
                    self.pull_state.active = true;
                    self.pull_state.status = format!("Starting pull for {}…", name);
                    self.pull_state.completed = 0;
                    self.pull_state.total = 0;
                    ollama::pull_model_async(name, self.tx.clone(), ui.ctx().clone());
                }
            } else {
                ui.spinner();
            }
            if ui.button("Refresh List").clicked() {
                ollama::refresh_models_async(self.tx.clone());
            }
        });

        if self.pull_state.active || !self.pull_state.status.is_empty() {
            let pct = if self.pull_state.total > 0 {
                (self.pull_state.completed as f32 / self.pull_state.total as f32).clamp(0.0, 1.0)
            } else if self.pull_state.active {
                0.1
            } else {
                1.0
            };
            let size_txt = if self.pull_state.total > 0 {
                format!(
                    "{} ({:.1} / {:.1} MB · {:.0}%)",
                    self.pull_state.status,
                    self.pull_state.completed as f64 / 1_048_576.0,
                    self.pull_state.total as f64 / 1_048_576.0,
                    pct * 100.0
                )
            } else {
                self.pull_state.status.clone()
            };
            ui.add(
                egui::ProgressBar::new(pct)
                    .text(size_txt)
                    .animate(self.pull_state.active),
            );
        }

        ui.separator();

        let models_snap = self.models.clone();
        let sizes_snap = self.model_sizes.clone();
        let mut inspect_req: Option<String> = None;
        let mut delete_req: Option<String> = None;

        ui.columns(2, |cols| {
            let left = &mut cols[0];
            left.strong(format!("Installed Models ({})", models_snap.len()));
            left.separator();
            egui::ScrollArea::vertical()
                .id_salt("models_list_scroll")
                .show(left, |ui| {
                    for m in &models_snap {
                        let gb = sizes_snap.get(m).copied().unwrap_or(0) as f64 / 1_073_741_824.0;
                        ui.horizontal(|ui| {
                            ui.strong(m);
                            ui.small(format!("{:.2} GB", gb));
                            if ui.small_button("Inspect").clicked() {
                                inspect_req = Some(m.clone());
                            }
                            if self.confirm_delete_model.as_deref() == Some(m.as_str()) {
                                if ui
                                    .small_button("Confirm Delete")
                                    .on_hover_text("Permanently remove model from Ollama")
                                    .clicked()
                                {
                                    delete_req = Some(m.clone());
                                }
                                if ui.small_button("Cancel").clicked() {
                                    self.confirm_delete_model = None;
                                }
                            } else if ui.small_button("Delete").clicked() {
                                self.confirm_delete_model = Some(m.clone());
                            }
                        });
                        ui.separator();
                    }
                });

            let right = &mut cols[1];
            right.strong("Model Inspector (/api/show)");
            right.separator();
            if let Some(err) = &self.inspect_error {
                right.colored_label(egui::Color32::from_rgb(248, 113, 113), err);
            } else if let Some(d) = &self.inspected_model {
                egui::ScrollArea::vertical()
                    .id_salt("model_inspect_scroll")
                    .show(right, |ui| {
                        ui.heading(&d.name);
                        ui.label(format!("Family: {}", d.family));
                        ui.label(format!("Parameters: {}", d.parameter_size));
                        ui.label(format!("Quantization: {}", d.quantization_level));
                        ui.label(format!("Format: {}", d.format));
                        if let Some(ctx_len) = d.context_length {
                            ui.label(format!("Max Context Length: {}", fmt_commas(ctx_len)));
                        }
                        if !d.capabilities.is_empty() {
                            ui.label(format!("Capabilities: {}", d.capabilities.join(", ")));
                        }
                        if !d.parameters.is_empty() {
                            egui::CollapsingHeader::new("Modelfile Parameters")
                                .default_open(true)
                                .show(ui, |ui| {
                                    ui.monospace(&d.parameters);
                                });
                        }
                        if !d.template.is_empty() {
                            egui::CollapsingHeader::new("Chat Template")
                                .default_open(false)
                                .show(ui, |ui| {
                                    ui.monospace(&d.template);
                                });
                        }
                        if !d.license.is_empty() {
                            egui::CollapsingHeader::new("License")
                                .default_open(false)
                                .show(ui, |ui| {
                                    ui.small(&d.license);
                                });
                        }
                    });
            } else {
                right.small("Click Inspect on any model to view parameters, quantization, and context limit.");
            }
        });

        if let Some(m) = inspect_req {
            ollama::show_model_async(m, self.tx.clone(), ui.ctx().clone());
        }
        if let Some(m) = delete_req {
            ollama::delete_model_async(m, self.tx.clone(), ui.ctx().clone());
        }
    }

    fn render_benchmarks_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading("Evaluation & Benchmark Harness (eval_suite.json)");
        ui.small("Runs sequentially per model (RAM-safe), logs prefill/decode tok/s, KV cache hit %, load time, and format/check pass rate.");
        ui.separator();

        ui.horizontal_wrapped(|ui| {
            ui.label("Model A:");
            egui::ComboBox::from_id_salt("bench_model_a")
                .selected_text(&self.benchmark.model_a)
                .show_ui(ui, |ui| {
                    for m in &self.models {
                        ui.selectable_value(&mut self.benchmark.model_a, m.clone(), m);
                    }
                });

            ui.checkbox(&mut self.benchmark.compare_two, "Compare Model B");
            if self.benchmark.compare_two {
                egui::ComboBox::from_id_salt("bench_model_b")
                    .selected_text(&self.benchmark.model_b)
                    .show_ui(ui, |ui| {
                        for m in &self.models {
                            ui.selectable_value(&mut self.benchmark.model_b, m.clone(), m);
                        }
                    });
            }

            ui.checkbox(&mut self.benchmark.use_seed, "Seed");
            if self.benchmark.use_seed {
                ui.add(egui::DragValue::new(&mut self.benchmark.seed));
            }
            ui.checkbox(&mut self.benchmark.warmup, "Warm-up");
            ui.label("Reps:");
            ui.add(egui::DragValue::new(&mut self.benchmark.repetitions).range(1..=10));

            if self.benchmark.running {
                if ui.button("Stop Benchmark").clicked() {
                    self.bench_cancel.store(true, Ordering::Relaxed);
                }
            } else if ui.button("Run Suite").clicked()
                && !self.benchmark.suite.is_empty()
                && !self.benchmark.model_a.is_empty()
            {
                let mut pairs = Vec::new();
                let ma = self.benchmark.model_a.clone();
                let pa = self.profile_for(&ma);
                pairs.push((ma, pa));
                if self.benchmark.compare_two && !self.benchmark.model_b.is_empty() {
                    let mb = self.benchmark.model_b.clone();
                    let pb = self.profile_for(&mb);
                    pairs.push((mb, pb));
                }
                self.benchmark.results.clear();
                self.benchmark.running = true;
                self.benchmark.status = "Starting benchmark suite…".into();
                self.bench_cancel.store(false, Ordering::Relaxed);

                benchmark::run_benchmark_suite_async(
                    self.benchmark.suite.clone(),
                    pairs,
                    if self.benchmark.use_seed {
                        Some(self.benchmark.seed)
                    } else {
                        None
                    },
                    self.benchmark.warmup,
                    self.benchmark.repetitions,
                    self.last_model.clone(),
                    PathBuf::from(&self.workspace_root),
                    self.tx.clone(),
                    Arc::clone(&self.bench_cancel),
                    ui.ctx().clone(),
                );
            }

            if !self.benchmark.results.is_empty() {
                if ui.button("Export CSV").clicked() {
                    let csv = benchmark::export_results_csv(&self.benchmark.results);
                    match storage::write_export_file("benchmark_results", "csv", &csv) {
                        Ok(p) => {
                            ui.ctx().copy_text(csv);
                            self.status_note = format!("Exported CSV (and copied): {}", p.display());
                        }
                        Err(e) => self.status_note = e,
                    }
                }
                if ui.button("Export JSON").clicked() {
                    if let Ok(json) = serde_json::to_string_pretty(&self.benchmark.results) {
                        match storage::write_export_file("benchmark_results", "json", &json) {
                            Ok(p) => {
                                ui.ctx().copy_text(json);
                                self.status_note =
                                    format!("Exported JSON (and copied): {}", p.display());
                            }
                            Err(e) => self.status_note = e,
                        }
                    }
                }
            }
        });

        if self.benchmark.running || !self.benchmark.status.is_empty() {
            ui.horizontal(|ui| {
                if self.benchmark.running {
                    ui.spinner();
                }
                ui.label(&self.benchmark.status);
            });
        }

        egui::CollapsingHeader::new(format!(
            "Eval Suite ({} cases · {})",
            self.benchmark.suite.len(),
            benchmark::eval_suite_path().display()
        ))
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.small_button("Reload from disk").clicked() {
                    self.benchmark.suite = benchmark::load_or_init_eval_suite();
                }
                if ui.small_button("Reset Defaults").clicked() {
                    self.benchmark.suite = benchmark::default_eval_suite();
                    let _ = benchmark::save_eval_suite(&self.benchmark.suite);
                }
            });
            let mut del_idx = None;
            for (i, c) in self.benchmark.suite.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.strong(&c.id);
                    if c.json_schema.is_some() {
                        ui.small("[JSON Schema]");
                    }
                    ui.label(agent::truncate_chars(&c.prompt, 70));
                    if ui.small_button("×").clicked() {
                        del_idx = Some(i);
                    }
                });
            }
            if let Some(i) = del_idx {
                self.benchmark.suite.remove(i);
                let _ = benchmark::save_eval_suite(&self.benchmark.suite);
            }
            ui.separator();
            ui.strong("Add Case");
            ui.horizontal(|ui| {
                ui.label("ID:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.benchmark.new_case_id)
                        .hint_text("case_id")
                        .desired_width(120.0),
                );
                ui.label("Must contain (comma-sep):");
                ui.add(
                    egui::TextEdit::singleline(&mut self.benchmark.new_case_must_contain)
                        .hint_text("e.g. 1/3,borrow")
                        .desired_width(180.0),
                );
            });
            ui.add(
                egui::TextEdit::multiline(&mut self.benchmark.new_case_prompt)
                    .hint_text("Prompt...")
                    .desired_width(f32::INFINITY)
                    .desired_rows(2),
            );
            ui.add(
                egui::TextEdit::multiline(&mut self.benchmark.new_case_schema)
                    .hint_text("Optional JSON Schema (leave blank for plain text)")
                    .desired_width(f32::INFINITY)
                    .desired_rows(2),
            );
            if ui.button("Add Case to Suite").clicked()
                && !self.benchmark.new_case_id.trim().is_empty()
                && !self.benchmark.new_case_prompt.trim().is_empty()
            {
                let schema = if self.benchmark.new_case_schema.trim().is_empty() {
                    None
                } else {
                    serde_json::from_str(&self.benchmark.new_case_schema).ok()
                };
                let must: Vec<String> = self
                    .benchmark
                    .new_case_must_contain
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                let has_schema = schema.is_some();
                self.benchmark.suite.push(EvalCase {
                    id: self.benchmark.new_case_id.trim().to_string(),
                    prompt: self.benchmark.new_case_prompt.trim().to_string(),
                    json_schema: schema,
                    must_contain: must,
                    regex_match: None,
                    json_parse: has_schema,
                    verify_cmd: None,
                });
                let _ = benchmark::save_eval_suite(&self.benchmark.suite);
                self.benchmark.new_case_id.clear();
                self.benchmark.new_case_prompt.clear();
                self.benchmark.new_case_must_contain.clear();
                self.benchmark.new_case_schema.clear();
            }
        });

        ui.separator();

        egui::ScrollArea::both().show(ui, |ui| {
            egui::Grid::new("bench_results_grid")
                .striped(true)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    for h in [
                        "Case",
                        "Model",
                        "Rep",
                        "Status",
                        "Load (s)",
                        "Prefill tok/s",
                        "Decode tok/s",
                        "KV Hit",
                        "Tokens",
                        "Done",
                        "Detail / Preview",
                    ] {
                        ui.strong(h);
                    }
                    ui.end_row();

                    for r in &self.benchmark.results {
                        ui.label(&r.case_id);
                        ui.label(&r.model);
                        ui.label(format!("{}", r.repetition));
                        if r.passed {
                            ui.colored_label(egui::Color32::from_rgb(74, 222, 128), "PASS");
                        } else {
                            ui.colored_label(egui::Color32::from_rgb(248, 113, 113), "FAIL");
                        }
                        ui.label(format!("{:.2}", r.load_secs));
                        ui.label(format!("{:.1}", r.prompt_tok_s));
                        ui.label(format!("{:.1}", r.eval_tok_s));
                        ui.label(format!("{:.0}%", r.cache_hit_pct));
                        ui.label(format!("{} / {}", r.prompt_eval_count, r.eval_count));
                        ui.label(&r.done_reason);
                        ui.small(if r.passed {
                            &r.response_preview
                        } else {
                            &r.check_detail
                        });
                        ui.end_row();
                    }
                });
        });
    }
}

fn render_context_bar_for(ui: &mut egui::Ui, chat: &ChatSession) {
    if chat.last_ctx_limit == 0 {
        return;
    }
    let limit = chat.last_ctx_limit.max(1) as u64;
    let pct = (chat.last_ctx_used as f32 / limit as f32).clamp(0.0, 1.0);
    let pct_int = ((chat.last_ctx_used as f64 / limit as f64) * 100.0).round() as u64;

    let kv_str = chat
        .last_kv_hit_pct
        .map(|k| format!(" · {:.0}% KV cache hit", k))
        .unwrap_or_default();

    let text = format!(
        "{} / {} ctx ({}%){}",
        fmt_commas(chat.last_ctx_used),
        fmt_commas(limit),
        pct_int,
        kv_str
    );

    let fill = if pct >= 0.90 {
        egui::Color32::from_rgb(220, 68, 68)
    } else if pct >= 0.72 {
        egui::Color32::from_rgb(230, 168, 64)
    } else {
        egui::Color32::from_rgb(206, 66, 43)
    };

    ui.add(egui::ProgressBar::new(pct).fill(fill).text(text));
}

fn estimate_pane_prompt_tokens(chat: &ChatSession, sys_prompt_tokens: usize) -> usize {
    let mut total = sys_prompt_tokens;
    for m in &chat.messages {
        total += attachments::estimate_tokens(&m.content) + 8;
        total += m.images.len() * 256;
    }
    total += attachments::estimate_tokens(&chat.draft_input);
    for att in &chat.pending_attachments {
        match att {
            PendingAttachment::Image { .. } => total += 256,
            PendingAttachment::TextFile { est_tokens, .. } => total += *est_tokens + 12,
        }
    }
    total
}

#[allow(clippy::too_many_arguments)]
fn render_chat_pane(
    ui: &mut egui::Ui,
    chat: &mut ChatSession,
    busy: bool,
    streaming_here: bool,
    is_right_pane: bool,
    default_model: &str,
    default_ctx_limit: u32,
    sys_prompt_tokens: usize,
    models: &[String],
    config: &SavedConfig,
    thumb_textures: &mut HashMap<String, egui::TextureHandle>,
    load_phase: &LoadPhase,
    cancel_flag: &Arc<AtomicBool>,
) -> PaneAction {
    let mut action = PaneAction::None;
    let chat_id = chat.id.clone();

    // Pane Header
    ui.horizontal_wrapped(|ui| {
        ui.strong(&chat.title);
        if chat.parent_id.is_some() {
            ui.small("↳ branch");
        }
        let prev_override = chat.model_override.clone();
        let selected_label = chat
            .model_override
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("Global Model");
        egui::ComboBox::from_id_salt(("pane_model", &chat.id, is_right_pane))
            .selected_text(selected_label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut chat.model_override, None, "Global Model");
                for m in models {
                    ui.selectable_value(&mut chat.model_override, Some(m.clone()), m);
                }
            });
        if chat.model_override != prev_override {
            action = PaneAction::PersistChat {
                chat_id: chat_id.clone(),
            };
        }

        if ui.small_button("LaTeX").clicked() {
            action = PaneAction::OpenLatex {
                chat_id: chat_id.clone(),
            };
        }
        if is_right_pane && ui.small_button("✕ Close Split").clicked() {
            action = PaneAction::CloseRightPane;
        }
    });

    render_context_bar_for(ui, chat);
    ui.separator();

    // Compute dynamic composer height
    let has_attachments = !chat.pending_attachments.is_empty();
    let bottom_reserve = if streaming_here { 76.0 } else { 46.0 }
        + if has_attachments { 54.0 } else { 0.0 };
    let scroll_h = (ui.available_height() - bottom_reserve).max(120.0);

    // Scrollable message list
    egui::ScrollArea::vertical()
        .id_salt(("chat_scroll", &chat.id, is_right_pane))
        .max_height(scroll_h)
        .stick_to_bottom(true)
        .show(ui, |ui| {
            let msg_count = chat.messages.len();
            for idx in 0..msg_count {
                let role = chat.messages[idx].role.clone();
                let attachments_list = chat.messages[idx].attachments.clone();
                let thinking = chat.messages[idx].thinking.clone();
                let content = chat.messages[idx].content.clone();
                let meta = chat.messages[idx].meta.clone();

                ui.horizontal(|ui| {
                    ui.strong(if role == "user" { "You" } else { "AI" });
                    if ui
                        .small_button("⑂ Split here")
                        .on_hover_text("Fork a new chat from this message into the right split pane")
                        .clicked()
                    {
                        action = PaneAction::SplitAt {
                            chat_id: chat_id.clone(),
                            msg_idx: idx,
                        };
                    }
                });

                if !attachments_list.is_empty() {
                    ui.small(format!("📎 {}", attachments_list.join(" · ")));
                }
                if !thinking.is_empty() {
                    egui::CollapsingHeader::new("Thinking Process")
                        .id_salt(("think", &chat.id, is_right_pane, idx))
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.colored_label(
                                egui::Color32::from_rgb(176, 160, 148),
                                &thinking,
                            );
                        });
                }

                if chat.editing_msg_idx == Some(idx) {
                    ui.add(
                        egui::TextEdit::multiline(&mut chat.editing_text)
                            .id_salt(("edit_box", &chat.id, is_right_pane, idx))
                            .desired_width(f32::INFINITY)
                            .desired_rows(3),
                    );
                    ui.horizontal(|ui| {
                        if ui.button("Save & Re-run").clicked() && !busy {
                            let new_txt = chat.editing_text.clone();
                            chat.editing_msg_idx = None;
                            chat.editing_text.clear();
                            action = PaneAction::SaveEdit {
                                chat_id: chat_id.clone(),
                                msg_idx: idx,
                                new_text: new_txt,
                            };
                        }
                        if ui.button("Cancel").clicked() {
                            chat.editing_msg_idx = None;
                            chat.editing_text.clear();
                        }
                    });
                } else if meta == "🦀 Ferris Buddy" {
                    ui.monospace(&content);
                } else {
                    ui.label(&content);
                }

                if !meta.is_empty() {
                    ui.small(&meta);
                }

                ui.horizontal(|ui| {
                    if ui.small_button("Copy").clicked() {
                        ui.ctx().copy_text(content.clone());
                        action = PaneAction::SetStatus("Copied message to clipboard".into());
                    }
                    if let Some(code) = extract_fenced_code(&content) {
                        if ui.small_button("Copy Code").clicked() {
                            ui.ctx().copy_text(code);
                            action = PaneAction::SetStatus("Copied code block(s)".into());
                        }
                    }
                    if ollama::contains_latex(&content) && ui.small_button("Copy LaTeX").clicked() {
                        ui.ctx().copy_text(content.clone());
                        action = PaneAction::SetStatus("Copied raw LaTeX/text".into());
                    }
                    if !busy {
                        if role == "user" && chat.editing_msg_idx.is_none() {
                            if ui.small_button("Edit").clicked() {
                                chat.editing_msg_idx = Some(idx);
                                chat.editing_text = content.clone();
                            }
                        }
                        if role == "assistant" && ui.small_button("Regenerate").clicked() {
                            action = PaneAction::Regenerate {
                                chat_id: chat_id.clone(),
                                msg_idx: idx,
                            };
                        }
                    }
                });

                ui.separator();
            }
        });

    // Progress bar for streaming pane
    if streaming_here {
        match load_phase {
            LoadPhase::Unloading { model, started } => {
                let txt = format!(
                    "Unloading {}… ({:.1}s)",
                    model,
                    started.elapsed().as_secs_f32()
                );
                ui.add(egui::ProgressBar::new(0.25).text(txt).animate(true));
            }
            LoadPhase::Loading {
                model,
                started,
                est_secs,
            } => {
                let elapsed = started.elapsed().as_secs_f32();
                let pct = (elapsed / *est_secs).clamp(0.02, 0.96);
                let rem = (*est_secs - elapsed).max(0.0);
                let txt = format!(
                    "Loading {}… {:.1}s / ~{:.0}s (~{:.0}s left)",
                    model, elapsed, est_secs, rem
                );
                ui.add(egui::ProgressBar::new(pct).text(txt).animate(true));
            }
            LoadPhase::Generating { model, started } => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(format!(
                        "Generating with {} ({:.1}s)…",
                        model,
                        started.elapsed().as_secs_f32()
                    ));
                    if ui.button("Stop").clicked() {
                        cancel_flag.store(true, Ordering::Relaxed);
                    }
                });
            }
            LoadPhase::Idle => {}
        }
    }

    // Pending attachments & token estimate
    if has_attachments {
        let mut remove_idx: Option<usize> = None;
        ui.horizontal_wrapped(|ui| {
            for (idx, att) in chat.pending_attachments.iter().enumerate() {
                match att {
                    PendingAttachment::Image {
                        id,
                        name,
                        preview_rgba,
                        bytes_len,
                        ..
                    } => {
                        if let Some((w, h, rgba)) = preview_rgba {
                            let tex = thumb_textures.entry(id.clone()).or_insert_with(|| {
                                let img = egui::ColorImage::from_rgba_unmultiplied([*w, *h], rgba);
                                ui.ctx().load_texture(id, img, egui::TextureOptions::LINEAR)
                            });
                            ui.image((tex.id(), egui::vec2(26.0, 26.0)));
                        }
                        ui.label(format!("🖼 {} ({:.1} KB)", name, *bytes_len as f64 / 1024.0));
                    }
                    PendingAttachment::TextFile {
                        name, est_tokens, ..
                    } => {
                        ui.label(format!("📄 {} (~{} tok)", name, est_tokens));
                    }
                }
                if ui.small_button("×").clicked() {
                    remove_idx = Some(idx);
                }
            }
        });
        if let Some(i) = remove_idx {
            chat.pending_attachments.remove(i);
        }

        let eff_model = chat
            .model_override
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(default_model);
        let ctx_lim = config
            .profiles
            .get(eff_model)
            .map(|p| p.num_ctx)
            .unwrap_or(default_ctx_limit) as usize;
        let est_total = estimate_pane_prompt_tokens(chat, sys_prompt_tokens);
        let color = if est_total > ctx_lim {
            egui::Color32::from_rgb(248, 113, 113)
        } else if est_total * 100 > ctx_lim * 80 {
            egui::Color32::from_rgb(250, 204, 21)
        } else {
            egui::Color32::GRAY
        };
        ui.colored_label(
            color,
            format!(
                "Est. next prompt: ~{} / {} ctx",
                fmt_commas(est_total as u64),
                fmt_commas(ctx_lim as u64)
            ),
        );
    }

    // Independent composer
    ui.horizontal(|ui| {
        if ui
            .button("📋")
            .on_hover_text("Paste image from clipboard (or press Ctrl+V)")
            .clicked()
        {
            action = PaneAction::PasteClipboard {
                chat_id: chat_id.clone(),
            };
        }
        if ui
            .button("🦀")
            .on_hover_text("Summon Ferris the Crab buddy (or type /buddy)")
            .clicked()
        {
            action = PaneAction::SpawnBuddy {
                chat_id: chat_id.clone(),
            };
        }
        let resp = ui.add_sized(
            [ui.available_width() - 68.0, 34.0],
            egui::TextEdit::singleline(&mut chat.draft_input)
                .id_salt(("composer", &chat.id, is_right_pane))
                .hint_text(if chat.parent_id.is_some() {
                    "Continue this branch..."
                } else {
                    "Ask anything... (/buddy for Ferris, Ctrl+V for screenshot, drop files)"
                }),
        );
        if resp.gained_focus() {
            action = PaneAction::Focused(chat_id.clone());
        }
        if !busy
            && ((resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                || ui.button("Send").clicked())
        {
            action = PaneAction::Send { chat_id };
        }
    });

    action
}

impl eframe::App for LlmHubApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.process_worker_events();
        let ctx = ui.ctx().clone();
        self.handle_paste_and_drops(&ctx);

        if !matches!(self.load_phase, LoadPhase::Idle)
            || self.arena.running
            || self.pull_state.active
            || self.benchmark.running
        {
            ui.ctx().request_repaint_after(Duration::from_millis(60));
        } else {
            ui.ctx().request_repaint_after(Duration::from_secs(2));
        }

        self.render_sidebar(ui);
        self.render_history_drawer(ui);

        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.toggle_value(&mut self.show_history, "📚 History");
                ui.separator();
                ui.selectable_value(&mut self.active_tab, AppTab::Chat, "💬 Chat");
                ui.selectable_value(&mut self.active_tab, AppTab::Arena, "⚖ Arena / Compare");
                ui.selectable_value(&mut self.active_tab, AppTab::Models, "📦 Models");
                ui.selectable_value(&mut self.active_tab, AppTab::Benchmarks, "📊 Benchmarks");
                if self.active_tab == AppTab::Chat && self.right_chat_id.is_some() {
                    ui.separator();
                    ui.small("Split View Active");
                    if ui.small_button("✕ Close Split").clicked() {
                        self.right_chat_id = None;
                        self.focused_chat_id = self.left_chat_id.clone();
                    }
                }
            });
            ui.separator();

            if (!self.tool_activity.is_empty() || self.agent_telemetry.is_some())
                && !matches!(self.load_phase, LoadPhase::Idle)
            {
                ui.horizontal(|ui| {
                    ui.spinner();
                    if !self.tool_activity.is_empty() {
                        ui.colored_label(
                            egui::Color32::from_rgb(242, 140, 99),
                            format!("Agent: {}", self.tool_activity),
                        );
                    }
                    if let Some(t) = &self.agent_telemetry {
                        ui.small(format!(
                            "Step {}/{} · ~{} tool tok · {} dup blocked",
                            t.step, t.max_steps, t.tool_tokens, t.dup_blocked
                        ));
                    }
                });
            }

            if !self.last_undo.is_empty() && matches!(self.load_phase, LoadPhase::Idle) {
                ui.horizontal(|ui| {
                    if ui
                        .small_button(format!(
                            "↩ Undo Last Agent Turn ({} file(s))",
                            self.last_undo.len()
                        ))
                        .clicked()
                    {
                        self.undo_last_turn();
                    }
                });
            }

            if self.pending_approval.is_some() {
                let mut decision: Option<ToolDecision> = None;
                if let Some(req) = &self.pending_approval {
                    egui::Frame::group(ui.style())
                        .fill(egui::Color32::from_rgb(44, 24, 18))
                        .stroke(egui::Stroke::new(1.5, egui::Color32::from_rgb(206, 66, 43)))
                        .show(ui, |ui| {
                            ui.strong(format!("⚠ Tool Approval Required: {}", req.tool_name));
                            egui::ScrollArea::vertical()
                                .id_salt("approval_args_scroll")
                                .max_height(95.0)
                                .show(ui, |ui| {
                                    ui.monospace(&req.args_pretty);
                                });
                            if let Some(diff) = &req.diff_preview {
                                ui.small("Unified Diff Preview:");
                                egui::ScrollArea::vertical()
                                    .id_salt("approval_diff_scroll")
                                    .max_height(130.0)
                                    .show(ui, |ui| {
                                        for line in diff.lines() {
                                            let color = if line.starts_with('+') && !line.starts_with("+++") {
                                                egui::Color32::from_rgb(74, 222, 128)
                                            } else if line.starts_with('-') && !line.starts_with("---") {
                                                egui::Color32::from_rgb(248, 113, 113)
                                            } else if line.starts_with("@@") {
                                                egui::Color32::from_rgb(230, 168, 64)
                                            } else {
                                                egui::Color32::from_rgb(210, 200, 192)
                                            };
                                            ui.colored_label(
                                                color,
                                                egui::RichText::new(line).monospace(),
                                            );
                                        }
                                    });
                            }
                            ui.horizontal(|ui| {
                                if ui.button("✔ Approve").clicked() {
                                    decision = Some(ToolDecision::Approve);
                                }
                                if ui.button("✖ Deny").clicked() {
                                    let reason = if self.deny_reason.trim().is_empty() {
                                        "User denied tool call".to_string()
                                    } else {
                                        self.deny_reason.trim().to_string()
                                    };
                                    decision = Some(ToolDecision::Deny(reason));
                                }
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.deny_reason)
                                        .hint_text("Optional deny reason...")
                                        .desired_width(220.0),
                                );
                            });
                        });
                }
                if let Some(dec) = decision {
                    if let Some(req) = self.pending_approval.take() {
                        let _ = req.reply_tx.send(dec);
                    }
                    self.deny_reason.clear();
                }
                ui.separator();
            }

            match self.active_tab {
                AppTab::Chat => self.render_chat_tab(ui),
                AppTab::Arena => self.render_arena_tab(ui),
                AppTab::Models => self.render_models_tab(ui),
                AppTab::Benchmarks => self.render_benchmarks_tab(ui),
            }

            if self.cancel_flag.load(Ordering::Relaxed) {
                if let Some(req) = self.pending_approval.take() {
                    let _ = req.reply_tx.send(ToolDecision::Deny("Cancelled".into()));
                }
            }
        });
    }
}

fn apply_rust_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();

    let rust_orange = egui::Color32::from_rgb(206, 66, 43);
    let rust_selected = egui::Color32::from_rgb(166, 53, 34);
    let copper_bright = egui::Color32::from_rgb(242, 140, 99);
    let bg_deep = egui::Color32::from_rgb(14, 12, 11);
    let bg_panel = egui::Color32::from_rgb(20, 18, 16);
    let bg_window = egui::Color32::from_rgb(24, 21, 19);
    let bg_faint = egui::Color32::from_rgb(30, 26, 23);
    let border_warm = egui::Color32::from_rgb(59, 49, 43);
    let text_main = egui::Color32::from_rgb(236, 228, 221);
    let text_weak = egui::Color32::from_rgb(168, 152, 140);

    visuals.dark_mode = true;
    visuals.panel_fill = bg_panel;
    visuals.window_fill = bg_window;
    visuals.window_stroke = egui::Stroke::new(1.0, border_warm);
    visuals.extreme_bg_color = bg_deep;
    visuals.text_edit_bg_color = Some(bg_deep);
    visuals.faint_bg_color = bg_faint;
    visuals.weak_text_color = Some(text_weak);
    visuals.hyperlink_color = egui::Color32::from_rgb(240, 120, 80);
    visuals.warn_fg_color = egui::Color32::from_rgb(230, 168, 64);
    visuals.error_fg_color = egui::Color32::from_rgb(232, 93, 74);
    visuals.slider_trailing_fill = true;

    visuals.selection.bg_fill = rust_selected;
    visuals.selection.stroke = egui::Stroke::new(1.0, copper_bright);
    visuals.text_cursor.stroke = egui::Stroke::new(2.0, copper_bright);

    visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(29, 25, 22);
    visuals.widgets.noninteractive.weak_bg_fill = egui::Color32::from_rgb(29, 25, 22);
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, border_warm);
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, text_main);

    visuals.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(40, 33, 29);
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(51, 41, 36);
    visuals.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(68, 55, 48));
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, egui::Color32::from_rgb(239, 232, 226));

    visuals.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(63, 37, 28);
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(74, 43, 32);
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, rust_orange);
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.5, egui::Color32::from_rgb(255, 247, 242));

    visuals.widgets.active.weak_bg_fill = egui::Color32::from_rgb(110, 44, 27);
    visuals.widgets.active.bg_fill = rust_orange;
    visuals.widgets.active.bg_stroke = egui::Stroke::new(1.0, copper_bright);
    visuals.widgets.active.fg_stroke = egui::Stroke::new(2.0, egui::Color32::WHITE);

    visuals.widgets.open.weak_bg_fill = egui::Color32::from_rgb(53, 35, 28);
    visuals.widgets.open.bg_fill = egui::Color32::from_rgb(34, 27, 23);
    visuals.widgets.open.bg_stroke = egui::Stroke::new(1.0, rust_orange);
    visuals.widgets.open.fg_stroke = egui::Stroke::new(1.0, text_main);

    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals(visuals);
}

fn open_path_in_os(path: &Path) {
    #[cfg(windows)]
    {
        if path.is_dir() {
            let _ = Command::new("explorer").arg(path).spawn();
        } else {
            let _ = Command::new("notepad").arg(path).spawn();
        }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(path).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(path).spawn();
    }
}

#[cfg(windows)]
fn attach_parent_console_for_cli() {
    extern "system" {
        fn AttachConsole(dw_process_id: u32) -> i32;
    }
    const ATTACH_PARENT_PROCESS: u32 = 0xFFFFFFFF;
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 3 && args[1] == "--latex-view" {
        latex_view::run_latex_webview(&args[2]);
        return Ok(());
    }
    if args.iter().any(|a| a == "--pi") {
        #[cfg(windows)]
        attach_parent_console_for_cli();
        let pi_args: Vec<String> = args
            .iter()
            .skip(1)
            .filter(|a| a.as_str() != "--pi")
            .cloned()
            .collect();
        pi_cli::run_pi_cli(&pi_args);
        return Ok(());
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 780.0]),
        ..Default::default()
    };
    eframe::run_native(
        "RustLLM",
        options,
        Box::new(|cc| {
            apply_rust_theme(&cc.egui_ctx);
            Ok(Box::new(LlmHubApp::new()))
        }),
    )
}
