use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

use std::path::PathBuf;
use std::sync::mpsc::SyncSender;

pub const DEFAULT_OLLAMA_URL: &str = "http://127.0.0.1:11434";

pub fn resolve_default_ollama_url() -> String {
    if let Ok(raw) = std::env::var("OLLAMA_HOST") {
        let t = raw.trim().trim_end_matches('/');
        if !t.is_empty() {
            if t.starts_with("http://") || t.starts_with("https://") {
                return t.to_string();
            }
            return format!("http://{t}");
        }
    }
    DEFAULT_OLLAMA_URL.to_string()
}

pub fn logical_cpu_count() -> u32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4)
        .max(1)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ToolLoadout {
    PiMinimal,
    CoreCode,
    ShellGit,
    MathsData,
    HubMemory,
    ResearchWeb,
}

impl ToolLoadout {
    pub const ALL: &'static [ToolLoadout] = &[
        ToolLoadout::PiMinimal,
        ToolLoadout::CoreCode,
        ToolLoadout::ShellGit,
        ToolLoadout::MathsData,
        ToolLoadout::HubMemory,
        ToolLoadout::ResearchWeb,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ToolLoadout::PiMinimal => "Pi Minimal (4 tools)",
            ToolLoadout::CoreCode => "Core Code (FS & Edit)",
            ToolLoadout::ShellGit => "Shell, Checks & Git",
            ToolLoadout::MathsData => "Maths, CSV & LaTeX",
            ToolLoadout::HubMemory => "Hub, Memory & RAG",
            ToolLoadout::ResearchWeb => "Web Research (Online)",
        }
    }
}

#[derive(Clone)]
pub struct UndoEntry {
    pub path: PathBuf,
    pub original_bytes: Option<Vec<u8>>,
}

#[derive(Clone, Default)]
pub struct AgentTelemetry {
    pub step: usize,
    pub max_steps: usize,
    pub tool_tokens: usize,
    pub dup_blocked: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AppTab {
    Chat,
    Arena,
    Models,
    Benchmarks,
}

#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ThinkMode {
    Default,
    Off,
    On,
}

fn default_keep_thinking() -> bool {
    true
}

fn default_num_gpu_layers() -> i32 {
    -1
}

fn default_num_batch() -> u32 {
    256
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    pub use_gpu: bool,
    pub num_ctx: u32,
    pub num_thread: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub num_predict: i32,
    pub think_mode: ThinkMode,
    pub system_prompt: String,
    #[serde(default)]
    pub last_load_secs: Option<f32>,
    #[serde(default = "default_keep_thinking")]
    pub keep_thinking_in_tool_loop: bool,
    #[serde(default = "default_num_gpu_layers")]
    pub num_gpu_layers: i32,
    #[serde(default = "default_num_batch")]
    pub num_batch: u32,
    #[serde(default)]
    pub low_vram: bool,
}

impl ModelProfile {
    pub fn default_for(model: &str) -> Self {
        let m = model.to_lowercase();
        let is_qwen35 = m.contains("qwen3.5");
        let is_gemma4 = m.contains("gemma4");
        let cores = logical_cpu_count();
        let default_threads = (cores / 2).max(2).min(cores);
        Self {
            use_gpu: true,
            num_ctx: 2048,
            num_thread: default_threads,
            temperature: if is_qwen35 { 0.6 } else { 0.7 },
            top_p: 0.9,
            repeat_penalty: 1.1,
            presence_penalty: if is_qwen35 { 1.5 } else { 0.0 },
            num_predict: -1,
            think_mode: if is_qwen35 { ThinkMode::Off } else { ThinkMode::Default },
            system_prompt: "You are a concise, accurate assistant. Format all mathematics in LaTeX ($...$ for inline, $$...$$ for display).".into(),
            last_load_secs: None,
            keep_thinking_in_tool_loop: !is_gemma4,
            num_gpu_layers: -1,
            num_batch: 256,
            low_vram: false,
        }
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct SavedConfig {
    pub profiles: HashMap<String, ModelProfile>,
    #[serde(default)]
    pub ollama_api_key: String,
    #[serde(default)]
    pub ollama_url: String,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub thinking: String,
    #[serde(default)]
    pub meta: String,
    #[serde(default)]
    pub images: Vec<String>,
    #[serde(default)]
    pub attachments: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    pub updated_unix: u64,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub fork_msg_idx: Option<usize>,
    pub messages: Vec<ChatMsg>,
    #[serde(skip)]
    pub draft_input: String,
    #[serde(default)]
    pub model_override: Option<String>,
    #[serde(skip)]
    pub pending_attachments: Vec<PendingAttachment>,
    #[serde(skip)]
    pub editing_msg_idx: Option<usize>,
    #[serde(skip)]
    pub editing_text: String,
    #[serde(default)]
    pub last_ctx_used: u64,
    #[serde(default)]
    pub last_ctx_limit: u32,
    #[serde(default)]
    pub last_kv_hit_pct: Option<f32>,
}

#[derive(Clone)]
pub enum PendingAttachment {
    Image {
        id: String,
        name: String,
        base64: String,
        preview_rgba: Option<(usize, usize, Vec<u8>)>,
        bytes_len: usize,
    },
    TextFile {
        name: String,
        ext: String,
        content: String,
        est_tokens: usize,
    },
}

#[derive(Clone, Default)]
pub struct ArenaSlot {
    pub model: String,
    pub thinking: String,
    pub content: String,
    pub meta: String,
    pub phase: String,
    pub done: bool,
    pub error: Option<String>,
}

#[derive(Clone)]
pub struct ArenaState {
    pub model_a: String,
    pub model_b: String,
    pub prompt: String,
    pub use_seed: bool,
    pub seed: i64,
    pub running: bool,
    pub slot_a: ArenaSlot,
    pub slot_b: ArenaSlot,
}

impl Default for ArenaState {
    fn default() -> Self {
        Self {
            model_a: String::new(),
            model_b: String::new(),
            prompt: String::new(),
            use_seed: true,
            seed: 42,
            running: false,
            slot_a: ArenaSlot::default(),
            slot_b: ArenaSlot::default(),
        }
    }
}

#[derive(Clone, Default)]
pub struct ModelDetails {
    pub name: String,
    pub parameter_size: String,
    pub quantization_level: String,
    pub family: String,
    pub format: String,
    pub context_length: Option<u64>,
    pub capabilities: Vec<String>,
    pub template: String,
    pub parameters: String,
    pub license: String,
}

#[derive(Clone, Default)]
pub struct PullState {
    pub model_input: String,
    pub active: bool,
    pub status: String,
    pub completed: u64,
    pub total: u64,
}

#[derive(Clone, Default)]
pub struct SystemStats {
    pub ram_used_gb: f64,
    pub ram_total_gb: f64,
    pub gpu_info: String,
    pub loaded_models: Vec<String>,
    pub ollama_online: bool,
}

pub enum LoadPhase {
    Idle,
    Unloading { model: String, started: Instant },
    Loading { model: String, started: Instant, est_secs: f32 },
    Generating { model: String, started: Instant },
}

pub enum ToolDecision {
    Approve,
    Deny(String),
}

pub struct ApprovalRequest {
    pub tool_name: String,
    pub args_pretty: String,
    pub diff_preview: Option<String>,
    pub reply_tx: SyncSender<ToolDecision>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct EvalCase {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub json_schema: Option<serde_json::Value>,
    #[serde(default)]
    pub must_contain: Vec<String>,
    #[serde(default)]
    pub regex_match: Option<String>,
    #[serde(default)]
    pub json_parse: bool,
    #[serde(default)]
    pub verify_cmd: Option<String>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct EvalResult {
    pub case_id: String,
    pub model: String,
    pub repetition: u32,
    pub passed: bool,
    pub check_detail: String,
    pub load_secs: f64,
    pub prompt_eval_count: u64,
    pub prompt_eval_cached_count: u64,
    pub prompt_tok_s: f64,
    pub eval_count: u64,
    pub eval_tok_s: f64,
    pub cache_hit_pct: f64,
    pub done_reason: String,
    pub response_preview: String,
}

#[derive(Clone)]
pub struct BenchmarkState {
    pub suite: Vec<EvalCase>,
    pub model_a: String,
    pub model_b: String,
    pub compare_two: bool,
    pub use_seed: bool,
    pub seed: i64,
    pub warmup: bool,
    pub repetitions: u32,
    pub running: bool,
    pub status: String,
    pub results: Vec<EvalResult>,
    pub new_case_id: String,
    pub new_case_prompt: String,
    pub new_case_must_contain: String,
    pub new_case_schema: String,
}

impl Default for BenchmarkState {
    fn default() -> Self {
        Self {
            suite: Vec::new(),
            model_a: String::new(),
            model_b: String::new(),
            compare_two: false,
            use_seed: true,
            seed: 42,
            warmup: true,
            repetitions: 1,
            running: false,
            status: String::new(),
            results: Vec::new(),
            new_case_id: String::new(),
            new_case_prompt: String::new(),
            new_case_must_contain: String::new(),
            new_case_schema: String::new(),
        }
    }
}

pub enum WorkerEvent {
    ModelsFetched(Vec<(String, u64)>),
    Unloading(String),
    Loading(String),
    FirstToken,
    ThinkingToken(String),
    Token(String),
    ApprovalNeeded(ApprovalRequest),
    ToolActivity(String),
    AgentTelemetry(AgentTelemetry),
    UndoRecorded(Vec<UndoEntry>),
    Done {
        model: String,
        tok_s: f64,
        tokens: u64,
        prompt_tokens: u64,
        cached_tokens: u64,
        ctx_limit: u32,
        load_secs: Option<f32>,
    },
    PreloadDone { model: String, load_secs: f32 },
    ArenaPhase { slot: u8, text: String },
    ArenaThinking { slot: u8, text: String },
    ArenaToken { slot: u8, text: String },
    ArenaSlotDone { slot: u8, meta: String },
    ArenaError { slot: u8, err: String },
    ArenaFinished,
    PullProgress { status: String, completed: u64, total: u64 },
    PullFinished { model: String, ok: bool, msg: String },
    ModelDeleted { model: String, ok: bool, msg: String },
    ModelDetailsLoaded(Result<ModelDetails, String>),
    BenchProgress(String),
    BenchCaseDone(EvalResult),
    BenchFinished,
    Error(String),
}
