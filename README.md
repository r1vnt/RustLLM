# RustLLM (`llm_hub`)

A fast, cross-platform pure-Rust desktop GUI and CLI agent harness for [Ollama](https://ollama.com), styled in a warm Rust Oxide dark theme. Designed to run smoothly on any system—from low-VRAM laptops to multi-GPU workstations.

## Features

- **Multi-Chat Sessions & Live Split Panes**: Fork any conversation at any message (`⑂ Split here`) or pin chats side by side (`◫`) to compare branches while reusing Ollama's KV prefix cache.
- **Thinking Traces & Air-Gapped Offline LaTeX**: Streams `message.thinking` into collapsible sections and renders Markdown + KaTeX math in an offline WebView2/WebKit window with KaTeX v0.16.11, Marked v12.0.2, and all 20 KaTeX `.woff2` fonts bundled directly into the binary.
- **Multimodal Vision & File Drop**: Paste clipboard screenshots (`Ctrl+V` / `📋`) or drag-and-drop images (`.png`, `.jpg`, `.webp`, etc.) and code/text files (`.rs`, `.py`, `.tex`, `.csv`, `.md`, etc.) with live next-prompt token estimates against `num_ctx`.
- **Context Fill & KV Cache Meter**: Tracks `prompt_eval_count`, `eval_count`, and `prompt_eval_cached_count` per chat (`1,480 / 2,048 ctx (72%) · 91% KV cache hit`).
- **Message Controls**: One-click **Copy**, **Copy Code**, **Copy LaTeX**, inline **Edit & Re-run**, **Regenerate**, and **Fork**.
- **Built-In Agent & Direct Pi Harness (`--pi`)**:
  - Six focused tool loadouts (`Pi Minimal`, `Core Code`, `Shell & Git`, `Maths & Data`, `Hub & Memory`, `Web Research`).
  - Sandboxed workspace path resolution (`AGENTS.md` auto-loading), human-in-the-loop **Approve / Deny** gate with **unified diff previews**, one-click **Undo Last Agent Turn**, secret redaction, process-tree timeout cleanup, and `.jsonl` run ledgers.
  - Direct CLI/REPL mode via `llm_hub --pi` and a one-click terminal launcher (**🖥 Pi CLI**).
  - Keyless live `web_search` fallback via arXiv, Crossref, and Wikipedia (plus optional `OLLAMA_API_KEY` support).
- **RAM-Safe Sequential Arena & Benchmark Harness**:
  - **Arena / Compare** tab runs Model A, unloads it (`keep_alive: 0`), then runs Model B side by side with optional fixed seed.
  - **Benchmarks** tab runs `eval_suite.json` sequentially with JSON Schema `format` checks, regex/substring/command verification, prefill/decode `tok/s`, KV hit %, and CSV/JSON export.
- **Model Manager, Persistent History & Presets**: Pull/inspect/delete models (`/api/pull`, `/api/show`, `/api/delete`), search saved chats, export to `.md` or `.tex`, swap system prompt presets without overwriting model profiles, and summon Ferris the Crab via `/buddy` or `🦀`.

## Prerequisites

- [Rust](https://rustup.rs/) toolchain (`cargo` / `rustc`, edition 2021)
- [Ollama](https://ollama.com/) running locally (`http://127.0.0.1:11434`) or accessible via `OLLAMA_HOST` / the UI `Ollama:` URL setting
- On Linux: WebKitGTK & GTK development packages required by `tao`/`wry` (e.g. `libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev libxdo-dev`)

## Build & Run

```bash
# Run unit tests
cargo test --release

# Build optimized release binary
cargo build --release

# Launch desktop GUI
cargo run --release
```

### Direct Pi CLI / REPL

```bash
# Interactive REPL using your first installed Ollama model
./target/release/llm_hub --pi

# One-shot task with a specific model and workspace
./target/release/llm_hub --pi --model qwen3.5:4b --workspace . "Check cargo check errors"

# Show all CLI flags
./target/release/llm_hub --pi --help
```

## Configuration

Runtime files (`llm_hub_config.json`, `llm_hub_chats/`, `llm_hub_exports/`, `llm_hub_ledgers/`, `llm_hub_memory.json`, `eval_suite.json`) are stored alongside the executable and ignored by `.gitignore`.

- `OLLAMA_HOST`: Overrides the default `http://127.0.0.1:11434` endpoint.
- `OLLAMA_API_KEY` *(optional)*: Enables Ollama's hosted `api/web_search`; when unset, `web_search` falls back to keyless arXiv, Crossref, and Wikipedia APIs.

## License & Third-Party Assets

- Project source code is licensed under the [MIT License](LICENSE).
- Bundled offline rendering assets under `assets/latex/` include [KaTeX](https://katex.org/) v0.16.11 (MIT License) and [Marked](https://marked.js.org/) v12.0.2 (MIT License).
