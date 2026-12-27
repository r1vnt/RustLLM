use crate::types::SystemStats;

const FERRIS_TIPS: &[&str] = &[
    "Zero-cost abstractions, 100% pure Rust, and 4 GB VRAM safe!",
    "Tip: Use Split View (`◫` or `⑂ Split here`) to reuse Ollama's KV prefix cache.",
    "Tip: Keep dynamic stats out of the front of your system prompt so KV cache hits stay high.",
    "Tip: Try `/buddy <message>` to make me say anything in a speech bubble!",
    "Remember: `gemma4` prefers `keep_thinking_in_tool_loop = false`, while `qwen3.5` keeps it on.",
    "Rust fact: Ferris gets his name from 'ferrous' (iron) + Rustacean!",
];

pub fn render_ferris_buddy(arg: &str, stats: &SystemStats) -> String {
    let trimmed = arg.trim();
    let bubble = if trimmed.eq_ignore_ascii_case("stats") {
        let loaded = if stats.loaded_models.is_empty() {
            "none".to_string()
        } else {
            stats.loaded_models.join(", ")
        };
        format!(
            "RAM: {:.2}/{:.2} GB | {} | Loaded: {}",
            stats.ram_used_gb, stats.ram_total_gb, stats.gpu_info, loaded
        )
    } else if !trimmed.is_empty() {
        trimmed.to_string()
    } else {
        let idx = ((stats.ram_used_gb * 1000.0) as usize) % FERRIS_TIPS.len();
        FERRIS_TIPS[idx].to_string()
    };

    let border_len = bubble.chars().count().min(68) + 2;
    let top = format!(" .{}.", "-".repeat(border_len));
    let bot = format!(" '{}'", "-".repeat(border_len));
    let line = format!("( {bubble} )");

    format!(
        "{top}\n{line}\n{bot}\n\
         \\   /\\\n\
          \\ /  \\\n\
             _~^~^~_       🦀\n\
         \\) /  o o  \\ (/\n\
           '_   -   _'\n\
           / '-----' \\\n\
         /| |  |||  | |\\\n\
        (_|_|__|||__|_|_)"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buddy_renders_ferris_crab() {
        let stats = SystemStats::default();
        let art = render_ferris_buddy("hello rust", &stats);
        assert!(art.contains("hello rust"));
        assert!(art.contains("o o"));
        assert!(art.contains("-----"));
    }
}
