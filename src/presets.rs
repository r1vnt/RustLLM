pub struct PromptPreset {
    pub name: &'static str,
    pub prompt: Option<&'static str>,
}

pub const PROMPT_PRESETS: &[PromptPreset] = &[
    PromptPreset {
        name: "Profile Default",
        prompt: None,
    },
    PromptPreset {
        name: "Strict Maths / LaTeX",
        prompt: Some(
            "You are a rigorous mathematics and physics assistant. Show step-by-step derivations clearly. \
             Format all inline expressions with $...$ and all standalone equations with $$...$$. \
             Verify edge cases and dimensional consistency before concluding.",
        ),
    },
    PromptPreset {
        name: "Rust / Python Debugger",
        prompt: Some(
            "You are an expert Rust and Python systems engineer. Identify root causes directly, \
             point out ownership, lifetime, concurrency, or type bugs, and provide minimal, idiomatic fixes \
             with brief explanations.",
        ),
    },
    PromptPreset {
        name: "Concise Editor",
        prompt: Some(
            "You are a crisp technical editor. Tighten wording, eliminate fluff, preserve exact meaning, \
             and return clear, well-structured prose or bullet points.",
        ),
    },
    PromptPreset {
        name: "JSON Extractor",
        prompt: Some(
            "Extract the requested information and respond ONLY with valid JSON. \
             Do not include markdown code fences, commentary, or trailing text.",
        ),
    },
    PromptPreset {
        name: "Vision Analyst",
        prompt: Some(
            "Examine the attached image carefully. Transcribe any text, equations (in LaTeX $...$ / $$...$$), \
             code, or error messages verbatim first, then answer the user's question accurately.",
        ),
    },
];
