use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use std::sync::OnceLock;

const KATEX_CSS_RAW: &str = include_str!("../assets/latex/katex.min.css");
const KATEX_JS: &str = include_str!("../assets/latex/katex.min.js");
const AUTO_RENDER_JS: &str = include_str!("../assets/latex/auto-render.min.js");
const MARKED_JS: &str = include_str!("../assets/latex/marked.min.js");

const EMBEDDED_FONTS: &[(&str, &[u8])] = &[
    ("KaTeX_AMS-Regular", include_bytes!("../assets/latex/fonts/KaTeX_AMS-Regular.woff2")),
    ("KaTeX_Caligraphic-Bold", include_bytes!("../assets/latex/fonts/KaTeX_Caligraphic-Bold.woff2")),
    ("KaTeX_Caligraphic-Regular", include_bytes!("../assets/latex/fonts/KaTeX_Caligraphic-Regular.woff2")),
    ("KaTeX_Fraktur-Bold", include_bytes!("../assets/latex/fonts/KaTeX_Fraktur-Bold.woff2")),
    ("KaTeX_Fraktur-Regular", include_bytes!("../assets/latex/fonts/KaTeX_Fraktur-Regular.woff2")),
    ("KaTeX_Main-Bold", include_bytes!("../assets/latex/fonts/KaTeX_Main-Bold.woff2")),
    ("KaTeX_Main-BoldItalic", include_bytes!("../assets/latex/fonts/KaTeX_Main-BoldItalic.woff2")),
    ("KaTeX_Main-Italic", include_bytes!("../assets/latex/fonts/KaTeX_Main-Italic.woff2")),
    ("KaTeX_Main-Regular", include_bytes!("../assets/latex/fonts/KaTeX_Main-Regular.woff2")),
    ("KaTeX_Math-BoldItalic", include_bytes!("../assets/latex/fonts/KaTeX_Math-BoldItalic.woff2")),
    ("KaTeX_Math-Italic", include_bytes!("../assets/latex/fonts/KaTeX_Math-Italic.woff2")),
    ("KaTeX_SansSerif-Bold", include_bytes!("../assets/latex/fonts/KaTeX_SansSerif-Bold.woff2")),
    ("KaTeX_SansSerif-Italic", include_bytes!("../assets/latex/fonts/KaTeX_SansSerif-Italic.woff2")),
    ("KaTeX_SansSerif-Regular", include_bytes!("../assets/latex/fonts/KaTeX_SansSerif-Regular.woff2")),
    ("KaTeX_Script-Regular", include_bytes!("../assets/latex/fonts/KaTeX_Script-Regular.woff2")),
    ("KaTeX_Size1-Regular", include_bytes!("../assets/latex/fonts/KaTeX_Size1-Regular.woff2")),
    ("KaTeX_Size2-Regular", include_bytes!("../assets/latex/fonts/KaTeX_Size2-Regular.woff2")),
    ("KaTeX_Size3-Regular", include_bytes!("../assets/latex/fonts/KaTeX_Size3-Regular.woff2")),
    ("KaTeX_Size4-Regular", include_bytes!("../assets/latex/fonts/KaTeX_Size4-Regular.woff2")),
    ("KaTeX_Typewriter-Regular", include_bytes!("../assets/latex/fonts/KaTeX_Typewriter-Regular.woff2")),
];

fn inlined_katex_css() -> &'static str {
    static CSS: OnceLock<String> = OnceLock::new();
    CSS.get_or_init(|| {
        let mut css = KATEX_CSS_RAW.to_string();
        for (stem, bytes) in EMBEDDED_FONTS {
            let needle = format!(
                "url(fonts/{stem}.woff2) format(\"woff2\"),url(fonts/{stem}.woff) format(\"woff\"),url(fonts/{stem}.ttf) format(\"truetype\")"
            );
            let b64 = B64.encode(bytes);
            let replacement = format!("url(data:font/woff2;base64,{b64}) format(\"woff2\")");
            css = css.replace(&needle, &replacement);
        }
        css
    })
}

pub fn run_latex_webview(json_path: &str) {
    use tao::event::{Event, WindowEvent};
    use tao::event_loop::{ControlFlow, EventLoop};
    use tao::window::WindowBuilder;
    use wry::WebViewBuilder;

    let raw_json = std::fs::read_to_string(json_path).unwrap_or_else(|_| "[]".to_string());
    let escaped_json = raw_json.replace("</script>", "<\\/script>");

    let katex_css = inlined_katex_css();
    let katex_js = KATEX_JS.replace("</script>", "<\\/script>");
    let auto_render_js = AUTO_RENDER_JS.replace("</script>", "<\\/script>");
    let marked_js = MARKED_JS.replace("</script>", "<\\/script>");

    let html = format!(
        r#"<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>LaTeX View (Offline WebView2)</title>
<style>{katex_css}</style>
<script>{katex_js}</script>
<script>{auto_render_js}</script>
<script>{marked_js}</script>
<style>
  body {{ background:#141210; color:#ece4dd; font-family:system-ui,sans-serif; padding:20px; max-width:920px; margin:0 auto; line-height:1.6; }}
  .msg {{ padding:12px 16px; border-radius:8px; margin-bottom:14px; border:1px solid #3b312b; }}
  .user {{ background:#261d19; border-color:#52352a; }}
  .assistant {{ background:#1c1816; }}
  .role {{ font-size:11px; text-transform:uppercase; color:#e86f4a; margin-bottom:4px; font-weight:700; }}
  .meta {{ font-size:11px; color:#a8988c; margin-top:8px; border-top:1px solid #3b312b; padding-top:4px; }}
  .att {{ font-size:11px; color:#f28c63; margin-bottom:6px; }}
  pre {{ background:#0e0c0b; border:1px solid #3b312b; padding:10px; border-radius:6px; overflow-x:auto; }}
</style>
</head>
<body>
<div id="root"></div>
<script>
  const msgs = {escaped_json};
  const root = document.getElementById('root');
  function norm(t) {{
    return t.replace(/\\\[([\s\S]*?)\\\]/g, (_, m) => `$$${{m}}$$`)
            .replace(/\\\(([\s\S]*?)\\\)/g, (_, m) => `$${{m}}$`);
  }}
  for (const m of msgs) {{
    const div = document.createElement('div');
    div.className = 'msg ' + m.role;
    const attHtml = (m.attachments && m.attachments.length)
      ? `<div class="att">Attachments: ${{m.attachments.join(', ')}}</div>`
      : '';
    const thinkHtml = m.thinking
      ? `<details style="margin-bottom:8px;color:#8b949e"><summary style="cursor:pointer">Thinking Process</summary><div>${{marked.parse(norm(m.thinking))}}</div></details>`
      : '';
    div.innerHTML = `<div class="role">${{m.role}}</div>${{attHtml}}${{thinkHtml}}<div>${{marked.parse(norm(m.content))}}</div>`
                  + (m.meta ? `<div class="meta">${{m.meta}}</div>` : '');
    root.appendChild(div);
  }}
  renderMathInElement(root, {{
    delimiters: [
      {{left: "$$", right: "$$", display: true}},
      {{left: "$", right: "$", display: false}}
    ],
    throwOnError: false
  }});
</script>
</body>
</html>"#
    );

    let event_loop = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("Local LLM Hub — Offline LaTeX View (WebView2)")
        .build(&event_loop)
        .unwrap();

    let _webview = WebViewBuilder::new()
        .with_html(html)
        .build(&window)
        .unwrap();

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            *control_flow = ControlFlow::Exit;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_latex_assets_inline_all_fonts() {
        let css = inlined_katex_css();
        assert!(!css.contains("url(fonts/"), "Found un-inlined font URL in CSS");
        let count = css.matches("data:font/woff2;base64,").count();
        assert_eq!(count, 20);
        assert!(!KATEX_JS.is_empty());
        assert!(!AUTO_RENDER_JS.is_empty());
        assert!(!MARKED_JS.is_empty());
    }
}
