use crate::types::PendingAttachment;
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use eframe::egui;
use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ATTACH_ID: AtomicU64 = AtomicU64::new(1);

fn next_id(prefix: &str) -> String {
    let n = NEXT_ATTACH_ID.fetch_add(1, Ordering::Relaxed);
    format!("{}_{}", prefix, n)
}

pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        (text.chars().count() + 3) / 4
    }
}

fn downscale_rgba_preview(w: usize, h: usize, rgba: &[u8], max_dim: usize) -> (usize, usize, Vec<u8>) {
    if w == 0 || h == 0 {
        return (1, 1, vec![0, 0, 0, 0]);
    }
    if w <= max_dim && h <= max_dim {
        return (w, h, rgba.to_vec());
    }
    let scale = (max_dim as f32 / w.max(h) as f32).min(1.0);
    let nw = ((w as f32 * scale).round() as usize).max(1);
    let nh = ((h as f32 * scale).round() as usize).max(1);
    let mut out = vec![0u8; nw * nh * 4];
    for ny in 0..nh {
        let sy = (ny * h / nh).min(h - 1);
        for nx in 0..nw {
            let sx = (nx * w / nw).min(w - 1);
            let src_idx = (sy * w + sx) * 4;
            let dst_idx = (ny * nw + nx) * 4;
            out[dst_idx..dst_idx + 4].copy_from_slice(&rgba[src_idx..src_idx + 4]);
        }
    }
    (nw, nh, out)
}

fn try_decode_preview(bytes: &[u8]) -> Option<(usize, usize, Vec<u8>)> {
    let img = image::load_from_memory(bytes).ok()?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Some(downscale_rgba_preview(w as usize, h as usize, rgba.as_raw(), 96))
}

pub fn paste_clipboard_image() -> Result<Option<PendingAttachment>, String> {
    let mut clipboard = arboard::Clipboard::new().map_err(|e| format!("Clipboard error: {}", e))?;
    let img_data = match clipboard.get_image() {
        Ok(d) => d,
        Err(arboard::Error::ContentNotAvailable) => return Ok(None),
        Err(e) => return Err(format!("Clipboard read error: {}", e)),
    };

    let w = img_data.width as u32;
    let h = img_data.height as u32;
    let mut png_bytes = Vec::new();
    PngEncoder::new(&mut png_bytes)
        .write_image(&img_data.bytes, w, h, ExtendedColorType::Rgba8)
        .map_err(|e| format!("PNG encode failed: {}", e))?;

    let preview = downscale_rgba_preview(img_data.width, img_data.height, &img_data.bytes, 96);
    let bytes_len = png_bytes.len();
    let b64 = B64.encode(&png_bytes);
    let id = next_id("clip");

    Ok(Some(PendingAttachment::Image {
        name: format!("clipboard_{}x{}.png", w, h),
        base64: b64,
        preview_rgba: Some(preview),
        bytes_len,
        id,
    }))
}

fn is_image_ext(ext: &str) -> bool {
    matches!(
        ext,
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tiff" | "tif"
    )
}

fn is_known_text_ext(ext: &str) -> bool {
    matches!(
        ext,
        "py" | "rs"
            | "tex"
            | "csv"
            | "md"
            | "txt"
            | "json"
            | "toml"
            | "yaml"
            | "yml"
            | "js"
            | "jsx"
            | "ts"
            | "tsx"
            | "c"
            | "cpp"
            | "cc"
            | "h"
            | "hpp"
            | "go"
            | "java"
            | "sh"
            | "ps1"
            | "sql"
            | "xml"
            | "html"
            | "css"
            | "log"
            | "ini"
            | "cfg"
            | "env"
            | "ron"
    )
}

pub fn handle_dropped_file(dropped: &egui::DroppedFileHandle) -> Result<PendingAttachment, String> {
    let path = dropped.path();
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("dropped_file")
        .to_string();

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let raw_bytes: Vec<u8> = dropped.bytes()?;

    if is_image_ext(&ext) {
        let preview = try_decode_preview(&raw_bytes);
        let bytes_len = raw_bytes.len();
        let b64 = B64.encode(&raw_bytes);
        return Ok(PendingAttachment::Image {
            id: next_id("img"),
            name,
            base64: b64,
            preview_rgba: preview,
            bytes_len,
        });
    }

    if is_known_text_ext(&ext) || !raw_bytes.contains(&0) {
        let text = String::from_utf8(raw_bytes)
            .map_err(|_| format!("{} is not valid UTF-8 text", name))?;
        let est_tokens = estimate_tokens(&text).max(1);
        return Ok(PendingAttachment::TextFile {
            name,
            ext,
            content: text,
            est_tokens,
        });
    }

    Err(format!("Unsupported binary file: {}", name))
}

pub fn format_prompt_with_attachments(
    prompt: &str,
    attachments: &[PendingAttachment],
) -> (String, Vec<String>, Vec<String>) {
    let mut blocks = Vec::new();
    let mut images = Vec::new();
    let mut labels = Vec::new();

    for att in attachments {
        match att {
            PendingAttachment::Image {
                name,
                base64,
                bytes_len,
                ..
            } => {
                images.push(base64.clone());
                labels.push(format!("{} ({:.1} KB)", name, *bytes_len as f64 / 1024.0));
            }
            PendingAttachment::TextFile {
                name,
                ext,
                content,
                est_tokens,
                ..
            } => {
                let lang = if ext.is_empty() { "text" } else { ext.as_str() };
                blocks.push(format!(
                    "### Attached File: `{}`\n```{}\n{}\n```",
                    name,
                    lang,
                    content.trim_end()
                ));
                labels.push(format!("{} (~{} tok)", name, est_tokens));
            }
        }
    }

    let full_prompt = if blocks.is_empty() {
        prompt.to_string()
    } else if prompt.trim().is_empty() {
        blocks.join("\n\n")
    } else {
        format!("{}\n\n{}", blocks.join("\n\n"), prompt)
    };

    (full_prompt, images, labels)
}
