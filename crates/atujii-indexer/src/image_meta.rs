use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::pipeline::IndexerError;

/// Extracted image properties including dominant palette and generative prompts (ComfyUI / SD).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ImageMetadata {
    pub width: i32,
    pub height: i32,
    pub aspect_ratio: f64,
    pub dominant_colors: Vec<String>,
    pub comfyui_prompt: Option<Value>,
    pub comfyui_workflow: Option<Value>,
    pub sd_parameters: Option<String>,
    pub extracted_prompt_text: Option<String>,
}

impl ImageMetadata {
    /// Converts generative metadata into `assets.extra_meta_json` payload.
    pub fn to_extra_meta(&self) -> Option<Value> {
        let mut obj = Map::new();
        if let Some(ref text) = self.extracted_prompt_text {
            obj.insert("prompt_text".to_string(), Value::String(text.clone()));
        }
        if let Some(ref sd) = self.sd_parameters {
            obj.insert("sd_parameters".to_string(), Value::String(sd.clone()));
        }
        if let Some(ref prompt) = self.comfyui_prompt {
            obj.insert("comfyui_prompt".to_string(), prompt.clone());
        }
        if let Some(ref workflow) = self.comfyui_workflow {
            obj.insert("comfyui_workflow".to_string(), workflow.clone());
        }
        if obj.is_empty() {
            None
        } else {
            Some(Value::Object(obj))
        }
    }
}

/// Extracts top `max_colors` dominant hex colors (`#RRGGBB`) via fast 64x64 quantized histogram.
fn extract_dominant_colors(img: &DynamicImage, max_colors: usize) -> Vec<String> {
    let thumb = img.resize(64, 64, FilterType::Triangle).to_rgb8();
    type ColorBucketKey = (u8, u8, u8);
    type ColorBucketAcc = (u64, u64, u64, u64);
    let mut buckets: HashMap<ColorBucketKey, ColorBucketAcc> = HashMap::new();

    for px in thumb.pixels() {
        // 5-bit per channel quantization (32 levels) groups subtle shading cleanly
        let key = (px[0] >> 3, px[1] >> 3, px[2] >> 3);
        let entry = buckets.entry(key).or_insert((0, 0, 0, 0));
        entry.0 += 1;
        entry.1 += px[0] as u64;
        entry.2 += px[1] as u64;
        entry.3 += px[2] as u64;
    }

    let mut ranked: Vec<(u64, u8, u8, u8)> = buckets
        .into_values()
        .map(|(count, r, g, b)| (count, (r / count) as u8, (g / count) as u8, (b / count) as u8))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0));

    let mut out = Vec::new();
    for (_, r, g, b) in ranked {
        // Skip near-duplicate buckets already selected
        let hex = format!("#{r:02X}{g:02X}{b:02X}");
        if !out.contains(&hex) {
            out.push(hex);
            if out.len() >= max_colors {
                break;
            }
        }
    }
    out
}

/// Pulls positive prompt strings from a ComfyUI `prompt` JSON graph (e.g., `CLIPTextEncode` nodes).
fn extract_comfyui_text_prompts(prompt_json: &Value) -> Option<String> {
    let obj = prompt_json.as_object()?;
    let mut texts = Vec::new();
    for node in obj.values() {
        let class_type = node
            .get("class_type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if (class_type.contains("CLIPTextEncode") || class_type.contains("Prompt"))
            && let Some(text) = node
                .get("inputs")
                .and_then(|i| i.get("text"))
                .and_then(Value::as_str)
        {
            let trimmed = text.trim();
            if !trimmed.is_empty() && !texts.iter().any(|t| t == trimmed) {
                texts.push(trimmed.to_string());
            }
        }
    }
    if texts.is_empty() {
        None
    } else {
        Some(texts.join(" | "))
    }
}

/// Reads PNG text chunks (`tEXt`, `iTXt`, `zTXt`) to recover ComfyUI / Stable Diffusion metadata.
fn read_png_text_chunks(path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(file) = File::open(path) else {
        return map;
    };
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_limits(png::Limits {
        bytes: 64 * 1024 * 1024,
    });
    let Ok(reader) = decoder.read_info() else {
        return map;
    };
    let info = reader.info();
    for chunk in &info.uncompressed_latin1_text {
        map.insert(chunk.keyword.clone(), chunk.text.clone());
    }
    for chunk in &info.compressed_latin1_text {
        if let Ok(text) = chunk.get_text() {
            map.insert(chunk.keyword.clone(), text);
        }
    }
    for chunk in &info.utf8_text {
        if let Ok(text) = chunk.get_text() {
            map.insert(chunk.keyword.clone(), text);
        }
    }
    map
}

/// Extracts dimensions, aspect ratio, dominant colors, and ComfyUI / SD prompts from an image file.
pub fn extract_image_metadata(path: &Path) -> Result<ImageMetadata, IndexerError> {
    let img = image::open(path)?;
    let (w, h) = img.dimensions();
    let aspect_ratio = if h > 0 { w as f64 / h as f64 } else { 0.0 };
    let dominant_colors = extract_dominant_colors(&img, 5);

    let mut comfyui_prompt = None;
    let mut comfyui_workflow = None;
    let mut sd_parameters = None;
    let mut extracted_prompt_text = None;

    let is_png = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));

    if is_png {
        let chunks = read_png_text_chunks(path);
        if let Some(raw_prompt) = chunks.get("prompt")
            && let Ok(parsed) = serde_json::from_str::<Value>(raw_prompt)
        {
            extracted_prompt_text = extract_comfyui_text_prompts(&parsed);
            comfyui_prompt = Some(parsed);
        }
        if let Some(raw_wf) = chunks.get("workflow")
            && let Ok(parsed) = serde_json::from_str::<Value>(raw_wf)
        {
            comfyui_workflow = Some(parsed);
        }
        if let Some(params) = chunks.get("parameters") {
            let trimmed = params.trim();
            if !trimmed.is_empty() {
                sd_parameters = Some(trimmed.to_string());
                if extracted_prompt_text.is_none() {
                    // First line of A1111 `parameters` is the positive prompt
                    if let Some(first_line) = trimmed.lines().next() {
                        extracted_prompt_text = Some(first_line.trim().to_string());
                    }
                }
            }
        }
    }

    Ok(ImageMetadata {
        width: w as i32,
        height: h as i32,
        aspect_ratio,
        dominant_colors,
        comfyui_prompt,
        comfyui_workflow,
        sd_parameters,
        extracted_prompt_text,
    })
}

/// Computes a 64-bit perceptual difference hash (dHash) for fast keyframe deduplication.
pub fn compute_dhash(img: &DynamicImage) -> u64 {
    let gray = img.resize_exact(9, 8, FilterType::Triangle).to_luma8();
    let mut hash = 0u64;
    let mut bit = 0u32;
    for y in 0..8 {
        for x in 0..8 {
            let left = gray.get_pixel(x, y)[0];
            let right = gray.get_pixel(x + 1, y)[0];
            if left > right {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Hamming distance between two 64-bit perceptual hashes (`0` = visually identical).
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Writes an aspect-preserving thumbnail proxy image to `dst` (creating parent dirs automatically).
pub fn generate_thumbnail(src: &Path, dst: &Path, max_edge: u32) -> Result<(), IndexerError> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let img = image::open(src)?;
    let resized = img.resize(max_edge, max_edge, FilterType::Lanczos3);
    resized.save(dst)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufWriter;
    use tempfile::TempDir;

    #[test]
    fn extracts_png_dimensions_colors_and_comfyui_prompt() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("comfy_sample.png");

        // Write a tiny 32x16 PNG with a ComfyUI `prompt` tEXt chunk
        let file = File::create(&path).unwrap();
        let mut encoder = png::Encoder::new(BufWriter::new(file), 32, 16);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .add_text_chunk(
                "prompt".to_string(),
                r#"{"6":{"class_type":"CLIPTextEncode","inputs":{"text":"cyberpunk neon rain mech, low angle"}}}"#.to_string(),
            )
            .unwrap();
        let mut writer = encoder.write_header().unwrap();
        let mut pixels = Vec::with_capacity(32 * 16 * 3);
        for _ in 0..(32 * 16) {
            pixels.extend_from_slice(&[20, 40, 220]);
        }
        writer.write_image_data(&pixels).unwrap();
        drop(writer);

        let meta = extract_image_metadata(&path).unwrap();
        assert_eq!(meta.width, 32);
        assert_eq!(meta.height, 16);
        assert!((meta.aspect_ratio - 2.0).abs() < 1e-6);
        assert!(!meta.dominant_colors.is_empty());
        assert_eq!(
            meta.extracted_prompt_text.as_deref(),
            Some("cyberpunk neon rain mech, low angle")
        );
        assert!(meta.comfyui_prompt.is_some());
    }
}
