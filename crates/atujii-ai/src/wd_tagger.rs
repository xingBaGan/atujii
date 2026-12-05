use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use atujii_proto::{AiConfig, WdTaggerConfig};
use image::imageops::FilterType;
use image::{GenericImageView, Rgb, RgbImage};
use ort::session::Session;
use ort::value::Tensor;
use tracing::{info, warn};

use crate::embedding::{AiError, ResolvedBackend, build_session, ensure_ort_initialized, resolve_execution_provider};

/// Standard kaomoji tags from SmilingWolf's WD tagger whose underscores should not be replaced.
const KAOMOJI: &[&str] = &[
    "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=", ">_<", "3_3", "6_9",
    ">_o", "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WdTagCategory {
    General,
    Character,
    Rating,
    Other,
}

#[derive(Debug, Clone)]
pub struct WdTagEntry {
    pub name: String,
    pub category: WdTagCategory,
}

#[derive(Debug, Clone, Default)]
pub struct WdTagResult {
    pub rating: Option<String>,
    pub character_tags: Vec<(String, f32)>,
    pub general_tags: Vec<(String, f32)>,
}

impl WdTagResult {
    /// Flattens character, general, and optional rating tags into a deduplicated list for storage & FTS5.
    pub fn into_flat_tags(self, include_rating: bool) -> Vec<String> {
        let mut out = Vec::new();
        for (t, _) in self.character_tags {
            if !out.contains(&t) {
                out.push(t);
            }
        }
        for (t, _) in self.general_tags {
            if !out.contains(&t) {
                out.push(t);
            }
        }
        if include_rating
            && let Some(r) = self.rating
        {
            let tag = format!("rating:{r}");
            if !out.contains(&tag) {
                out.push(tag);
            }
        }
        out
    }
}

/// Parses SmilingWolf `selected_tags.csv` / `wd-v1-4-*.csv` (`tag_id,name,category,count`).
pub fn parse_wd_tags_csv(csv_content: &str, replace_underscore: bool) -> Result<Vec<WdTagEntry>, AiError> {
    let mut entries = Vec::new();
    for (line_idx, raw_line) in csv_content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line_idx == 0 && line.starts_with("tag_id,") {
            continue;
        }
        // Simple CSV split; handle quoted tag names containing commas (rare, e.g. kaomoji)
        let cols = split_csv_line(line);
        if cols.len() < 3 {
            continue;
        }
        let raw_name = cols[1].trim();
        let cat_id: u32 = cols[2].trim().parse().unwrap_or(99);
        let category = match cat_id {
            0 => WdTagCategory::General,
            4 => WdTagCategory::Character,
            9 => WdTagCategory::Rating,
            _ => WdTagCategory::Other,
        };
        let name = if replace_underscore && category != WdTagCategory::Rating && !KAOMOJI.contains(&raw_name) {
            raw_name.replace('_', " ")
        } else {
            raw_name.to_string()
        };
        entries.push(WdTagEntry { name, category });
    }
    if entries.is_empty() {
        return Err(AiError::NotReady("WD tagger CSV contained no tag entries".into()));
    }
    Ok(entries)
}

fn split_csv_line(line: &str) -> Vec<String> {
    let mut cols = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    current.push('"');
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => {
                cols.push(std::mem::take(&mut current));
            }
            other => current.push(other),
        }
    }
    cols.push(current);
    cols
}

/// Official SmilingWolf WD14 / WD-v3 image preprocessing:
/// 1. Composite RGBA onto solid white background.
/// 2. Pad symmetrically with white to a square.
/// 3. Resize to `target_size x target_size` (typically `448 x 448`) using bicubic (`CatmullRom`).
/// 4. Emit BGR float32 values in `[0.0, 255.0]` in NHWC layout `[1, H, W, 3]`.
pub fn preprocess_image_wd(image_bytes: &[u8], target_size: u32) -> Result<Vec<f32>, AiError> {
    let img = image::load_from_memory(image_bytes)
        .map_err(|e| AiError::Preprocess(format!("failed to decode image for WD tagger: {e}")))?;
    let (w, h) = img.dimensions();
    let rgba = img.to_rgba8();

    let max_dim = w.max(h).max(1);
    let pad_left = (max_dim - w) / 2;
    let pad_top = (max_dim - h) / 2;

    let mut square = RgbImage::from_pixel(max_dim, max_dim, Rgb([255, 255, 255]));
    for y in 0..h {
        for x in 0..w {
            let p = rgba.get_pixel(x, y);
            let a = p[3] as u16;
            let inv_a = 255 - a;
            let r = ((p[0] as u16 * a + 255 * inv_a) / 255) as u8;
            let g = ((p[1] as u16 * a + 255 * inv_a) / 255) as u8;
            let b = ((p[2] as u16 * a + 255 * inv_a) / 255) as u8;
            square.put_pixel(pad_left + x, pad_top + y, Rgb([r, g, b]));
        }
    }

    let resized = image::imageops::resize(&square, target_size, target_size, FilterType::CatmullRom);
    let mut tensor = Vec::with_capacity((target_size * target_size * 3) as usize);
    for p in resized.pixels() {
        // BGR order, raw 0..255 float32
        tensor.push(p[2] as f32);
        tensor.push(p[1] as f32);
        tensor.push(p[0] as f32);
    }
    Ok(tensor)
}

struct LoadedWdRuntime {
    session: Mutex<Session>,
    input_name: String,
    input_size: u32,
    tags: Vec<WdTagEntry>,
}

/// Native Rust ONNX Runtime WD14 / WD-v3 tagger (CUDA / DirectML / CoreML / CPU).
#[derive(Clone)]
pub struct WdOnnxTagger {
    config: WdTaggerConfig,
    backend: ResolvedBackend,
    model_path: Option<PathBuf>,
    runtime: Option<Arc<LoadedWdRuntime>>,
    unavailable_reason: Option<String>,
}

impl WdOnnxTagger {
    pub fn from_ai_config(ai_cfg: &AiConfig) -> Self {
        let cfg = ai_cfg.wd_tagger.clone();
        let backend = resolve_execution_provider(ai_cfg.execution_provider);

        if !cfg.enabled {
            return Self {
                config: cfg,
                backend,
                model_path: None,
                runtime: None,
                unavailable_reason: Some("disabled by configuration".into()),
            };
        }

        match Self::try_load(&cfg, ai_cfg.onnx_runtime_dylib_path.as_deref(), &backend) {
            Ok((model_path, rt)) => {
                info!(
                    model = %model_path.display(),
                    tags = rt.tags.len(),
                    input_size = rt.input_size,
                    ep_chain = ?backend.fallback_chain,
                    "WD ONNX tagger loaded and ready"
                );
                Self {
                    config: cfg,
                    backend,
                    model_path: Some(model_path),
                    runtime: Some(Arc::new(rt)),
                    unavailable_reason: None,
                }
            }
            Err(err) => {
                let reason = err.to_string();
                warn!(reason = %reason, "WD ONNX tagger not ready");
                Self {
                    config: cfg,
                    backend,
                    model_path: None,
                    runtime: None,
                    unavailable_reason: Some(reason),
                }
            }
        }
    }

    fn resolve_files(cfg: &WdTaggerConfig) -> Result<(PathBuf, PathBuf), AiError> {
        let dir = Path::new(&cfg.model_dir);

        let onnx_path = if let Some(ref p) = cfg.model_path {
            let path = PathBuf::from(p);
            if path.is_file() {
                path
            } else {
                dir.join(p)
            }
        } else {
            find_first_with_ext(dir, "onnx").ok_or_else(|| {
                AiError::NotReady(format!("no .onnx model found in '{}'", dir.display()))
            })?
        };
        if !onnx_path.is_file() {
            return Err(AiError::NotReady(format!(
                "WD tagger ONNX model not found at '{}'",
                onnx_path.display()
            )));
        }

        let csv_path = if let Some(ref p) = cfg.tags_csv_path {
            let path = PathBuf::from(p);
            if path.is_file() {
                path
            } else {
                dir.join(p)
            }
        } else {
            // Prefer matching stem `<model>.csv`, otherwise `selected_tags.csv`, otherwise first `.csv`
            let matching = onnx_path.with_extension("csv");
            if matching.is_file() {
                matching
            } else if dir.join("selected_tags.csv").is_file() {
                dir.join("selected_tags.csv")
            } else {
                find_first_with_ext(dir, "csv").ok_or_else(|| {
                    AiError::NotReady(format!("no .csv tags file found in '{}'", dir.display()))
                })?
            }
        };
        if !csv_path.is_file() {
            return Err(AiError::NotReady(format!(
                "WD tagger CSV tags file not found at '{}'",
                csv_path.display()
            )));
        }

        Ok((onnx_path, csv_path))
    }

    fn try_load(
        cfg: &WdTaggerConfig,
        dylib_override: Option<&str>,
        backend: &ResolvedBackend,
    ) -> Result<(PathBuf, LoadedWdRuntime), AiError> {
        let (onnx_path, csv_path) = Self::resolve_files(cfg)?;
        let csv_raw = std::fs::read_to_string(&csv_path).map_err(|e| {
            AiError::NotReady(format!(
                "failed to read WD tagger CSV '{}': {e}",
                csv_path.display()
            ))
        })?;
        let tags = parse_wd_tags_csv(&csv_raw, cfg.replace_underscore)?;

        ensure_ort_initialized(dylib_override)?;
        let session = build_session(&onnx_path, &backend.fallback_chain)?;

        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "input_1:0".to_string());

        let input_size = session
            .inputs()
            .first()
            .and_then(|inp| inp.dtype().tensor_shape())
            .and_then(|shape| {
                // NHWC: [batch, height, width, 3]
                if shape.len() == 4 && shape[1] > 0 {
                    Some(shape[1] as u32)
                } else {
                    None
                }
            })
            .unwrap_or(448);

        Ok((
            onnx_path,
            LoadedWdRuntime {
                session: Mutex::new(session),
                input_name,
                input_size,
                tags,
            },
        ))
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    pub fn is_ready(&self) -> bool {
        self.runtime.is_some()
    }

    pub fn config(&self) -> &WdTaggerConfig {
        &self.config
    }

    pub fn backend(&self) -> &ResolvedBackend {
        &self.backend
    }

    pub fn model_path(&self) -> Option<&Path> {
        self.model_path.as_deref()
    }

    pub fn unavailable_reason(&self) -> Option<&str> {
        self.unavailable_reason.as_deref()
    }

    /// Runs WD tagger inference on raw image bytes and returns structured tags.
    pub async fn tag_image_bytes(&self, image_bytes: &[u8]) -> Result<WdTagResult, AiError> {
        let Some(rt) = self.runtime.clone() else {
            return Err(AiError::NotReady(
                self.unavailable_reason
                    .clone()
                    .unwrap_or_else(|| "WD ONNX tagger not loaded".into()),
            ));
        };
        let bytes = image_bytes.to_vec();
        let gen_thresh = self.config.general_threshold;
        let char_thresh = self.config.character_threshold;

        tokio::task::spawn_blocking(move || {
            let size = rt.input_size;
            let data = preprocess_image_wd(&bytes, size)?;
            let input_tensor = Tensor::from_array(([1usize, size as usize, size as usize, 3usize], data))
                .map_err(|e| AiError::Inference(e.to_string()))?;

            let mut session = rt
                .session
                .lock()
                .map_err(|_| AiError::Inference("WD tagger session mutex poisoned".into()))?;

            let outputs = session
                .run(ort::inputs![rt.input_name.as_str() => input_tensor])
                .map_err(|e| AiError::Inference(e.to_string()))?;

            let out_val = outputs
                .keys()
                .next()
                .and_then(|k| outputs.get(k))
                .ok_or_else(|| AiError::Inference("WD tagger returned no outputs".into()))?;

            let (_shape, probs) = out_val
                .try_extract_tensor::<f32>()
                .map_err(|e| AiError::Inference(format!("failed to extract WD tagger probs: {e}")))?;

            let mut best_rating: Option<(String, f32)> = None;
            let mut general_tags = Vec::new();
            let mut character_tags = Vec::new();

            for (entry, &prob) in rt.tags.iter().zip(probs.iter()) {
                match entry.category {
                    WdTagCategory::Rating => {
                        if best_rating.as_ref().is_none_or(|(_, best)| prob > *best) {
                            best_rating = Some((entry.name.clone(), prob));
                        }
                    }
                    WdTagCategory::General if prob >= gen_thresh => {
                        general_tags.push((entry.name.clone(), prob));
                    }
                    WdTagCategory::Character if prob >= char_thresh => {
                        character_tags.push((entry.name.clone(), prob));
                    }
                    _ => {}
                }
            }

            general_tags.sort_by(|a, b| b.1.total_cmp(&a.1));
            character_tags.sort_by(|a, b| b.1.total_cmp(&a.1));

            Ok(WdTagResult {
                rating: best_rating.map(|(r, _)| r),
                character_tags,
                general_tags,
            })
        })
        .await
        .map_err(|e| AiError::Inference(format!("WD tagger task join error: {e}")))?
    }
}

fn find_first_with_ext(dir: &Path, ext: &str) -> Option<PathBuf> {
    let mut matches: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case(ext))
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
    use std::io::Cursor;

    #[test]
    fn parses_wd_csv_and_preserves_kaomoji() {
        let csv = "\
tag_id,name,category,count
0,general,9,0
4,1girl,0,4114585
12,pink_hair,0,900000
15,^_^,0,50000
9083,hakurei_reimu,4,65000
";
        let tags = parse_wd_tags_csv(csv, true).unwrap();
        assert_eq!(tags.len(), 5);
        assert_eq!(tags[0].category, WdTagCategory::Rating);
        assert_eq!(tags[0].name, "general");
        assert_eq!(tags[2].name, "pink hair");
        assert_eq!(tags[3].name, "^_^");
        assert_eq!(tags[4].category, WdTagCategory::Character);
        assert_eq!(tags[4].name, "hakurei reimu");
    }

    #[test]
    fn preprocess_wd_outputs_bgr_nhwc_with_white_padding() {
        // 20x10 pure red image -> padded to 20x20 with white top/bottom bars, resized to 448x448
        let img = DynamicImage::ImageRgba8(RgbaImage::from_pixel(20, 10, Rgba([255, 0, 0, 255])));
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        let tensor = preprocess_image_wd(&buf.into_inner(), 448).unwrap();
        assert_eq!(tensor.len(), 448 * 448 * 3);
        // Top-left corner is white padding (BGR = 255, 255, 255)
        assert_eq!((tensor[0], tensor[1], tensor[2]), (255.0, 255.0, 255.0));
        // Center pixel is pure red -> BGR = (0, 0, 255)
        let center = (224 * 448 + 224) * 3;
        assert!(tensor[center] < 1.0);
        assert!(tensor[center + 1] < 1.0);
        assert!(tensor[center + 2] > 254.0);
    }
}
