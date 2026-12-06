use std::collections::HashMap;
use std::io::Cursor;

use image::{DynamicImage, GenericImageView, ImageFormat, Rgb, RgbImage, imageops::FilterType};
use serde::{Deserialize, Serialize};

/// Detected chroma-key background backdrop type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChromaKeyKind {
    None,
    GreenScreen,
    BlueScreen,
}

impl ChromaKeyKind {
    pub fn is_chroma_key(self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn auto_tags(self) -> &'static [&'static str] {
        match self {
            Self::GreenScreen => &["green_screen", "chroma_key", "绿幕", "抠像"],
            Self::BlueScreen => &["blue_screen", "chroma_key", "蓝幕", "抠像"],
            Self::None => &[],
        }
    }
}

/// Normalized bounding box `[x0, y0, x1, y1]` in `[0.0, 1.0]` coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedBBox {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// Result of pure-local HSV chroma-key & foreground analysis on a single video/image frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChromaFrameAnalysis {
    pub kind: ChromaKeyKind,
    /// Fraction of all pixels matching the detected chroma-key backdrop (`0.0..=1.0`).
    pub bg_ratio: f32,
    /// Fraction of outer 10% border pixels matching the detected chroma-key backdrop (`0.0..=1.0`).
    pub border_ratio: f32,
    /// Fraction of non-backdrop foreground pixels (`1.0 - bg_ratio` when chroma-key, else `1.0`).
    pub foreground_ratio: f32,
    /// Tight foreground bounding box in normalized coordinates (when foreground is present).
    pub foreground_bbox: Option<NormalizedBBox>,
    /// Mean gradient sharpness over foreground pixels (higher = crisper action frame).
    pub foreground_sharpness: f32,
    /// Top dominant `#RRGGBB` colors extracted strictly from non-chroma-key foreground pixels.
    pub foreground_dominant_colors: Vec<String>,
}

impl ChromaFrameAnalysis {
    /// Combined visual quality score for selecting the peak meme/action frame among candidates.
    /// Strongly penalizes near-empty green-screen frames and favors large, crisp foregrounds.
    pub fn peak_frame_score(&self) -> f32 {
        if self.kind.is_chroma_key() && self.foreground_ratio < 0.015 {
            return self.foreground_ratio * 0.05;
        }
        // Favor substantial foreground area (saturating gently around 60% coverage) combined with sharpness
        let area_factor = self.foreground_ratio.clamp(0.0, 0.75);
        let sharpness_boost = 0.5 + (self.foreground_sharpness / 40.0).clamp(0.0, 1.5);
        area_factor * sharpness_boost
    }
}

/// Converts 8-bit RGB into `(hue_deg [0, 360), saturation [0, 1], value [0, 1])`.
#[inline]
fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rf = r as f32 / 255.0;
    let gf = g as f32 / 255.0;
    let bf = b as f32 / 255.0;

    let max = rf.max(gf).max(bf);
    let min = rf.min(gf).min(bf);
    let delta = max - min;

    let v = max;
    let s = if max <= 1e-6 { 0.0 } else { delta / max };
    let h = if delta <= 1e-6 {
        0.0
    } else if (max - rf).abs() <= 1e-6 {
        60.0 * (((gf - bf) / delta).rem_euclid(6.0))
    } else if (max - gf).abs() <= 1e-6 {
        60.0 * (((bf - rf) / delta) + 2.0)
    } else {
        60.0 * (((rf - gf) / delta) + 4.0)
    };

    (h, s, v)
}

/// Returns `true` if the pixel belongs to a green-screen backdrop (including H.264-compressed greens).
#[inline]
fn is_green_screen_pixel(r: u8, g: u8, b: u8) -> bool {
    let g_dom = g as i32 - (r.max(b) as i32);
    if g_dom < 25 {
        return false;
    }
    let (h, s, v) = rgb_to_hsv(r, g, b);
    (75.0..=165.0).contains(&h) && s >= 0.35 && v >= 0.20
}

/// Returns `true` if the pixel belongs to a blue-screen backdrop.
#[inline]
fn is_blue_screen_pixel(r: u8, g: u8, b: u8) -> bool {
    let b_dom = b as i32 - (r.max(g) as i32);
    if b_dom < 35 {
        return false;
    }
    let (h, s, v) = rgb_to_hsv(r, g, b);
    (200.0..=260.0).contains(&h) && s >= 0.45 && v >= 0.20
}

#[inline]
fn is_chroma_pixel(kind: ChromaKeyKind, r: u8, g: u8, b: u8) -> bool {
    match kind {
        ChromaKeyKind::GreenScreen => is_green_screen_pixel(r, g, b),
        ChromaKeyKind::BlueScreen => is_blue_screen_pixel(r, g, b),
        ChromaKeyKind::None => false,
    }
}

/// Computes dominant `#RRGGBB` hex colors from an RGB slice (quantized to 16-level buckets).
fn quantize_dominant_colors(pixels: &[(u8, u8, u8)], top_k: usize) -> Vec<String> {
    if pixels.is_empty() {
        return Vec::new();
    }
    let mut buckets: HashMap<(u8, u8, u8), usize> = HashMap::new();
    for &(r, g, b) in pixels {
        let qr = (r & 0xF0) | 0x08;
        let qg = (g & 0xF0) | 0x08;
        let qb = (b & 0xF0) | 0x08;
        *buckets.entry((qr, qg, qb)).or_insert(0) += 1;
    }
    let mut ranked: Vec<((u8, u8, u8), usize)> = buckets.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(top_k)
        .map(|((r, g, b), _)| format!("#{r:02X}{g:02X}{b:02X}"))
        .collect()
}

/// Analyzes a frame for green-screen / blue-screen backdrop, foreground bounding box,
/// foreground sharpness, and foreground-only dominant colors.
///
/// Operates on a downsampled thumbnail (`<= 160px` long edge) so execution stays under ~1ms/frame.
pub fn analyze_frame_chroma(img: &DynamicImage) -> ChromaFrameAnalysis {
    let (orig_w, orig_h) = img.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return ChromaFrameAnalysis {
            kind: ChromaKeyKind::None,
            bg_ratio: 0.0,
            border_ratio: 0.0,
            foreground_ratio: 0.0,
            foreground_bbox: None,
            foreground_sharpness: 0.0,
            foreground_dominant_colors: Vec::new(),
        };
    }

    let thumb = if orig_w.max(orig_h) > 160 {
        img.resize(160, 160, FilterType::Triangle).to_rgb8()
    } else {
        img.to_rgb8()
    };
    let (w, h) = thumb.dimensions();
    let total = (w as usize * h as usize).max(1);

    let bx = (w / 10).max(1);
    let by = (h / 10).max(1);

    let mut green_total = 0usize;
    let mut green_border = 0usize;
    let mut blue_total = 0usize;
    let mut blue_border = 0usize;
    let mut border_total = 0usize;

    // Hue variance accumulator for blue-screen uniformity verification (avoids outdoor blue sky false positives)
    let mut blue_hue_sum = 0.0f64;
    let mut blue_hue_sq_sum = 0.0f64;

    for y in 0..h {
        let is_border_y = y < by || y >= h.saturating_sub(by);
        for x in 0..w {
            let is_border = is_border_y || x < bx || x >= w.saturating_sub(bx);
            if is_border {
                border_total += 1;
            }
            let Rgb([r, g, b]) = *thumb.get_pixel(x, y);
            if is_green_screen_pixel(r, g, b) {
                green_total += 1;
                if is_border {
                    green_border += 1;
                }
            } else if is_blue_screen_pixel(r, g, b) {
                blue_total += 1;
                if is_border {
                    blue_border += 1;
                }
                let (hue, _, _) = rgb_to_hsv(r, g, b);
                blue_hue_sum += hue as f64;
                blue_hue_sq_sum += (hue as f64) * (hue as f64);
            }
        }
    }

    let border_denom = border_total.max(1) as f32;
    let green_ratio = green_total as f32 / total as f32;
    let green_border_ratio = green_border as f32 / border_denom;

    let blue_ratio = blue_total as f32 / total as f32;
    let blue_border_ratio = blue_border as f32 / border_denom;
    let blue_hue_std = if blue_total > 1 {
        let mean = blue_hue_sum / blue_total as f64;
        let var = (blue_hue_sq_sum / blue_total as f64 - mean * mean).max(0.0);
        var.sqrt() as f32
    } else {
        99.0
    };

    let (kind, bg_ratio, border_ratio) =
        if (green_border_ratio >= 0.45 && green_ratio >= 0.25)
            || (green_ratio >= 0.45 && green_border_ratio >= 0.35)
        {
            (ChromaKeyKind::GreenScreen, green_ratio, green_border_ratio)
        } else if blue_border_ratio >= 0.60 && blue_ratio >= 0.35 && blue_hue_std <= 14.0 {
            (ChromaKeyKind::BlueScreen, blue_ratio, blue_border_ratio)
        } else {
            (ChromaKeyKind::None, 0.0, 0.0)
        };

    // Pass 2: collect foreground pixels, bounding box (noise-filtered), and gradient sharpness
    let mut row_fg = vec![0usize; h as usize];
    let mut col_fg = vec![0usize; w as usize];
    let mut fg_pixels: Vec<(u8, u8, u8)> = Vec::new();
    let mut grad_sum = 0.0f64;
    let mut grad_count = 0usize;

    let luma = |px: &Rgb<u8>| -> f32 {
        0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32
    };

    for y in 0..h {
        for x in 0..w {
            let px = thumb.get_pixel(x, y);
            let is_fg = !is_chroma_pixel(kind, px[0], px[1], px[2]);
            if !is_fg {
                continue;
            }
            row_fg[y as usize] += 1;
            col_fg[x as usize] += 1;
            fg_pixels.push((px[0], px[1], px[2]));

            if x + 1 < w && y + 1 < h {
                let c = luma(px);
                let dx = (luma(thumb.get_pixel(x + 1, y)) - c).abs();
                let dy = (luma(thumb.get_pixel(x, y + 1)) - c).abs();
                grad_sum += (dx + dy) as f64;
                grad_count += 1;
            }
        }
    }

    let foreground_ratio = fg_pixels.len() as f32 / total as f32;
    let foreground_sharpness = if grad_count > 0 {
        (grad_sum / grad_count as f64) as f32
    } else {
        0.0
    };

    // Noise-resistant bounding box: ignore single-pixel speckles along sparse edges
    let min_row_hits = ((w as f32) * 0.015).ceil().max(1.0) as usize;
    let min_col_hits = ((h as f32) * 0.015).ceil().max(1.0) as usize;

    let foreground_bbox = if fg_pixels.len() >= 8 {
        let y0 = row_fg
            .iter()
            .position(|&c| c >= min_row_hits)
            .or_else(|| row_fg.iter().position(|&c| c > 0));
        let y1 = row_fg
            .iter()
            .rposition(|&c| c >= min_row_hits)
            .or_else(|| row_fg.iter().rposition(|&c| c > 0));
        let x0 = col_fg
            .iter()
            .position(|&c| c >= min_col_hits)
            .or_else(|| col_fg.iter().position(|&c| c > 0));
        let x1 = col_fg
            .iter()
            .rposition(|&c| c >= min_col_hits)
            .or_else(|| col_fg.iter().rposition(|&c| c > 0));

        match (x0, y0, x1, y1) {
            (Some(lx), Some(ty), Some(rx), Some(by_)) if rx >= lx && by_ >= ty => {
                Some(NormalizedBBox {
                    x0: lx as f32 / w as f32,
                    y0: ty as f32 / h as f32,
                    x1: (rx + 1) as f32 / w as f32,
                    y1: (by_ + 1) as f32 / h as f32,
                })
            }
            _ => None,
        }
    } else {
        None
    };

    let foreground_dominant_colors = quantize_dominant_colors(&fg_pixels, 5);

    ChromaFrameAnalysis {
        kind,
        bg_ratio,
        border_ratio,
        foreground_ratio,
        foreground_bbox,
        foreground_sharpness,
        foreground_dominant_colors,
    }
}

/// Prepares an image optimized for SigLIP 2 semantic embedding when the frame is a green/blue screen:
///
/// 1. Tightly crops around the detected foreground bounding box (+12% padding) so small meme subjects
///    fill the encoder's receptive field instead of being dwarfed by empty green backdrop.
/// 2. Neutralizes chroma-key background pixels to mid-gray (`#808080`) and softly suppresses green/blue
///    edge spill so SigLIP 2 focuses on the subject's semantics rather than clustering all green screens
///    together.
///
/// Returns `None` if the frame is not a chroma-key frame or has no usable foreground.
pub fn prepare_chroma_embedding_image(img: &DynamicImage) -> Option<(DynamicImage, ChromaFrameAnalysis)> {
    let analysis = analyze_frame_chroma(img);
    if !analysis.kind.is_chroma_key() || analysis.foreground_ratio < 0.015 {
        return None;
    }
    let bbox = analysis.foreground_bbox?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }

    let bw = (bbox.x1 - bbox.x0).max(0.05);
    let bh = (bbox.y1 - bbox.y0).max(0.05);
    let pad_x = bw * 0.12;
    let pad_y = bh * 0.12;

    let x0 = ((bbox.x0 - pad_x).clamp(0.0, 1.0) * w as f32).floor() as u32;
    let y0 = ((bbox.y0 - pad_y).clamp(0.0, 1.0) * h as f32).floor() as u32;
    let x1 = ((bbox.x1 + pad_x).clamp(0.0, 1.0) * w as f32).ceil() as u32;
    let y1 = ((bbox.y1 + pad_y).clamp(0.0, 1.0) * h as f32).ceil() as u32;

    let cw = x1.saturating_sub(x0).max(1).min(w.saturating_sub(x0));
    let ch = y1.saturating_sub(y0).max(1).min(h.saturating_sub(y0));
    if cw < 8 || ch < 8 {
        return None;
    }

    let cropped_raw = img.crop_imm(x0, y0, cw, ch);
    // SigLIP 2 NaFlex consumes <= 256 16x16 patches; capping the cropped embedding proxy at
    // 512px on the long edge avoids multi-second 4K PNG re-encoding with zero semantic loss.
    let cropped = if cw.max(ch) > 512 {
        cropped_raw.resize(512, 512, FilterType::Triangle).to_rgb8()
    } else {
        cropped_raw.to_rgb8()
    };
    let (out_w, out_h) = cropped.dimensions();
    let mut out = RgbImage::new(out_w, out_h);
    const NEUTRAL_BG: Rgb<u8> = Rgb([128, 128, 128]);

    for (x, y, px) in cropped.enumerate_pixels() {
        let Rgb([r, g, b]) = *px;
        if is_chroma_pixel(analysis.kind, r, g, b) {
            out.put_pixel(x, y, NEUTRAL_BG);
        } else {
            // Mild despill on foreground border pixels so neon green/blue halo doesn't bias embedding
            let despilled = match analysis.kind {
                ChromaKeyKind::GreenScreen => {
                    let cap = r.max(b).saturating_add(18);
                    Rgb([r, g.min(cap), b])
                }
                ChromaKeyKind::BlueScreen => {
                    let cap = r.max(g).saturating_add(18);
                    Rgb([r, g, b.min(cap)])
                }
                ChromaKeyKind::None => *px,
            };
            out.put_pixel(x, y, despilled);
        }
    }

    Some((DynamicImage::ImageRgb8(out), analysis))
}

/// Aggregated chroma-key and foreground summary across all keyframe shots of a video asset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoChromaSummary {
    pub kind: ChromaKeyKind,
    pub best_shot_index: usize,
    pub max_foreground_ratio: f32,
    pub avg_bg_ratio: f32,
    pub dominant_colors: Vec<String>,
}

/// Analyzes a video's extracted shot proxy PNG files and summarizes chroma-key backdrop type,
/// best peak-foreground shot index (for gallery thumbnails), and foreground-only dominant colors.
pub fn analyze_video_shots_chroma(proxy_paths: &[Option<&str>]) -> Option<VideoChromaSummary> {
    let mut green_votes = 0usize;
    let mut blue_votes = 0usize;
    let mut best_shot_index = 0usize;
    let mut best_score = -1.0f32;
    let mut max_fg = 0.0f32;
    let mut bg_sum = 0.0f32;
    let mut chroma_count = 0usize;
    let mut best_colors: Vec<String> = Vec::new();
    let mut analyzed_any = false;

    for (idx, maybe_path) in proxy_paths.iter().enumerate() {
        let Some(p) = maybe_path else {
            continue;
        };
        let Ok(img) = image::open(p) else {
            continue;
        };
        analyzed_any = true;
        let analysis = analyze_frame_chroma(&img);
        match analysis.kind {
            ChromaKeyKind::GreenScreen => {
                green_votes += 1;
                bg_sum += analysis.bg_ratio;
                chroma_count += 1;
            }
            ChromaKeyKind::BlueScreen => {
                blue_votes += 1;
                bg_sum += analysis.bg_ratio;
                chroma_count += 1;
            }
            ChromaKeyKind::None => {}
        }
        if analysis.foreground_ratio > max_fg {
            max_fg = analysis.foreground_ratio;
        }
        let score = analysis.peak_frame_score();
        if score > best_score {
            best_score = score;
            best_shot_index = idx;
            if !analysis.foreground_dominant_colors.is_empty() {
                best_colors = analysis.foreground_dominant_colors;
            }
        }
    }

    if !analyzed_any {
        return None;
    }

    let kind = if green_votes > 0 && green_votes >= blue_votes {
        ChromaKeyKind::GreenScreen
    } else if blue_votes > 0 {
        ChromaKeyKind::BlueScreen
    } else {
        ChromaKeyKind::None
    };

    let avg_bg_ratio = if chroma_count > 0 {
        bg_sum / chroma_count as f32
    } else {
        0.0
    };

    Some(VideoChromaSummary {
        kind,
        best_shot_index,
        max_foreground_ratio: max_fg,
        avg_bg_ratio,
        dominant_colors: best_colors,
    })
}

/// Convenience helper that accepts encoded image bytes (PNG/JPEG/WebP), runs chroma-key crop &
/// neutralization if applicable, and returns either neutralized PNG bytes or the original bytes unchanged.
pub fn prepare_chroma_embedding_bytes(raw_bytes: &[u8]) -> (Vec<u8>, bool) {
    let Ok(img) = image::load_from_memory(raw_bytes) else {
        return (raw_bytes.to_vec(), false);
    };
    let Some((processed, _)) = prepare_chroma_embedding_image(&img) else {
        return (raw_bytes.to_vec(), false);
    };
    let mut buf = Cursor::new(Vec::new());
    if processed.write_to(&mut buf, ImageFormat::Png).is_ok() {
        (buf.into_inner(), true)
    } else {
        (raw_bytes.to_vec(), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_green_screen_with_red_subject(subject_size: u32) -> DynamicImage {
        let mut img = RgbImage::from_pixel(160, 120, Rgb([0, 220, 30]));
        if subject_size > 0 {
            let x0 = (160 - subject_size) / 2;
            let y0 = (120 - subject_size) / 2;
            for y in y0..(y0 + subject_size) {
                for x in x0..(x0 + subject_size) {
                    // Striped red/yellow pattern for non-zero sharpness
                    let px = if (x + y) % 2 == 0 {
                        Rgb([230, 35, 25])
                    } else {
                        Rgb([245, 200, 30])
                    };
                    img.put_pixel(x, y, px);
                }
            }
        }
        DynamicImage::ImageRgb8(img)
    }

    #[test]
    fn detects_green_screen_extracts_foreground_colors_and_neutralizes_for_embedding() {
        let img = make_green_screen_with_red_subject(40);
        let analysis = analyze_frame_chroma(&img);

        assert_eq!(analysis.kind, ChromaKeyKind::GreenScreen);
        assert!(analysis.border_ratio > 0.95);
        assert!(analysis.bg_ratio > 0.85);
        assert!(analysis.foreground_ratio > 0.06 && analysis.foreground_ratio < 0.12);
        assert!(analysis.foreground_sharpness > 20.0);

        let bbox = analysis.foreground_bbox.expect("expected foreground bbox");
        assert!(bbox.x0 > 0.30 && bbox.x1 < 0.70);
        assert!(bbox.y0 > 0.25 && bbox.y1 < 0.75);

        // Dominant colors must come from the red/yellow subject, NOT green screen!
        assert!(!analysis.foreground_dominant_colors.is_empty());
        assert!(
            analysis
                .foreground_dominant_colors
                .iter()
                .all(|hex| !hex.starts_with("#08D") && !hex.starts_with("#08E")),
            "green backdrop leaked into foreground dominant colors: {:?}",
            analysis.foreground_dominant_colors
        );

        // Prepared embedding image should be tightly cropped around the subject & neutralize green to gray
        let (embedded_img, _) = prepare_chroma_embedding_image(&img).unwrap();
        let (ew, eh) = embedded_img.dimensions();
        assert!(ew < 80 && eh < 80, "expected tight crop, got {ew}x{eh}");
        let corner = embedded_img.to_rgb8().get_pixel(0, 0).0;
        assert_eq!(corner, [128, 128, 128]);
    }

    #[test]
    fn peak_score_ranks_action_frame_above_empty_green_screen() {
        let empty = analyze_frame_chroma(&make_green_screen_with_red_subject(0));
        let peak = analyze_frame_chroma(&make_green_screen_with_red_subject(50));

        assert_eq!(empty.kind, ChromaKeyKind::GreenScreen);
        assert_eq!(peak.kind, ChromaKeyKind::GreenScreen);
        assert!(
            peak.peak_frame_score() > empty.peak_frame_score() * 10.0,
            "peak={} should far exceed empty={}",
            peak.peak_frame_score(),
            empty.peak_frame_score()
        );
    }

    #[test]
    fn does_not_false_positive_on_natural_outdoor_scene() {
        // Blue sky on top half + muted olive/brown ground on bottom half
        let mut img = RgbImage::new(160, 120);
        for y in 0..120 {
            for x in 0..160 {
                if y < 60 {
                    // Varied sky blue gradient (top half only, not bottom border)
                    img.put_pixel(x, y, Rgb([110, 175, 235]));
                } else {
                    // Muted natural grass/earth
                    img.put_pixel(x, y, Rgb([95, 115, 70]));
                }
            }
        }
        let analysis = analyze_frame_chroma(&DynamicImage::ImageRgb8(img));
        assert_eq!(analysis.kind, ChromaKeyKind::None);
    }
}
