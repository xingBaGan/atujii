use image::imageops::FilterType;

use crate::embedding::AiError;

/// L2-normalizes an embedding vector in place so cosine similarity equals dot product.
pub fn l2_normalize(vec: &mut [f32]) -> Result<(), AiError> {
    let norm_sq: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Err(AiError::Inference(
            "model produced zero or non-finite embedding vector".into(),
        ));
    }
    for v in vec.iter_mut() {
        *v = (*v as f64 / norm) as f32;
    }
    Ok(())
}

/// Standard fixed-resolution SigLIP 2 image preprocessing: RGB -> `[1, 3, H, W]` normalized to `[-1, 1]`.
pub fn preprocess_image_nchw(
    image_bytes: &[u8],
    target_height: u32,
    target_width: u32,
) -> Result<Vec<f32>, AiError> {
    let img = image::load_from_memory(image_bytes)
        .map_err(|e| AiError::Preprocess(format!("failed to decode image bytes: {e}")))?;
    let rgb = img
        .resize_exact(target_width, target_height, FilterType::Lanczos3)
        .to_rgb8();

    let hw = (target_height * target_width) as usize;
    let mut tensor = vec![0.0_f32; 3 * hw];
    for y in 0..target_height {
        for x in 0..target_width {
            let px = rgb.get_pixel(x, y);
            let idx = (y * target_width + x) as usize;
            // SigLIP normalization: mean = 0.5, std = 0.5 => (v/255 - 0.5) / 0.5
            tensor[idx] = (px[0] as f32 / 255.0 - 0.5) / 0.5;
            tensor[hw + idx] = (px[1] as f32 / 255.0 - 0.5) / 0.5;
            tensor[2 * hw + idx] = (px[2] as f32 / 255.0 - 0.5) / 0.5;
        }
    }
    Ok(tensor)
}

/// Aspect-ratio-preserving SigLIP 2 NaFlex patch batch (`[1, max_num_patches, patch_size*patch_size*3]`).
#[derive(Debug, Clone)]
pub struct NaFlexImageBatch {
    pub pixel_values: Vec<f32>,
    pub pixel_attention_mask: Vec<i64>,
    pub spatial_shapes: [i64; 2],
    pub max_num_patches: usize,
    pub patch_dim: usize,
}

/// Selects an integer patch grid `(grid_h, grid_w)` with `grid_h * grid_w <= max_num_patches`
/// that best preserves the original image's aspect ratio (crucial for `9:16` vertical & `16:9` wide video frames).
fn choose_naflex_patch_grid(width: u32, height: u32, max_num_patches: usize) -> (usize, usize) {
    let target_ar = (width.max(1) as f64) / (height.max(1) as f64);
    let max_p = max_num_patches.max(1);

    let mut best = (1usize, 1usize);
    let mut best_score = f64::INFINITY;

    for gh in 1..=max_p {
        let max_gw = max_p / gh;
        if max_gw == 0 {
            break;
        }
        // Ideal gw for this gh
        let ideal_gw = (gh as f64 * target_ar).round().clamp(1.0, max_gw as f64) as usize;
        for gw in [ideal_gw.saturating_sub(1).max(1), ideal_gw, (ideal_gw + 1).min(max_gw)] {
            let ar = gw as f64 / gh as f64;
            let ar_err = (ar / target_ar).ln().abs();
            // Slightly prefer utilizing more of the patch budget when aspect ratios tie
            let util_penalty = 0.08 * (1.0 - (gh * gw) as f64 / max_p as f64);
            let score = ar_err + util_penalty;
            if score < best_score {
                best_score = score;
                best = (gh, gw);
            }
        }
    }
    best
}

/// Preprocesses arbitrary aspect-ratio images into SigLIP 2 NaFlex patchified tensors.
pub fn preprocess_image_naflex(
    image_bytes: &[u8],
    patch_size: usize,
    max_num_patches: usize,
) -> Result<NaFlexImageBatch, AiError> {
    let img = image::load_from_memory(image_bytes)
        .map_err(|e| AiError::Preprocess(format!("failed to decode image bytes: {e}")))?;

    let (grid_h, grid_w) = choose_naflex_patch_grid(img.width(), img.height(), max_num_patches);
    let target_w = (grid_w * patch_size) as u32;
    let target_h = (grid_h * patch_size) as u32;

    let rgb = img
        .resize_exact(target_w, target_h, FilterType::Lanczos3)
        .to_rgb8();

    let patch_dim = patch_size * patch_size * 3;
    let num_valid = grid_h * grid_w;
    let mut pixel_values = vec![0.0_f32; max_num_patches * patch_dim];
    let mut pixel_attention_mask = vec![0_i64; max_num_patches];

    let mut patch_idx = 0usize;
    for py in 0..grid_h {
        for px in 0..grid_w {
            pixel_attention_mask[patch_idx] = 1;
            let base = patch_idx * patch_dim;
            let mut offset = 0usize;
            for dy in 0..patch_size {
                for dx in 0..patch_size {
                    let x = (px * patch_size + dx) as u32;
                    let y = (py * patch_size + dy) as u32;
                    let p = rgb.get_pixel(x, y);
                    pixel_values[base + offset] = (p[0] as f32 / 255.0 - 0.5) / 0.5;
                    pixel_values[base + offset + 1] = (p[1] as f32 / 255.0 - 0.5) / 0.5;
                    pixel_values[base + offset + 2] = (p[2] as f32 / 255.0 - 0.5) / 0.5;
                    offset += 3;
                }
            }
            patch_idx += 1;
        }
    }
    debug_assert_eq!(patch_idx, num_valid);

    Ok(NaFlexImageBatch {
        pixel_values,
        pixel_attention_mask,
        spatial_shapes: [grid_h as i64, grid_w as i64],
        max_num_patches,
        patch_dim,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{DynamicImage, ImageFormat, RgbImage};
    use std::io::Cursor;

    fn encode_png(w: u32, h: u32) -> Vec<u8> {
        let img = DynamicImage::ImageRgb8(RgbImage::new(w, h));
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        buf.into_inner()
    }

    #[test]
    fn naflex_preserves_16_9_and_9_16_aspect_ratios() {
        let wide_png = encode_png(192, 108);
        let wide = preprocess_image_naflex(&wide_png, 16, 256).unwrap();
        let [gh_w, gw_w] = wide.spatial_shapes;
        assert!(gw_w > gh_w, "16:9 image must have wider patch grid: {gh_w}x{gw_w}");
        assert!((gh_w * gw_w) as usize <= 256);
        assert_eq!(wide.pixel_values.len(), 256 * 16 * 16 * 3);

        let tall_png = encode_png(108, 192);
        let tall = preprocess_image_naflex(&tall_png, 16, 256).unwrap();
        let [gh_t, gw_t] = tall.spatial_shapes;
        assert!(gh_t > gw_t, "9:16 image must have taller patch grid: {gh_t}x{gw_t}");
        assert_eq!(tall.pixel_attention_mask.iter().filter(|&&m| m == 1).count(), (gh_t * gw_t) as usize);
    }

    #[test]
    fn nchw_preprocess_outputs_expected_shape_and_range() {
        let png = encode_png(32, 32);
        let tensor = preprocess_image_nchw(&png, 224, 224).unwrap();
        assert_eq!(tensor.len(), 3 * 224 * 224);
        // All-black image normalizes to -1.0
        assert!((tensor[0] - (-1.0)).abs() < 1e-5);
    }
}
