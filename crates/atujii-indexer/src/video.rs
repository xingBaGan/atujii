use std::path::{Path, PathBuf};
use std::process::Stdio;

use async_trait::async_trait;
use atujii_proto::{VideoShot, new_uuid_v7};
use image::{GenericImage, Rgba, RgbaImage, imageops::FilterType};
use serde::Deserialize;
use tokio::process::Command;

use crate::bitmap_font::{draw_label_banner, format_timestamp_ms};
use crate::chroma_key::analyze_frame_chroma;
use crate::image_meta::{compute_dhash, hamming_distance};
use crate::pipeline::{IndexerError, VideoPipeline, VideoProbeInfo};
use crate::tools::DiscoveredTools;

/// FFmpeg + FFprobe implementation of `VideoPipeline`.
#[derive(Debug, Clone)]
pub struct FfmpegVideoPipeline {
    ffmpeg_path: Option<PathBuf>,
    ffprobe_path: Option<PathBuf>,
    /// Scene cut detection sensitivity (`gt(scene, threshold)`), default `0.35`.
    pub scene_threshold: f32,
    /// Minimum shot length in milliseconds to avoid micro-flash splits.
    pub min_shot_ms: i64,
    /// Maximum single shot length before subdividing for adaptive keyframes.
    pub max_shot_ms: i64,
}

impl FfmpegVideoPipeline {
    pub fn from_tools(tools: &DiscoveredTools) -> Self {
        Self {
            ffmpeg_path: tools.ffmpeg.clone(),
            ffprobe_path: tools.ffprobe.clone(),
            scene_threshold: 0.35,
            min_shot_ms: 500,
            max_shot_ms: 15_000,
        }
    }

    fn require_ffmpeg(&self) -> Result<&Path, IndexerError> {
        self.ffmpeg_path
            .as_deref()
            .ok_or(IndexerError::MissingTool("ffmpeg"))
    }

    fn require_ffprobe(&self) -> Result<&Path, IndexerError> {
        self.ffprobe_path
            .as_deref()
            .ok_or(IndexerError::MissingTool("ffprobe"))
    }

    async fn extract_frame_internal(
        &self,
        video_path: &Path,
        timestamp_ms: i64,
        output_path: &Path,
        max_width: Option<u32>,
    ) -> Result<(), IndexerError> {
        let ffmpeg = self.require_ffmpeg()?;
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let build_args = |seek_flag: &str, seek_val: String| -> Vec<String> {
            let mut args = vec![
                "-hide_banner".into(),
                "-y".into(),
                seek_flag.into(),
                seek_val,
                "-i".into(),
                video_path.to_string_lossy().into_owned(),
            ];
            if let Some(w) = max_width {
                args.push("-vf".into());
                args.push(format!("scale='min(iw,{w})':-2:flags=lanczos"));
            }
            args.extend([
                "-frames:v".into(),
                "1".into(),
                "-q:v".into(),
                "1".into(),
                output_path.to_string_lossy().into_owned(),
            ]);
            args
        };

        let sec = format!("{:.3}", timestamp_ms.max(0) as f64 / 1000.0);
        let _ = std::fs::remove_file(output_path);
        run_command_checked("ffmpeg", ffmpeg, &build_args("-ss", sec)).await?;

        // When seeking right at or past EOF (e.g. `ts == duration_ms`), FFmpeg exits 0 without
        // writing any frame file. Fall back cleanly to the last decodable frame before EOF.
        if !output_path.is_file() {
            let _ = run_command_checked("ffmpeg", ffmpeg, &build_args("-sseof", "-0.150".into()))
                .await;
        }
        if !output_path.is_file() {
            run_command_checked("ffmpeg", ffmpeg, &build_args("-ss", "0.000".into())).await?;
        }
        if !output_path.is_file() {
            return Err(IndexerError::InvalidInput(format!(
                "ffmpeg produced no video frame at {}ms for '{}'",
                timestamp_ms,
                video_path.display()
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    format: Option<FfprobeFormat>,
}

#[derive(Debug, Deserialize)]
struct FfprobeStream {
    codec_type: Option<String>,
    codec_name: Option<String>,
    width: Option<i32>,
    height: Option<i32>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
    duration: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

fn parse_rational_fps(raw: Option<&str>) -> Option<f64> {
    let s = raw?.trim();
    if let Some((num_s, den_s)) = s.split_once('/') {
        let num: f64 = num_s.parse().ok()?;
        let den: f64 = den_s.parse().ok()?;
        if den > 0.0 && num > 0.0 {
            return Some(num / den);
        }
        None
    } else {
        let v: f64 = s.parse().ok()?;
        (v > 0.0).then_some(v)
    }
}

/// Parses `"4x3"` -> `(4, 3)` safely (clamped to `1..=5` per axis).
pub fn parse_grid_spec(grid: &str) -> Result<(u32, u32), IndexerError> {
    let lower = grid.trim().to_ascii_lowercase();
    let (c_str, r_str) = lower
        .split_once('x')
        .ok_or_else(|| IndexerError::InvalidInput(format!("invalid grid '{grid}', expected WxH like '4x3'")))?;
    let cols: u32 = c_str
        .parse()
        .map_err(|_| IndexerError::InvalidInput(format!("invalid grid columns in '{grid}'")))?;
    let rows: u32 = r_str
        .parse()
        .map_err(|_| IndexerError::InvalidInput(format!("invalid grid rows in '{grid}'")))?;
    if cols == 0 || rows == 0 || cols > 6 || rows > 6 {
        return Err(IndexerError::InvalidInput(format!(
            "grid '{grid}' out of supported bounds (1x1..6x6)"
        )));
    }
    Ok((cols, rows))
}

/// Extracts `pts_time:<seconds>` timestamps (in milliseconds) from FFmpeg `showinfo` stderr output.
pub fn parse_showinfo_pts_ms(stderr: &str) -> Vec<i64> {
    let mut times = Vec::new();
    for line in stderr.lines() {
        if let Some(pos) = line.find("pts_time:") {
            let after = &line[pos + "pts_time:".len()..];
            let token = after.split_whitespace().next().unwrap_or_default();
            if let Ok(sec) = token.parse::<f64>()
                && sec.is_finite()
                && sec >= 0.0
            {
                times.push((sec * 1000.0).round() as i64);
            }
        }
    }
    times.sort_unstable();
    times.dedup();
    times
}

/// Builds clean `[start_ms, end_ms]` shot intervals from raw scene cut timestamps.
fn build_shot_intervals(
    duration_ms: i64,
    cut_points_ms: &[i64],
    min_shot_ms: i64,
    max_shot_ms: i64,
) -> Vec<(i64, i64)> {
    let total = duration_ms.max(1);
    let mut boundaries = vec![0i64];

    for &cut in cut_points_ms {
        if cut > *boundaries.last().unwrap() + min_shot_ms && cut + min_shot_ms < total {
            boundaries.push(cut);
        }
    }
    boundaries.push(total);

    // Subdivide very long continuous shots so adaptive keyframe retrieval stays fine-grained
    let mut intervals = Vec::new();
    for win in boundaries.windows(2) {
        let mut s = win[0];
        let e = win[1];
        while e - s > max_shot_ms {
            let next = s + max_shot_ms;
            intervals.push((s, next));
            s = next;
        }
        if e > s {
            intervals.push((s, e));
        }
    }

    if intervals.is_empty() {
        intervals.push((0, total));
    }
    intervals
}

async fn run_command_checked(
    tool_name: &'static str,
    exe: &Path,
    args: &[String],
) -> Result<std::process::Output, IndexerError> {
    let output = Command::new(exe)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await?;

    if !output.status.success() {
        return Err(IndexerError::CommandFailed {
            tool: tool_name,
            code: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    Ok(output)
}

#[async_trait]
impl VideoPipeline for FfmpegVideoPipeline {
    async fn probe(&self, video_path: &Path) -> Result<VideoProbeInfo, IndexerError> {
        let ffprobe = self.require_ffprobe()?;
        let args = vec![
            "-v".into(),
            "quiet".into(),
            "-print_format".into(),
            "json".into(),
            "-show_format".into(),
            "-show_streams".into(),
            video_path.to_string_lossy().into_owned(),
        ];

        let out = run_command_checked("ffprobe", ffprobe, &args).await?;
        let parsed: FfprobeOutput = serde_json::from_slice(&out.stdout)
            .map_err(|e| IndexerError::Parse(format!("ffprobe JSON decode failed: {e}")))?;

        let video_stream = parsed
            .streams
            .iter()
            .find(|s| s.codec_type.as_deref() == Some("video"));
        let has_audio = parsed
            .streams
            .iter()
            .any(|s| s.codec_type.as_deref() == Some("audio"));

        let duration_sec = parsed
            .format
            .as_ref()
            .and_then(|f| f.duration.as_deref())
            .or_else(|| video_stream.and_then(|s| s.duration.as_deref()))
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|d| d.is_finite() && *d >= 0.0);

        let width = video_stream.and_then(|s| s.width);
        let height = video_stream.and_then(|s| s.height);
        let aspect_ratio = match (width, height) {
            (Some(w), Some(h)) if h > 0 => Some(w as f64 / h as f64),
            _ => None,
        };
        let fps = video_stream.and_then(|s| {
            parse_rational_fps(s.avg_frame_rate.as_deref())
                .or_else(|| parse_rational_fps(s.r_frame_rate.as_deref()))
        });

        Ok(VideoProbeInfo {
            width,
            height,
            aspect_ratio,
            duration_ms: duration_sec.map(|d| (d * 1000.0).round() as i64),
            fps,
            codec: video_stream.and_then(|s| s.codec_name.clone()),
            has_audio,
        })
    }

    async fn detect_shots(
        &self,
        video_path: &Path,
        asset_id: &str,
        proxy_dir: &Path,
    ) -> Result<Vec<VideoShot>, IndexerError> {
        let ffmpeg = self.require_ffmpeg()?;
        let info = self.probe(video_path).await?;
        let duration_ms = info.duration_ms.unwrap_or(1_000).max(1);

        // Downsample to 4fps @ <=320px before scene-cut diffing: ~380x fewer pixels on 4K@60fps
        // clips while preserving shot cut timestamps accurately.
        let vf = format!(
            "fps=4,scale='min(iw,320)':-2,select='gt(scene,{:.2})',showinfo",
            self.scene_threshold
        );
        let args = vec![
            "-hide_banner".into(),
            "-i".into(),
            video_path.to_string_lossy().into_owned(),
            "-vf".into(),
            vf,
            "-an".into(),
            "-f".into(),
            "null".into(),
            "-".into(),
        ];

        let out = run_command_checked("ffmpeg", ffmpeg, &args).await?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let cuts = parse_showinfo_pts_ms(&stderr);
        let intervals = build_shot_intervals(duration_ms, &cuts, self.min_shot_ms, self.max_shot_ms);

        let asset_proxy_dir = proxy_dir.join(asset_id);
        std::fs::create_dir_all(&asset_proxy_dir)?;

        // Special path for short single-shot chroma-key (e.g., green-screen meme) clips:
        // Meme green-screen videos rarely trigger FFmpeg's `scene > 0.35` cut detector because
        // the backdrop stays flat green, so taking only the 50% midpoint can land on empty green
        // or miss the action peak. Sample 5 timestamps, skip empty green frames, and keep up to
        // 3 visually distinct peak action keyframes in chronological order.
        // Shot keyframe proxies are capped at 768px wide (plenty for UI thumbnails, SigLIP 2
        // NaFlex, and VLM, while avoiding 10-15MB 4K PNG encode/decode overhead on every shot).
        const SHOT_PROXY_MAX_WIDTH: Option<u32> = Some(768);

        if intervals.len() == 1 && (1_200..=20_000).contains(&duration_ms) {
            let mid_ms = duration_ms / 2;
            let probe_file = asset_proxy_dir.join("shot_probe_mid.png");
            self.extract_frame_internal(video_path, mid_ms, &probe_file, SHOT_PROXY_MAX_WIDTH)
                .await?;

            let mid_analysis = image::open(&probe_file)
                .ok()
                .map(|img| (compute_dhash(&img), analyze_frame_chroma(&img)));

            if let Some((mid_hash, mid_chroma)) = mid_analysis
                && mid_chroma.kind.is_chroma_key()
            {
                struct Candidate {
                    ts_ms: i64,
                    path: PathBuf,
                    dhash: u64,
                    score: f32,
                    fg_ratio: f32,
                }

                let mut candidates = vec![Candidate {
                    ts_ms: mid_ms,
                    path: probe_file,
                    dhash: mid_hash,
                    score: mid_chroma.peak_frame_score(),
                    fg_ratio: mid_chroma.foreground_ratio,
                }];

                for (k, frac) in [0.15_f64, 0.32, 0.68, 0.85].into_iter().enumerate() {
                    let ts_ms = ((duration_ms as f64) * frac).round() as i64;
                    let cand_path = asset_proxy_dir.join(format!("shot_probe_{k}.png"));
                    if self
                        .extract_frame_internal(video_path, ts_ms, &cand_path, SHOT_PROXY_MAX_WIDTH)
                        .await
                        .is_ok()
                        && let Ok(img) = image::open(&cand_path)
                    {
                        let chroma = analyze_frame_chroma(&img);
                        candidates.push(Candidate {
                            ts_ms,
                            path: cand_path,
                            dhash: compute_dhash(&img),
                            score: chroma.peak_frame_score(),
                            fg_ratio: chroma.foreground_ratio,
                        });
                    }
                }

                // Prefer non-empty foreground candidates if any exist
                let has_non_empty = candidates.iter().any(|c| c.fg_ratio >= 0.015);
                let mut ranked_indices: Vec<usize> = (0..candidates.len())
                    .filter(|&i| !has_non_empty || candidates[i].fg_ratio >= 0.015)
                    .collect();
                ranked_indices.sort_by(|&a, &b| {
                    candidates[b]
                        .score
                        .partial_cmp(&candidates[a].score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });

                // Greedily pick up to 3 visually distinct peak frames (dHash distance > 4)
                let mut picked_indices: Vec<usize> = Vec::new();
                for idx in ranked_indices {
                    if picked_indices.len() >= 3 {
                        break;
                    }
                    let distinct = picked_indices
                        .iter()
                        .all(|&p| hamming_distance(candidates[p].dhash, candidates[idx].dhash) > 4);
                    if distinct {
                        picked_indices.push(idx);
                    }
                }
                if picked_indices.is_empty() {
                    picked_indices.push(0);
                }

                // Order picked keyframes chronologically so timeline UI stays monotonic
                picked_indices.sort_by_key(|&i| candidates[i].ts_ms);

                let mut shots = Vec::with_capacity(picked_indices.len());
                let count = picked_indices.len();
                for (shot_idx, &cand_idx) in picked_indices.iter().enumerate() {
                    let start_ms = if shot_idx == 0 {
                        0
                    } else {
                        (candidates[picked_indices[shot_idx - 1]].ts_ms + candidates[cand_idx].ts_ms)
                            / 2
                    };
                    let end_ms = if shot_idx + 1 == count {
                        duration_ms
                    } else {
                        (candidates[cand_idx].ts_ms + candidates[picked_indices[shot_idx + 1]].ts_ms)
                            / 2
                    };
                    let final_proxy = asset_proxy_dir.join(format!("shot_{shot_idx:04}.png"));
                    std::fs::rename(&candidates[cand_idx].path, &final_proxy)?;

                    shots.push(VideoShot {
                        id: new_uuid_v7(),
                        asset_id: asset_id.to_string(),
                        shot_index: shot_idx as i32,
                        start_ms,
                        end_ms: end_ms.max(start_ms + 1),
                        keyframe_ms: candidates[cand_idx].ts_ms,
                        keyframe_proxy_path: Some(
                            final_proxy.to_string_lossy().replace('\\', "/"),
                        ),
                        caption: None,
                        camera_motion: None,
                        shot_type: None,
                        transcript: None,
                    });
                }

                // Clean up unselected probe PNGs
                for (i, cand) in candidates.iter().enumerate() {
                    if !picked_indices.contains(&i) {
                        let _ = std::fs::remove_file(&cand.path);
                    }
                }

                return Ok(shots);
            } else {
                // Non-chroma-key single-shot clip: reuse the already-extracted midpoint frame directly
                let final_proxy = asset_proxy_dir.join("shot_0000.png");
                std::fs::rename(&probe_file, &final_proxy)?;
                return Ok(vec![VideoShot {
                    id: new_uuid_v7(),
                    asset_id: asset_id.to_string(),
                    shot_index: 0,
                    start_ms: 0,
                    end_ms: duration_ms,
                    keyframe_ms: mid_ms,
                    keyframe_proxy_path: Some(final_proxy.to_string_lossy().replace('\\', "/")),
                    caption: None,
                    camera_motion: None,
                    shot_type: None,
                    transcript: None,
                }]);
            }
        }

        let mut shots = Vec::with_capacity(intervals.len());
        let mut prev_dhash: Option<u64> = None;

        for (idx, (start_ms, end_ms)) in intervals.into_iter().enumerate() {
            let mut keyframe_ms = start_ms + (end_ms - start_ms) / 2;
            let proxy_file = asset_proxy_dir.join(format!("shot_{idx:04}.png"));

            self.extract_frame_internal(video_path, keyframe_ms, &proxy_file, SHOT_PROXY_MAX_WIDTH)
                .await?;

            // For chroma-key shots whose midpoint landed on near-empty green/blue screen,
            // probe 25% and 75% to pick a stronger foreground frame.
            if end_ms - start_ms >= 1_000
                && let Ok(mid_img) = image::open(&proxy_file)
            {
                let mid_chroma = analyze_frame_chroma(&mid_img);
                if mid_chroma.kind.is_chroma_key() && mid_chroma.foreground_ratio < 0.08 {
                    let mut best_score = mid_chroma.peak_frame_score();
                    for frac in [0.25_f64, 0.75] {
                        let cand_ms = start_ms + (((end_ms - start_ms) as f64) * frac).round() as i64;
                        let cand_file = asset_proxy_dir.join(format!("shot_{idx:04}_cand.png"));
                        if self
                            .extract_frame_internal(
                                video_path,
                                cand_ms,
                                &cand_file,
                                SHOT_PROXY_MAX_WIDTH,
                            )
                            .await
                            .is_ok()
                        {
                            if let Ok(cand_img) = image::open(&cand_file) {
                                let score = analyze_frame_chroma(&cand_img).peak_frame_score();
                                if score > best_score {
                                    best_score = score;
                                    keyframe_ms = cand_ms;
                                    let _ = std::fs::rename(&cand_file, &proxy_file);
                                    continue;
                                }
                            }
                            let _ = std::fs::remove_file(&cand_file);
                        }
                    }
                }
            }

            // dHash deduplication: if consecutive sub-shots are visually identical (distance <= 3)
            // and this isn't the first shot, extend the previous shot's end_ms instead of duplicating!
            if let Ok(img) = image::open(&proxy_file) {
                let hash = compute_dhash(&img);
                if let Some(prev) = prev_dhash
                    && hamming_distance(prev, hash) <= 3
                    && let Some(last_shot) = shots.last_mut()
                {
                    let last_shot: &mut VideoShot = last_shot;
                    last_shot.end_ms = end_ms;
                    let _ = std::fs::remove_file(&proxy_file);
                    continue;
                }
                prev_dhash = Some(hash);
            }

            shots.push(VideoShot {
                id: new_uuid_v7(),
                asset_id: asset_id.to_string(),
                shot_index: shots.len() as i32,
                start_ms,
                end_ms,
                keyframe_ms,
                keyframe_proxy_path: Some(proxy_file.to_string_lossy().replace('\\', "/")),
                caption: None,
                camera_motion: None,
                shot_type: None,
                transcript: None,
            });
        }

        Ok(shots)
    }

    async fn render_contact_sheet(
        &self,
        video_path: &Path,
        start_ms: i64,
        end_ms: i64,
        grid: &str,
        output_path: &Path,
    ) -> Result<Vec<i64>, IndexerError> {
        if end_ms < start_ms {
            return Err(IndexerError::InvalidInput(format!(
                "end_ms ({end_ms}) must be >= start_ms ({start_ms})"
            )));
        }
        let (cols, rows) = parse_grid_spec(grid)?;
        let count = (cols * rows) as usize;
        let tile_w = (1280 / cols).max(240);

        // Clamp timestamps slightly inside EOF so the final grid tile never seeks past the last frame
        let (safe_start, safe_end) = match self.probe(video_path).await {
            Ok(info) if info.duration_ms.unwrap_or(0) > 0 => {
                let max_valid = info.duration_ms.unwrap().saturating_sub(50);
                let s = start_ms.clamp(0, max_valid);
                let e = end_ms.clamp(s, max_valid);
                (s, e)
            }
            _ => (start_ms.max(0), end_ms.max(start_ms.max(0))),
        };

        let span = (safe_end - safe_start).max(0);
        let mut timestamps = Vec::with_capacity(count);
        for i in 0..count {
            let ts = if count == 1 || span == 0 {
                safe_start
            } else {
                safe_start + (span * i as i64) / (count as i64 - 1)
            };
            timestamps.push(ts);
        }

        let temp_dir = std::env::temp_dir().join(format!("atujii_cs_{}", new_uuid_v7()));
        std::fs::create_dir_all(&temp_dir)?;

        // Extract pre-scaled tiles directly in FFmpeg (avoids writing 12 full 4K/8K lossless PNGs)
        let mut frames = Vec::with_capacity(count);
        let extract_result: Result<(), IndexerError> = async {
            for (idx, &ts) in timestamps.iter().enumerate() {
                let frame_path = temp_dir.join(format!("f_{idx:02}.png"));
                self.extract_frame_internal(video_path, ts, &frame_path, Some(tile_w))
                    .await?;
                let img = image::open(&frame_path)?;
                frames.push((ts, img));
            }
            Ok(())
        }
        .await;

        let _ = std::fs::remove_dir_all(&temp_dir);
        extract_result?;

        // Compose crisp contact sheet (1280px wide target, aspect-preserving tiles, dark gutters)
        let first_aspect = frames
            .first()
            .map(|(_, im)| im.width() as f64 / im.height().max(1) as f64)
            .unwrap_or(16.0 / 9.0);
        let tile_h = ((tile_w as f64 / first_aspect).round() as u32).clamp(135, 480);
        let gutter = 6u32;

        let sheet_w = cols * tile_w + (cols + 1) * gutter;
        let sheet_h = rows * tile_h + (rows + 1) * gutter;
        let mut canvas = RgbaImage::from_pixel(sheet_w, sheet_h, Rgba([16, 18, 22, 255]));

        for (idx, (ts, frame)) in frames.into_iter().enumerate() {
            let col = (idx as u32) % cols;
            let row = (idx as u32) / cols;
            let x = gutter + col * (tile_w + gutter);
            let y = gutter + row * (tile_h + gutter);

            let mut tile = frame
                .resize_exact(tile_w, tile_h, FilterType::Lanczos3)
                .to_rgba8();
            let label = format!("#{:02} {}", idx + 1, format_timestamp_ms(ts));
            draw_label_banner(&mut tile, 6, 6, &label, 2);
            let _ = canvas.copy_from(&tile, x, y);
        }

        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        canvas.save(output_path)?;
        Ok(timestamps)
    }

    async fn extract_frame(
        &self,
        video_path: &Path,
        timestamp_ms: i64,
        output_path: &Path,
    ) -> Result<(), IndexerError> {
        self.extract_frame_internal(video_path, timestamp_ms, output_path, None)
            .await
    }

    async fn extract_clip(
        &self,
        video_path: &Path,
        start_ms: i64,
        end_ms: i64,
        transcode: bool,
        output_path: &Path,
    ) -> Result<(), IndexerError> {
        let ffmpeg = self.require_ffmpeg()?;
        if end_ms <= start_ms {
            return Err(IndexerError::InvalidInput(format!(
                "end_ms ({end_ms}) must be > start_ms ({start_ms})"
            )));
        }
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let start_sec = format!("{:.3}", start_ms.max(0) as f64 / 1000.0);
        let dur_sec = format!("{:.3}", (end_ms - start_ms) as f64 / 1000.0);
        let mut args = vec![
            "-hide_banner".into(),
            "-y".into(),
            "-ss".into(),
            start_sec,
            "-i".into(),
            video_path.to_string_lossy().into_owned(),
            "-t".into(),
            dur_sec,
        ];

        if transcode {
            args.extend([
                "-c:v".into(),
                "libx264".into(),
                "-preset".into(),
                "fast".into(),
                "-crf".into(),
                "18".into(),
                "-c:a".into(),
                "aac".into(),
                "-movflags".into(),
                "+faststart".into(),
            ]);
        } else {
            args.extend(["-c".into(), "copy".into()]);
        }
        args.push(output_path.to_string_lossy().into_owned());

        run_command_checked("ffmpeg", ffmpeg, &args).await?;
        Ok(())
    }

    async fn extract_audio_wav(
        &self,
        media_path: &Path,
        output_wav: &Path,
    ) -> Result<(), IndexerError> {
        let ffmpeg = self.require_ffmpeg()?;
        if let Some(parent) = output_wav.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let args = vec![
            "-hide_banner".into(),
            "-y".into(),
            "-i".into(),
            media_path.to_string_lossy().into_owned(),
            "-vn".into(),
            "-ac".into(),
            "1".into(),
            "-ar".into(),
            "16000".into(),
            "-c:a".into(),
            "pcm_s16le".into(),
            output_wav.to_string_lossy().into_owned(),
        ];

        run_command_checked("ffmpeg", ffmpeg, &args).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_grid_and_showinfo_timestamps() {
        assert_eq!(parse_grid_spec("4x3").unwrap(), (4, 3));
        assert!(parse_grid_spec("9x9").is_err());

        let stderr = "[Parsed_showinfo_1 @ 0x1] n:   0 pts: 12000 pts_time:1.250 pos: 123\n\
                      [Parsed_showinfo_1 @ 0x1] n:   1 pts: 48000 pts_time:4.800 pos: 456\n";
        assert_eq!(parse_showinfo_pts_ms(stderr), vec![1250, 4800]);
    }

    #[test]
    fn builds_shot_intervals_with_min_merge_and_max_subdivision() {
        let intervals = build_shot_intervals(32_000, &[200, 2_000, 2_100], 500, 15_000);
        // 200ms ignored (< min_shot_ms), 2100ms ignored (within 500ms of 2000ms),
        // [2000..32000] (30s) subdivided into 15s + 15s
        assert_eq!(intervals, vec![(0, 2000), (2000, 17000), (17000, 32000)]);
    }
}
