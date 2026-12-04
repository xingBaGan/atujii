use std::path::{Path, PathBuf};
use std::process::Stdio;

use async_trait::async_trait;
use atujii_proto::{VideoShot, new_uuid_v7};
use image::{GenericImage, Rgba, RgbaImage, imageops::FilterType};
use serde::Deserialize;
use tokio::process::Command;

use crate::bitmap_font::{draw_label_banner, format_timestamp_ms};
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

        // Run FFmpeg scene-change filter to find cut timestamps
        let vf = format!("select='gt(scene,{:.2})',showinfo", self.scene_threshold);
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

        let mut shots = Vec::with_capacity(intervals.len());
        let mut prev_dhash: Option<u64> = None;

        for (idx, (start_ms, end_ms)) in intervals.into_iter().enumerate() {
            let keyframe_ms = start_ms + (end_ms - start_ms) / 2;
            let proxy_file = asset_proxy_dir.join(format!("shot_{idx:04}.png"));

            self.extract_frame(video_path, keyframe_ms, &proxy_file).await?;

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

        let span = (end_ms - start_ms).max(0);
        let mut timestamps = Vec::with_capacity(count);
        for i in 0..count {
            let ts = if count == 1 || span == 0 {
                start_ms
            } else {
                start_ms + (span * i as i64) / (count as i64 - 1)
            };
            timestamps.push(ts);
        }

        let temp_dir = std::env::temp_dir().join(format!("atujii_cs_{}", new_uuid_v7()));
        std::fs::create_dir_all(&temp_dir)?;

        // Extract individual frames at each timestamp
        let mut frames = Vec::with_capacity(count);
        let extract_result: Result<(), IndexerError> = async {
            for (idx, &ts) in timestamps.iter().enumerate() {
                let frame_path = temp_dir.join(format!("f_{idx:02}.png"));
                self.extract_frame(video_path, ts, &frame_path).await?;
                let img = image::open(&frame_path)?;
                frames.push((ts, img));
            }
            Ok(())
        }
        .await;

        let _ = std::fs::remove_dir_all(&temp_dir);
        extract_result?;

        // Compose crisp contact sheet (1280px wide target, aspect-preserving tiles, dark gutters)
        let tile_w = (1280 / cols).max(240);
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
        let ffmpeg = self.require_ffmpeg()?;
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let sec = format!("{:.3}", timestamp_ms.max(0) as f64 / 1000.0);
        let args = vec![
            "-hide_banner".into(),
            "-y".into(),
            "-ss".into(),
            sec,
            "-i".into(),
            video_path.to_string_lossy().into_owned(),
            "-frames:v".into(),
            "1".into(),
            "-q:v".into(),
            "1".into(),
            output_path.to_string_lossy().into_owned(),
        ];

        run_command_checked("ffmpeg", ffmpeg, &args).await?;
        Ok(())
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
