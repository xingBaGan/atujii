use async_trait::async_trait;
use atujii_proto::{AsrConfig, VideoShot};
use reqwest::multipart::{Form, Part};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::embedding::AiError;

/// A timestamped speech segment returned by an ASR engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

/// Optional speech-to-text (ASR) provider for aligning spoken dialogue onto `video_shots`.
#[async_trait]
pub trait AsrProvider: Send + Sync {
    fn is_enabled(&self) -> bool;
    async fn transcribe_wav(&self, wav_bytes: &[u8]) -> Result<Vec<TranscriptSegment>, AiError>;
}

/// OpenAI Whisper-compatible ASR client (supports local `whisper.cpp` server, `faster-whisper-server`,
/// Speaches, or cloud Whisper `/audio/transcriptions` with `response_format=verbose_json`).
#[derive(Debug, Clone)]
pub struct OpenAiCompatibleAsrProvider {
    config: AsrConfig,
    client: reqwest::Client,
}

impl OpenAiCompatibleAsrProvider {
    pub fn new(config: AsrConfig) -> Self {
        Self {
            config,
            client: reqwest::Client::new(),
        }
    }
}

#[async_trait]
impl AsrProvider for OpenAiCompatibleAsrProvider {
    fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    async fn transcribe_wav(&self, wav_bytes: &[u8]) -> Result<Vec<TranscriptSegment>, AiError> {
        if !self.config.enabled {
            return Err(AiError::FallbackDisabled);
        }

        let base = self.config.endpoint.trim_end_matches('/');
        let url = format!("{base}/audio/transcriptions");

        let file_part = Part::bytes(wav_bytes.to_vec())
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|e| AiError::Http(e.to_string()))?;

        let mut form = Form::new()
            .part("file", file_part)
            .text("model", self.config.model.clone())
            .text("response_format", "verbose_json");

        if let Some(ref lang) = self.config.language
            && !lang.trim().is_empty()
        {
            form = form.text("language", lang.clone());
        }

        let mut req = self.client.post(&url).multipart(form);
        if let Some(ref key_env) = self.config.api_key_env
            && !key_env.trim().is_empty()
        {
            let api_key = std::env::var(key_env)
                .map_err(|_| AiError::MissingEnvVar(key_env.clone()))?;
            req = req.bearer_auth(api_key);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| AiError::Http(format!("ASR request failed: {e}")))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(AiError::Http(format!("ASR HTTP {status}: {text}")));
        }

        let payload: Value = resp
            .json()
            .await
            .map_err(|e| AiError::Http(format!("ASR JSON decode failed: {e}")))?;

        if let Some(arr) = payload.get("segments").and_then(Value::as_array) {
            let mut segments = Vec::with_capacity(arr.len());
            for seg in arr {
                let start_s = seg.get("start").and_then(Value::as_f64).unwrap_or(0.0);
                let end_s = seg.get("end").and_then(Value::as_f64).unwrap_or(start_s);
                let text = seg
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                if !text.is_empty() {
                    segments.push(TranscriptSegment {
                        start_ms: (start_s * 1000.0).round() as i64,
                        end_ms: (end_s * 1000.0).round() as i64,
                        text,
                    });
                }
            }
            return Ok(segments);
        }

        // Fallback when backend returns only top-level `text` without segment timestamps
        let text = payload
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_string();
        if text.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![TranscriptSegment {
                start_ms: 0,
                end_ms: i64::MAX / 2,
                text,
            }])
        }
    }
}

/// Aligns timestamped ASR transcript segments onto `video_shots` by maximum temporal overlap,
/// populating each shot's `transcript` field so FTS5 search jumps directly to spoken moments.
pub fn align_transcript_to_shots(segments: &[TranscriptSegment], shots: &mut [VideoShot]) {
    if shots.is_empty() || segments.is_empty() {
        return;
    }

    let mut buckets: Vec<Vec<&str>> = vec![Vec::new(); shots.len()];

    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }

        let mut best_idx = None;
        let mut best_overlap = 0i64;
        for (i, shot) in shots.iter().enumerate() {
            let overlap = (shot.end_ms.min(seg.end_ms) - shot.start_ms.max(seg.start_ms)).max(0);
            if overlap > best_overlap {
                best_overlap = overlap;
                best_idx = Some(i);
            }
        }

        // Fallback to nearest shot midpoint when a segment sits right on a cut boundary
        let target_idx = best_idx.unwrap_or_else(|| {
            let seg_mid = seg.start_ms + (seg.end_ms - seg.start_ms) / 2;
            shots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| {
                    let shot_mid = s.start_ms + (s.end_ms - s.start_ms) / 2;
                    (shot_mid - seg_mid).abs()
                })
                .map(|(i, _)| i)
                .unwrap_or(0)
        });

        buckets[target_idx].push(text);
    }

    for (shot, parts) in shots.iter_mut().zip(buckets.into_iter()) {
        if !parts.is_empty() {
            shot.transcript = Some(parts.join(" "));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shot(idx: i32, start_ms: i64, end_ms: i64) -> VideoShot {
        VideoShot {
            id: format!("s{idx}"),
            asset_id: "a1".to_string(),
            shot_index: idx,
            start_ms,
            end_ms,
            keyframe_ms: (start_ms + end_ms) / 2,
            keyframe_proxy_path: None,
            caption: None,
            camera_motion: None,
            shot_type: None,
            transcript: None,
        }
    }

    #[test]
    fn aligns_transcript_segments_to_shots_by_max_overlap() {
        let mut shots = vec![shot(0, 0, 3000), shot(1, 3000, 7000), shot(2, 7000, 10000)];
        let segs = vec![
            TranscriptSegment {
                start_ms: 400,
                end_ms: 2500,
                text: "引擎启动".into(),
            },
            TranscriptSegment {
                start_ms: 2800,
                end_ms: 5200, // 200ms in shot 0, 2200ms in shot 1 -> aligns to shot 1
                text: "准备起飞".into(),
            },
            TranscriptSegment {
                start_ms: 5300,
                end_ms: 6800,
                text: "进入雨夜街道".into(),
            },
        ];

        align_transcript_to_shots(&segs, &mut shots);
        assert_eq!(shots[0].transcript.as_deref(), Some("引擎启动"));
        assert_eq!(shots[1].transcript.as_deref(), Some("准备起飞 进入雨夜街道"));
        assert_eq!(shots[2].transcript, None);
    }
}
