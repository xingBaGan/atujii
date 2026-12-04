use std::path::Path;

use async_trait::async_trait;
use atujii_core::CoreError;
use atujii_proto::{ModelView, RenderPass, VideoShot};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::model3d::Model3dMetadata;

#[derive(Debug, Error)]
pub enum IndexerError {
    #[error("required external tool '{0}' is not available on this node")]
    MissingTool(&'static str),
    #[error("external command '{tool}' failed (exit {code:?}): {stderr}")]
    CommandFailed {
        tool: &'static str,
        code: Option<i32>,
        stderr: String,
    },
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("storage error: {0}")]
    Core(#[from] CoreError),
    #[error("invalid argument: {0}")]
    InvalidInput(String),
    #[error("failed to parse metadata: {0}")]
    Parse(String),
}

/// Container and primary video stream properties extracted by `ffprobe`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VideoProbeInfo {
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub aspect_ratio: Option<f64>,
    pub duration_ms: Option<i64>,
    pub fps: Option<f64>,
    pub codec: Option<String>,
    pub has_audio: bool,
}

/// Phase 1 video pipeline contract (FFprobe, FFmpeg scene split, contact sheet, lossless frame & clip extract).
#[async_trait]
pub trait VideoPipeline: Send + Sync {
    async fn probe(&self, video_path: &Path) -> Result<VideoProbeInfo, IndexerError>;

    async fn detect_shots(
        &self,
        video_path: &Path,
        asset_id: &str,
        proxy_dir: &Path,
    ) -> Result<Vec<VideoShot>, IndexerError>;

    async fn render_contact_sheet(
        &self,
        video_path: &Path,
        start_ms: i64,
        end_ms: i64,
        grid: &str,
        output_path: &Path,
    ) -> Result<Vec<i64>, IndexerError>;

    async fn extract_frame(
        &self,
        video_path: &Path,
        timestamp_ms: i64,
        output_path: &Path,
    ) -> Result<(), IndexerError>;

    async fn extract_clip(
        &self,
        video_path: &Path,
        start_ms: i64,
        end_ms: i64,
        transcode: bool,
        output_path: &Path,
    ) -> Result<(), IndexerError>;

    /// Extracts a 16kHz mono PCM WAV track for ASR speech-to-text alignment.
    async fn extract_audio_wav(
        &self,
        media_path: &Path,
        output_wav: &Path,
    ) -> Result<(), IndexerError>;
}

/// Phase 1 3D pipeline contract (glTF/OBJ inspection + `f3d` headless 4-view proxy & RGB/Depth/Wireframe pass rendering).
#[async_trait]
pub trait Model3dPipeline: Send + Sync {
    fn inspect_metadata(&self, model_path: &Path) -> Result<Model3dMetadata, IndexerError>;

    async fn render_standard_views(
        &self,
        model_path: &Path,
        asset_id: &str,
        output_dir: &Path,
    ) -> Result<Vec<ModelView>, IndexerError>;

    async fn render_pass(
        &self,
        model_path: &Path,
        camera_angle: &str,
        pass: RenderPass,
        width: u32,
        height: u32,
        output_path: &Path,
    ) -> Result<(), IndexerError>;
}
