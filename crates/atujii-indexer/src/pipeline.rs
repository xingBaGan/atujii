use std::path::Path;

use async_trait::async_trait;
use atujii_proto::{ModelView, RenderPass, VideoShot};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IndexerError {
    #[error("required external tool '{0}' is not available on this node")]
    MissingTool(&'static str),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("pipeline step not yet implemented: {0}")]
    NotImplemented(&'static str),
}

/// Phase 1 Step 2 video pipeline contract (FFmpeg scene split, contact sheet, lossless frame extract).
#[async_trait]
pub trait VideoPipeline: Send + Sync {
    async fn detect_shots(&self, video_path: &Path) -> Result<Vec<VideoShot>, IndexerError>;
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
}

/// Phase 1 Step 2 3D pipeline contract (`f3d` headless 4-view proxy + RGB/Depth/Wireframe pass rendering).
#[async_trait]
pub trait Model3dPipeline: Send + Sync {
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
