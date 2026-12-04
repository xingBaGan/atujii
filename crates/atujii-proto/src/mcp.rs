use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::domain::{
    AssetDetail, License, LineageRole, Modality, ModelViewAngle, NodeStatus, Visibility,
};

/// Search visibility scope for single-node and federated multi-user queries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum SearchScope {
    #[default]
    MyNodes,
    Space(String),
    Public,
    AllAccessible,
}

/// Render pass for `render_3d_pass`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum RenderPass {
    #[default]
    Rgb,
    Depth,
    Wireframe,
    Normal,
}

/// 1. `search_assets` request (token-efficient multimodal recall).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchAssetsRequest {
    #[schemars(description = "Natural language query (Chinese/English supported)")]
    pub query: String,
    #[serde(default)]
    #[schemars(description = "Optional filter by asset modalities: image, video, model_3d, audio")]
    pub modalities: Vec<Modality>,
    #[serde(default)]
    #[schemars(description = "Search scope: my_nodes, space:<id>, public, or all_accessible")]
    pub scope: SearchScope,
    #[serde(default)]
    #[schemars(description = "Optional license filter: private, cc0, cc_by, commercial_ok")]
    pub licenses: Vec<License>,
    #[serde(default)]
    #[schemars(description = "Only return assets hosted on currently online nodes")]
    pub online_only: bool,
    #[schemars(description = "Optional target aspect ratio (e.g. '16:9', '9:16', '1:1')")]
    pub aspect_ratio: Option<String>,
    #[schemars(description = "Minimum pixel width/height threshold")]
    pub min_res: Option<i32>,
    #[schemars(description = "For 3D models, require rigged skeleton")]
    pub has_rig: Option<bool>,
    #[schemars(description = "Minimum video/audio duration in milliseconds")]
    pub min_duration_ms: Option<i64>,
    #[schemars(description = "Maximum video/audio duration in milliseconds")]
    pub max_duration_ms: Option<i64>,
    #[serde(default = "default_search_limit")]
    #[schemars(description = "Maximum number of candidate hits to return (default 10, max 50)")]
    pub limit: usize,
}

fn default_search_limit() -> usize {
    10
}

/// Lightweight summary returned by `search_assets` / `search_similar` to minimize LLM token usage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AssetSearchHit {
    pub asset_id: String,
    pub node_id: String,
    pub owner_id: String,
    pub space_id: String,
    pub visibility: Visibility,
    pub license: License,
    pub node_status: NodeStatus,
    pub modality: Modality,
    pub rel_path: String,
    pub score: f64,
    pub matched_shot_id: Option<String>,
    pub start_ms: Option<i64>,
    pub end_ms: Option<i64>,
    pub timestamp_ms: Option<i64>,
    pub view_angle: Option<ModelViewAngle>,
    pub summary: Option<String>,
    pub snippet: Option<String>,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub duration_ms: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchAssetsResponse {
    pub total: usize,
    pub hits: Vec<AssetSearchHit>,
}

/// 2. `search_similar` request (image-to-everything visual retrieval).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SearchSimilarRequest {
    #[schemars(description = "Local image path or HTTP(S) image URL")]
    pub image_path_or_url: String,
    #[serde(default)]
    pub modalities: Vec<Modality>,
    #[serde(default)]
    pub scope: SearchScope,
    #[serde(default)]
    pub licenses: Vec<License>,
    #[serde(default = "default_search_limit")]
    pub limit: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SearchSimilarResponse {
    pub embedding_model_id: String,
    pub hits: Vec<AssetSearchHit>,
}

/// 3. `get_asset_detail` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GetAssetDetailRequest {
    #[schemars(description = "UUIDv7 asset identifier")]
    pub asset_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GetAssetDetailResponse {
    pub detail: AssetDetail,
    pub node_status: NodeStatus,
}

/// 4. `inspect_video_frames` request (dynamic timestamped contact sheet for VLM frame selection).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct InspectVideoFramesRequest {
    pub asset_id: String,
    pub start_ms: i64,
    pub end_ms: i64,
    #[serde(default = "default_grid")]
    #[schemars(description = "Contact sheet layout grid, e.g. '4x3' or '3x3'")]
    pub grid: String,
}

fn default_grid() -> String {
    "4x3".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct InspectVideoFramesResponse {
    pub asset_id: String,
    pub contact_sheet_path: Option<String>,
    pub contact_sheet_url: Option<String>,
    pub frame_timestamps_ms: Vec<i64>,
}

/// 5. `inspect_3d_views` request (four-view contact sheet + geometry/rig report).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Inspect3dViewsRequest {
    pub asset_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Inspect3dViewsResponse {
    pub asset_id: String,
    pub views: Vec<(ModelViewAngle, String)>,
    pub metadata: Option<serde_json::Value>,
}

/// 6. `extract_frame` request (lossless frame extraction for I2V / ComfyUI).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExtractFrameRequest {
    pub asset_id: String,
    pub timestamp_ms: i64,
    #[serde(default = "default_frame_format")]
    #[schemars(description = "Output image format: 'png' or 'webp'")]
    pub format: String,
}

fn default_frame_format() -> String {
    "png".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExtractFrameResponse {
    pub asset_id: String,
    pub timestamp_ms: i64,
    pub local_path: Option<String>,
    pub download_url: Option<String>,
}

/// 7. `extract_clip` request (precise reference clip extraction).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExtractClipRequest {
    pub asset_id: String,
    pub start_ms: i64,
    pub end_ms: i64,
    #[serde(default)]
    pub transcode: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExtractClipResponse {
    pub asset_id: String,
    pub start_ms: i64,
    pub end_ms: i64,
    pub local_path: Option<String>,
    pub download_url: Option<String>,
}

/// 8. `render_3d_pass` request (on-demand RGB / Depth / Wireframe / Normal render from edge F3D/Blender).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Render3dPassRequest {
    pub asset_id: String,
    #[schemars(description = "Camera angle preset ('front'|'side'|'back'|'iso') or custom azimuth/elevation")]
    pub camera_angle: String,
    #[serde(default)]
    pub pass: RenderPass,
    #[serde(default = "default_render_width")]
    pub width: u32,
    #[serde(default = "default_render_height")]
    pub height: u32,
}

fn default_render_width() -> u32 {
    1024
}

fn default_render_height() -> u32 {
    1024
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Render3dPassResponse {
    pub asset_id: String,
    pub pass: RenderPass,
    pub local_path: Option<String>,
    pub download_url: Option<String>,
}

/// 9. `ingest_generated` request (Phase 2/5 closed-loop provenance ingestion).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IngestGeneratedRequest {
    pub file_path: String,
    pub source_asset_id: String,
    pub source_timestamp_ms: Option<i64>,
    pub role: LineageRole,
    pub prompt: Option<String>,
    pub workflow_json: Option<serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct IngestGeneratedResponse {
    pub output_asset_id: String,
    pub lineage_id: String,
}

/// Multi-device access resolution returned by `/api/v1/assets/{id}/paths`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ResolvedAssetPaths {
    pub asset_id: String,
    pub node_id: String,
    pub rel_path: String,
    pub node_status: NodeStatus,
    /// Zero-copy SMB/LAN mount path mapped for the calling client OS (if configured in `path_mappings`).
    pub mapped_local_path: Option<String>,
    /// HTTP 206 Range-capable media streaming proxy URL on the hosting node.
    pub stream_url: Option<String>,
}

/// 10. `export_timeline` request (Phase 5 timeline export to Jianying / FCPXML / OTIO).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TimelineClipSpec {
    pub asset_id: String,
    pub start_ms: i64,
    pub end_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExportTimelineRequest {
    pub format: String,
    pub clips: Vec<TimelineClipSpec>,
    pub output_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExportTimelineResponse {
    pub format: String,
    pub export_path: String,
}
