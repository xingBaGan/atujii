use std::fmt;
use std::str::FromStr;

use chrono::Utc;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::contract::{DEFAULT_EMBEDDING_MODEL_ID, DEFAULT_OWNER_ID, DEFAULT_SPACE_ID};

/// Generates a globally unique, time-sortable UUIDv7 string for cross-node asset federation.
pub fn new_uuid_v7() -> String {
    Uuid::now_v7().to_string()
}

/// Current UTC timestamp in milliseconds since the Unix epoch.
pub fn now_unix_ms() -> i64 {
    Utc::now().timestamp_millis()
}

macro_rules! string_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $(
                $(#[$vmeta:meta])*
                $variant:ident => $str:literal
            ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
        pub enum $name {
            $(
                $(#[$vmeta])*
                #[serde(rename = $str)]
                $variant,
            )+
        }

        impl $name {
            pub const fn as_str(&self) -> &'static str {
                match self {
                    $(Self::$variant => $str,)+
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl FromStr for $name {
            type Err = String;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                match s {
                    $($str => Ok(Self::$variant),)+
                    other => Err(format!("invalid {}: '{}'", stringify!($name), other)),
                }
            }
        }
    };
}

string_enum! {
    /// Edge storage node role.
    #[derive(Default)]
    pub enum NodeKind {
        #[default]
        Local => "local",
        Nas => "nas",
        EdgePeer => "edge_peer",
    }
}

string_enum! {
    /// Live availability status of a node.
    #[derive(Default)]
    pub enum NodeStatus {
        #[default]
        Online => "online",
        Offline => "offline",
        Degraded => "degraded",
    }
}

string_enum! {
    /// Access policy for a collaboration space.
    #[derive(Default)]
    pub enum SpaceAccessMode {
        #[default]
        Private => "private",
        InviteOnly => "invite_only",
        Public => "public",
    }
}

string_enum! {
    /// Asset visibility boundary (strictly `private` by default).
    #[derive(Default)]
    pub enum Visibility {
        #[default]
        Private => "private",
        Space => "space",
        Public => "public",
    }
}

string_enum! {
    /// Copyright / sharing license tag (strictly `private` by default).
    #[derive(Default)]
    pub enum License {
        #[default]
        Private => "private",
        Cc0 => "cc0",
        CcBy => "cc_by",
        CommercialOk => "commercial_ok",
    }
}

string_enum! {
    /// Supported multimodal asset types.
    pub enum Modality {
        Image => "image",
        Video => "video",
        Model3d => "model_3d",
        Audio => "audio",
    }
}

string_enum! {
    /// Standard camera viewpoints rendered for 3D models.
    pub enum ModelViewAngle {
        Front => "front",
        Side => "side",
        Back => "back",
        Iso => "iso",
        Wireframe => "wireframe",
    }
}

string_enum! {
    /// Generative provenance role linking source assets to generated outputs.
    pub enum LineageRole {
        FirstFrame => "first_frame",
        EndFrame => "end_frame",
        StyleRef => "style_ref",
        MotionRef => "motion_ref",
        Depth3dRef => "3d_depth_ref",
    }
}

string_enum! {
    /// Persistent background pipeline job kinds.
    pub enum JobType {
        Ingest => "ingest",
        VideoShots => "video_shots",
        Views3d => "3d_views",
        EmbedSiglip => "embed_siglip",
        VlmCaption => "vlm_caption",
        Asr => "asr",
        SyncPush => "sync_push",
    }
}

string_enum! {
    /// Execution state of a persistent pipeline job.
    #[derive(Default)]
    pub enum JobStatus {
        #[default]
        Pending => "pending",
        Running => "running",
        Succeeded => "succeeded",
        Failed => "failed",
        Cancelled => "cancelled",
    }
}

string_enum! {
    /// Granularity of an indexed vector record.
    pub enum VectorEntityType {
        Image => "image",
        VideoShot => "video_shot",
        ModelView => "model_view",
        AssetSummary => "asset_summary",
    }
}

/// Capabilities advertised by an edge node (used by registry routing & local doctor).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct NodeCapabilities {
    #[serde(default)]
    pub ffmpeg: bool,
    #[serde(default)]
    pub ffprobe: bool,
    #[serde(default)]
    pub f3d: bool,
    #[serde(default)]
    pub blender: bool,
    #[serde(default)]
    pub gpu: bool,
    #[serde(default)]
    pub gpu_backend: Option<String>,
    #[serde(default)]
    pub embedding_models: Vec<String>,
}

/// Watched root directory and its default privacy/licensing policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RootPathRule {
    pub path: String,
    #[serde(default = "default_space_id")]
    pub default_space_id: String,
    #[serde(default)]
    pub default_visibility: Visibility,
    #[serde(default)]
    pub default_license: License,
}

fn default_space_id() -> String {
    DEFAULT_SPACE_ID.to_string()
}

fn default_owner_id() -> String {
    DEFAULT_OWNER_ID.to_string()
}

fn default_embedding_model_id() -> String {
    DEFAULT_EMBEDDING_MODEL_ID.to_string()
}

/// Maps a node's asset root onto a client OS mount point (e.g. SMB `/Volumes/NAS` or `Z:\`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PathMapping {
    pub client_id: String,
    pub os: String,
    pub mount_prefix: String,
}

/// Storage / compute node (`nodes` table).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Node {
    pub id: String,
    #[serde(default = "default_owner_id")]
    pub owner_id: String,
    pub name: String,
    pub kind: NodeKind,
    pub base_url: Option<String>,
    pub root_paths: Vec<RootPathRule>,
    #[serde(default)]
    pub path_mappings: Vec<PathMapping>,
    #[serde(default)]
    pub capabilities: NodeCapabilities,
    #[serde(default)]
    pub status: NodeStatus,
    pub last_seen_at: Option<i64>,
}

/// Collaboration / sharing space (`spaces` table).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Space {
    pub id: String,
    pub name: String,
    pub access_mode: SpaceAccessMode,
    pub created_at: i64,
}

impl Space {
    pub fn personal_default() -> Self {
        Self {
            id: DEFAULT_SPACE_ID.to_string(),
            name: "Personal".to_string(),
            access_mode: SpaceAccessMode::Private,
            created_at: now_unix_ms(),
        }
    }
}

/// Unified multimodal asset record (`assets` table).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Asset {
    /// Globally unique UUIDv7 identifier.
    pub id: String,
    #[serde(default = "default_owner_id")]
    pub owner_id: String,
    pub node_id: String,
    #[serde(default = "default_space_id")]
    pub space_id: String,
    #[serde(default)]
    pub visibility: Visibility,
    #[serde(default)]
    pub license: License,
    /// POSIX `/` normalized path relative to the node's root directory.
    pub rel_path: String,
    /// BLAKE3 hex digest for cross-device deduplication and integrity checks.
    pub content_hash: String,
    pub modality: Modality,
    pub ext: String,
    pub file_size: i64,
    pub width: Option<i32>,
    pub height: Option<i32>,
    pub aspect_ratio: Option<f64>,
    pub duration_ms: Option<i64>,
    pub fps: Option<f64>,
    #[serde(default)]
    pub dominant_colors: Vec<String>,
    /// Modality-specific JSON metadata (EXIF / ComfyUI workflow / 3D polycount, rig, animations).
    pub extra_meta: Option<serde_json::Value>,
    pub ai_summary: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub rating: i32,
    /// Monotonic revision counter used for incremental sync to `atujii-registry`.
    #[serde(default)]
    pub sync_rev: i64,
    pub created_at: i64,
    pub indexed_at: Option<i64>,
}

/// Scene-segmented video shot (`video_shots` table).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct VideoShot {
    pub id: String,
    pub asset_id: String,
    pub shot_index: i32,
    pub start_ms: i64,
    pub end_ms: i64,
    pub keyframe_ms: i64,
    pub keyframe_proxy_path: Option<String>,
    pub caption: Option<String>,
    pub camera_motion: Option<String>,
    pub shot_type: Option<String>,
    pub transcript: Option<String>,
}

/// Rendered multi-angle visual proxy for a 3D model (`model_views` table).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ModelView {
    pub id: String,
    pub asset_id: String,
    pub view_angle: ModelViewAngle,
    pub proxy_path: String,
}

/// Generative provenance edge connecting input reference assets to a generated output (`asset_lineage` table).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AssetLineage {
    pub id: String,
    pub output_asset_id: String,
    pub source_asset_id: String,
    pub source_timestamp_ms: Option<i64>,
    pub role: LineageRole,
    pub prompt: Option<String>,
    pub workflow_json: Option<serde_json::Value>,
    pub created_at: i64,
}

/// Persistent asynchronous job record (`jobs` table).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Job {
    pub id: String,
    pub asset_id: Option<String>,
    pub job_type: JobType,
    pub status: JobStatus,
    pub priority: i32,
    pub attempts: i32,
    pub max_attempts: i32,
    pub payload: Option<serde_json::Value>,
    pub error_msg: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Payload for enqueuing a new persistent job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NewJob {
    pub asset_id: Option<String>,
    pub job_type: JobType,
    #[serde(default)]
    pub priority: i32,
    #[serde(default = "default_max_attempts")]
    pub max_attempts: i32,
    pub payload: Option<serde_json::Value>,
}

fn default_max_attempts() -> i32 {
    3
}

/// Aggregated rich view returned by `get_asset_detail`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AssetDetail {
    pub asset: Asset,
    pub video_shots: Vec<VideoShot>,
    pub model_views: Vec<ModelView>,
    /// Sources used to generate this asset (where `output_asset_id == asset.id`).
    pub upstream_lineage: Vec<AssetLineage>,
    /// Outputs derived from this asset (where `source_asset_id == asset.id`).
    pub downstream_lineage: Vec<AssetLineage>,
}

/// Metadata attached to every vector stored in `VectorStore` (both local `sqlite-vec` and cloud Qdrant).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct VectorPayload {
    #[serde(default = "default_embedding_model_id")]
    pub embedding_model_id: String,
    pub entity_type: VectorEntityType,
    /// ID of the image/video_shot/model_view entity this vector represents.
    pub entity_id: String,
    pub asset_id: String,
    #[serde(default = "default_owner_id")]
    pub owner_id: String,
    #[serde(default = "default_space_id")]
    pub space_id: String,
    #[serde(default)]
    pub visibility: Visibility,
    #[serde(default)]
    pub license: License,
    pub node_id: String,
    pub modality: Modality,
    pub timestamp_ms: Option<i64>,
    pub view_angle: Option<ModelViewAngle>,
}

/// A vector record ready for insertion into a `VectorStore`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorRecord {
    pub id: String,
    pub payload: VectorPayload,
    pub embedding: Vec<f32>,
}

/// Structured filter applied inside `VectorStore::search_vectors` (ACL + model contract enforced).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorSearchFilter {
    /// Mandatory model contract filter so vectors from different models are never mixed.
    pub embedding_model_id: String,
    #[serde(default)]
    pub modalities: Vec<Modality>,
    pub owner_id: Option<String>,
    #[serde(default)]
    pub space_ids: Vec<String>,
    #[serde(default)]
    pub visibilities: Vec<Visibility>,
    #[serde(default)]
    pub licenses: Vec<License>,
    #[serde(default)]
    pub node_ids: Vec<String>,
    #[serde(default)]
    pub entity_types: Vec<VectorEntityType>,
}

impl VectorSearchFilter {
    pub fn for_model(embedding_model_id: impl Into<String>) -> Self {
        Self {
            embedding_model_id: embedding_model_id.into(),
            modalities: Vec::new(),
            owner_id: None,
            space_ids: Vec::new(),
            visibilities: Vec::new(),
            licenses: Vec::new(),
            node_ids: Vec::new(),
            entity_types: Vec::new(),
        }
    }
}

/// Single similarity match returned by `VectorStore`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VectorSearchHit {
    pub id: String,
    /// Cosine similarity score in `[-1.0, 1.0]` (higher is more similar).
    pub score: f32,
    /// Raw cosine distance (`1.0 - score`, lower is closer).
    pub distance: f32,
    pub payload: VectorPayload,
}
