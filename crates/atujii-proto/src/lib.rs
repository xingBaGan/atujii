pub mod config;
pub mod contract;
pub mod domain;
pub mod mcp;
pub mod path;

pub use config::{
    AiConfig, AsrConfig, ExecutionProviderPreference, GeminiFallbackConfig, NodeConfig,
    NodeSection, RegistryConfig, StorageConfig, ToolsConfig, VlmConfig, VlmProviderKind,
    WdTaggerConfig,
};
pub use contract::{
    ATUJII_PROTOCOL_VERSION, DEFAULT_EMBEDDING_DIM, DEFAULT_EMBEDDING_MODEL_ID,
    DEFAULT_OWNER_ID, DEFAULT_SPACE_ID, DistanceMetric, EmbeddingContract,
};
pub use domain::{
    Asset, AssetDetail, AssetLineage, Job, JobStatus, JobType, License, LineageRole, Modality,
    ModelView, ModelViewAngle, NewJob, Node, NodeCapabilities, NodeKind, NodeStatus, PathMapping,
    RootPathRule, Space, SpaceAccessMode, VectorEntityType, VectorPayload, VectorRecord,
    VectorSearchFilter, VectorSearchHit, VideoShot, Visibility, new_uuid_v7, now_unix_ms,
};
pub use mcp::{
    AssetSearchHit, ExportTimelineRequest, ExportTimelineResponse, ExtractClipRequest,
    ExtractClipResponse, ExtractFrameRequest, ExtractFrameResponse, GetAssetDetailRequest,
    GetAssetDetailResponse, IngestGeneratedRequest, IngestGeneratedResponse,
    Inspect3dViewsRequest, Inspect3dViewsResponse, InspectVideoFramesRequest,
    InspectVideoFramesResponse, Render3dPassRequest, Render3dPassResponse, RenderPass,
    ResolvedAssetPaths, SearchAssetsRequest, SearchAssetsResponse, SearchScope,
    SearchSimilarRequest, SearchSimilarResponse, TimelineClipSpec,
};
pub use path::{PathNormError, join_posix_to_os, normalize_rel_path, resolve_mapped_path};
