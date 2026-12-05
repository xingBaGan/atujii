use async_trait::async_trait;
use atujii_proto::{
    Asset, AssetDetail, AssetLineage, Job, JobStatus, JobType, License, Modality, ModelView,
    NewJob, Node, NodeStatus, Space, VectorRecord, VectorSearchFilter, VectorSearchHit, VideoShot,
    Visibility,
};

use crate::error::CoreResult;

/// Filter parameters for listing assets from `MetadataStore`.
#[derive(Debug, Clone, Default)]
pub struct AssetListFilter {
    pub owner_id: Option<String>,
    pub node_id: Option<String>,
    pub space_ids: Vec<String>,
    pub visibilities: Vec<Visibility>,
    pub licenses: Vec<License>,
    pub modalities: Vec<Modality>,
    pub min_sync_rev: Option<i64>,
    pub limit: usize,
    pub offset: usize,
}

impl AssetListFilter {
    pub fn with_limit(limit: usize) -> Self {
        Self {
            limit,
            ..Default::default()
        }
    }
}

/// Full-text search request against `MetadataStore::search_fts`.
#[derive(Debug, Clone)]
pub struct FtsSearchQuery {
    pub query: String,
    pub owner_id: Option<String>,
    pub node_ids: Vec<String>,
    pub space_ids: Vec<String>,
    pub visibilities: Vec<Visibility>,
    pub licenses: Vec<License>,
    pub modalities: Vec<Modality>,
    pub online_only: bool,
    pub limit: usize,
}

impl FtsSearchQuery {
    pub fn new(query: impl Into<String>, limit: usize) -> Self {
        Self {
            query: query.into(),
            owner_id: None,
            node_ids: Vec::new(),
            space_ids: Vec::new(),
            visibilities: Vec::new(),
            licenses: Vec::new(),
            modalities: Vec::new(),
            online_only: false,
            limit,
        }
    }
}

/// Single FTS5 search hit with BM25 relevance score and optional matched snippet.
#[derive(Debug, Clone)]
pub struct FtsSearchHit {
    pub asset: Asset,
    pub node_status: NodeStatus,
    /// Higher score means better relevance (`-bm25`, negated so descending sort works naturally).
    pub score: f64,
    pub snippet: Option<String>,
}

/// Storage-agnostic metadata & full-text search backend.
///
/// Implemented locally by `SqliteDatabase` (SQLite WAL + FTS5) in Phase 1,
/// and backed by PostgreSQL in Phase 4 (`atujii-registry`).
#[async_trait]
pub trait MetadataStore: Send + Sync {
    // --- Nodes ---
    async fn upsert_node(&self, node: &Node) -> CoreResult<()>;
    async fn get_node(&self, id: &str) -> CoreResult<Option<Node>>;
    async fn list_nodes(&self, owner_id: Option<&str>) -> CoreResult<Vec<Node>>;
    async fn update_node_status(
        &self,
        id: &str,
        status: NodeStatus,
        last_seen_at: i64,
    ) -> CoreResult<bool>;
    async fn delete_node(&self, id: &str) -> CoreResult<bool>;

    // --- Spaces ---
    async fn upsert_space(&self, space: &Space) -> CoreResult<()>;
    async fn get_space(&self, id: &str) -> CoreResult<Option<Space>>;
    async fn list_spaces(&self) -> CoreResult<Vec<Space>>;
    async fn delete_space(&self, id: &str) -> CoreResult<bool>;

    // --- Assets ---
    async fn create_asset(&self, asset: &Asset) -> CoreResult<()>;
    async fn upsert_asset(&self, asset: &Asset) -> CoreResult<()>;
    async fn get_asset(&self, id: &str) -> CoreResult<Option<Asset>>;
    async fn get_asset_by_path(&self, node_id: &str, rel_path: &str) -> CoreResult<Option<Asset>>;
    async fn find_assets_by_hash(&self, content_hash: &str) -> CoreResult<Vec<Asset>>;
    async fn update_asset(&self, asset: &Asset) -> CoreResult<bool>;
    async fn delete_asset(&self, id: &str) -> CoreResult<bool>;
    async fn list_assets(&self, filter: &AssetListFilter) -> CoreResult<Vec<Asset>>;
    async fn get_asset_detail(&self, id: &str) -> CoreResult<Option<AssetDetail>>;

    // --- Video Shots ---
    async fn replace_video_shots(&self, asset_id: &str, shots: &[VideoShot]) -> CoreResult<()>;
    async fn upsert_video_shot(&self, shot: &VideoShot) -> CoreResult<()>;
    async fn list_video_shots(&self, asset_id: &str) -> CoreResult<Vec<VideoShot>>;
    async fn delete_video_shots(&self, asset_id: &str) -> CoreResult<u64>;

    // --- 3D Model Views ---
    async fn replace_model_views(&self, asset_id: &str, views: &[ModelView]) -> CoreResult<()>;
    async fn upsert_model_view(&self, view: &ModelView) -> CoreResult<()>;
    async fn list_model_views(&self, asset_id: &str) -> CoreResult<Vec<ModelView>>;

    // --- Generative Asset Lineage ---
    async fn add_lineage(&self, edge: &AssetLineage) -> CoreResult<()>;
    async fn list_lineage_for_output(&self, output_asset_id: &str)
    -> CoreResult<Vec<AssetLineage>>;
    async fn list_lineage_for_source(&self, source_asset_id: &str)
    -> CoreResult<Vec<AssetLineage>>;
    async fn list_recent_lineage(&self, limit: usize) -> CoreResult<Vec<AssetLineage>>;

    // --- Full-Text Search (FTS5) ---
    async fn search_fts(&self, query: &FtsSearchQuery) -> CoreResult<Vec<FtsSearchHit>>;
    async fn reindex_asset_fts(&self, asset_id: &str) -> CoreResult<()>;
}

/// Pluggable vector index backend.
///
/// Every stored and queried vector MUST carry `embedding_model_id` (e.g. `siglip2-base-patch16-naflex-v1`)
/// so edge `SqliteVecStore` (`sqlite-vec`) and cloud `QdrantVectorStore` stay 100% contract-compatible.
#[async_trait]
pub trait VectorStore: Send + Sync {
    async fn upsert_vector(&self, record: &VectorRecord) -> CoreResult<()>;
    async fn upsert_vectors(&self, records: &[VectorRecord]) -> CoreResult<()>;
    async fn search_vectors(
        &self,
        query_embedding: &[f32],
        filter: &VectorSearchFilter,
        limit: usize,
    ) -> CoreResult<Vec<VectorSearchHit>>;
    async fn delete_vector(&self, id: &str) -> CoreResult<bool>;
    async fn delete_vectors_for_asset(&self, asset_id: &str) -> CoreResult<u64>;
    async fn count_vectors(&self, embedding_model_id: &str) -> CoreResult<u64>;
}

/// Crash-resilient persistent job queue for ingest, shot splitting, 3D rendering, embedding, and sync.
#[async_trait]
pub trait JobQueue: Send + Sync {
    async fn enqueue_job(&self, job: &NewJob) -> CoreResult<Job>;
    async fn claim_next_job(&self, allowed_types: Option<&[JobType]>) -> CoreResult<Option<Job>>;
    async fn complete_job(&self, job_id: &str) -> CoreResult<bool>;
    async fn fail_job(&self, job_id: &str, error_msg: &str, retryable: bool) -> CoreResult<Job>;
    async fn cancel_job(&self, job_id: &str) -> CoreResult<bool>;
    async fn requeue_stale_running_jobs(&self, older_than_ms: i64) -> CoreResult<u64>;
    async fn get_job(&self, job_id: &str) -> CoreResult<Option<Job>>;
    async fn list_jobs(
        &self,
        status: Option<JobStatus>,
        asset_id: Option<&str>,
        limit: usize,
    ) -> CoreResult<Vec<Job>>;
}
