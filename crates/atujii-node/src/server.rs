use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use atujii_ai::{EmbeddingProvider, resolve_execution_provider};
use atujii_core::{FtsSearchQuery, JobQueue, MetadataStore, SqliteDatabase};
use atujii_indexer::{
    DiscoveredTools, IncrementalScanner, Model3dPipeline, ScanReport, VideoPipeline,
};
use atujii_mcp::{McpContext, build_streamable_http_service};
use atujii_proto::{
    ATUJII_PROTOCOL_VERSION, AssetSearchHit, Job, JobStatus, Node, NodeConfig, NodeStatus,
    RootPathRule, Space, normalize_rel_path, now_unix_ms,
};
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tower_http::trace::TraceLayer;

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<NodeConfig>,
    pub db: Arc<SqliteDatabase>,
    pub cache_dir: PathBuf,
    pub video_pipeline: Arc<dyn VideoPipeline>,
    pub sqlite_vec_version: String,
    pub embedder_ready: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub protocol_version: String,
    pub node_id: String,
    pub owner_id: String,
    pub embedding_model_id: String,
    pub embedder_ready: bool,
    pub gemini_fallback_enabled: bool,
    pub sqlite_vec_version: String,
}

#[derive(Debug, Deserialize)]
struct RestSearchParams {
    q: String,
    #[serde(default = "default_limit")]
    limit: usize,
}

#[derive(Debug, Deserialize)]
struct JobsQueryParams {
    status: Option<String>,
    #[serde(default = "default_jobs_limit")]
    limit: usize,
}

fn default_limit() -> usize {
    10
}

fn default_jobs_limit() -> usize {
    50
}

/// Ensures the default `personal` space and local `Node` record exist with probed capabilities.
pub async fn bootstrap_node_state(
    db: &SqliteDatabase,
    cfg: &NodeConfig,
    tools: &DiscoveredTools,
    extra_roots: &[RootPathRule],
) -> Result<Node> {
    if db.get_space("personal").await?.is_none() {
        db.upsert_space(&Space::personal_default()).await?;
    }

    let backend = resolve_execution_provider(cfg.ai.execution_provider);
    let has_gpu = backend.fallback_chain.first().copied() != Some("cpu");
    let gpu_backend = has_gpu.then(|| backend.fallback_chain[0].to_string());
    let capabilities = tools.to_capabilities(has_gpu, gpu_backend);

    let mut roots = cfg.storage.watch_roots.clone();
    for r in extra_roots {
        if !roots.iter().any(|existing| existing.path == r.path) {
            roots.push(r.clone());
        }
    }

    let node = Node {
        id: cfg.node.id.clone(),
        owner_id: cfg.node.owner_id.clone(),
        name: cfg.node.name.clone(),
        kind: cfg.node.kind,
        base_url: cfg.node.base_url.clone(),
        root_paths: roots,
        path_mappings: cfg.storage.path_mappings.clone(),
        capabilities,
        status: NodeStatus::Online,
        last_seen_at: Some(now_unix_ms()),
    };

    db.upsert_node(&node).await?;
    Ok(node)
}

/// Builds the complete Axum router (REST API + `/files/cache` + Streamable HTTP `/mcp` + optional Bearer Auth).
#[allow(clippy::too_many_arguments)]
pub fn build_router(
    config: Arc<NodeConfig>,
    db: Arc<SqliteDatabase>,
    cache_dir: PathBuf,
    public_base_url: Option<String>,
    video_pipeline: Arc<dyn VideoPipeline>,
    model3d_pipeline: Arc<dyn Model3dPipeline>,
    embedder: Arc<dyn EmbeddingProvider>,
    sqlite_vec_version: String,
) -> Router {
    let mcp_ctx = McpContext {
        node_id: config.node.id.clone(),
        owner_id: config.node.owner_id.clone(),
        cache_dir: cache_dir.clone(),
        public_base_url,
        metadata: db.clone(),
        vectors: Arc::new(db.vector_store()),
        jobs: db.clone(),
        video_pipeline: video_pipeline.clone(),
        model3d_pipeline,
        embedder: embedder.clone(),
    };
    let mcp_service = build_streamable_http_service(mcp_ctx);

    let state = AppState {
        config: config.clone(),
        db,
        cache_dir,
        video_pipeline,
        sqlite_vec_version,
        embedder_ready: embedder.is_ready(),
    };

    Router::new()
        .route("/health", get(health_handler))
        .route("/api/v1/node", get(node_info_handler))
        .route("/api/v1/assets/search", get(rest_search_handler))
        .route("/api/v1/jobs", get(list_jobs_handler))
        .route("/api/v1/scan", post(trigger_scan_handler))
        .route("/files/cache/{*path}", get(serve_cache_file_handler))
        .nest_service("/mcp", mcp_service)
        .layer(middleware::from_fn_with_state(
            config.node.bearer_token.clone(),
            bearer_auth_middleware,
        ))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

async fn bearer_auth_middleware(
    State(expected_token): State<Option<String>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(token) = expected_token else {
        return next.run(req).await;
    };

    if req.uri().path() == "/health" {
        return next.run(req).await;
    }

    let provided = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));

    match provided {
        Some(t) if t == token => next.run(req).await,
        _ => (StatusCode::UNAUTHORIZED, "missing or invalid bearer token").into_response(),
    }
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
        protocol_version: ATUJII_PROTOCOL_VERSION.to_string(),
        node_id: state.config.node.id.clone(),
        owner_id: state.config.node.owner_id.clone(),
        embedding_model_id: state.config.ai.embedding_model_id.clone(),
        embedder_ready: state.embedder_ready,
        gemini_fallback_enabled: state.config.ai.gemini.enabled,
        sqlite_vec_version: state.sqlite_vec_version.clone(),
    })
}

async fn node_info_handler(
    State(state): State<AppState>,
) -> Result<Json<Node>, (StatusCode, String)> {
    state
        .db
        .get_node(&state.config.node.id)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map(Json)
        .ok_or_else(|| (StatusCode::NOT_FOUND, "local node not registered".to_string()))
}

async fn rest_search_handler(
    State(state): State<AppState>,
    Query(params): Query<RestSearchParams>,
) -> Result<Json<Vec<AssetSearchHit>>, (StatusCode, String)> {
    let q = FtsSearchQuery::new(params.q, params.limit.clamp(1, 50));
    let hits = state
        .db
        .search_fts(&q)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let items = hits
        .into_iter()
        .map(|h| AssetSearchHit {
            asset_id: h.asset.id,
            node_id: h.asset.node_id,
            owner_id: h.asset.owner_id,
            space_id: h.asset.space_id,
            visibility: h.asset.visibility,
            license: h.asset.license,
            node_status: h.node_status,
            modality: h.asset.modality,
            rel_path: h.asset.rel_path,
            score: h.score,
            matched_shot_id: None,
            start_ms: None,
            end_ms: None,
            timestamp_ms: None,
            view_angle: None,
            summary: h.asset.ai_summary,
            snippet: h.snippet,
            width: h.asset.width,
            height: h.asset.height,
            duration_ms: h.asset.duration_ms,
        })
        .collect();

    Ok(Json(items))
}

async fn list_jobs_handler(
    State(state): State<AppState>,
    Query(params): Query<JobsQueryParams>,
) -> Result<Json<Vec<Job>>, (StatusCode, String)> {
    let status = match params.status {
        Some(ref s) => Some(
            s.parse::<JobStatus>()
                .map_err(|e| (StatusCode::BAD_REQUEST, e))?,
        ),
        None => None,
    };
    let jobs = state
        .db
        .list_jobs(status, None, params.limit.clamp(1, 200))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(jobs))
}

async fn trigger_scan_handler(
    State(state): State<AppState>,
) -> Result<Json<Vec<ScanReport>>, (StatusCode, String)> {
    let scanner = IncrementalScanner::new(
        state.config.node.id.clone(),
        state.config.node.owner_id.clone(),
        state.db.clone(),
        state.db.clone(),
        Some(state.video_pipeline.clone()),
    );

    let mut reports = Vec::new();
    for rule in &state.config.storage.watch_roots {
        let rep = scanner
            .scan_root(rule)
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        reports.push(rep);
    }
    Ok(Json(reports))
}

async fn serve_cache_file_handler(
    State(state): State<AppState>,
    AxumPath(rel): AxumPath<String>,
) -> Response {
    let Ok(safe_rel) = normalize_rel_path(&rel) else {
        return (StatusCode::BAD_REQUEST, "invalid cache path").into_response();
    };
    let mut full = state.cache_dir.clone();
    for seg in safe_rel.split('/') {
        full.push(seg);
    }
    let Ok(bytes) = tokio::fs::read(&full).await else {
        return (StatusCode::NOT_FOUND, "cached file not found").into_response();
    };
    let content_type = match full.extension().and_then(|e| e.to_str()) {
        Some("png") => "image/png",
        Some("webp") => "image/webp",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("mp4") => "video/mp4",
        _ => "application/octet-stream",
    };
    ([(header::CONTENT_TYPE, content_type)], bytes).into_response()
}
