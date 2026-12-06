use std::io::SeekFrom;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use atujii_ai::{EmbeddingProvider, resolve_execution_provider};
use atujii_core::{AssetListFilter, FtsSearchQuery, JobQueue, MetadataStore, SqliteDatabase};
use atujii_indexer::{
    DiscoveredTools, IncrementalScanner, Model3dPipeline, ScanReport, VideoPipeline,
    resolve_asset_local_path, root_namespace_prefix,
};
use atujii_mcp::{AtujiiMcpServer, McpContext, build_streamable_http_service};
use atujii_proto::{
    ATUJII_PROTOCOL_VERSION, Asset, AssetLineage, AssetSearchHit, ExtractFrameRequest,
    ExtractFrameResponse, GetAssetDetailRequest, GetAssetDetailResponse, Inspect3dViewsRequest,
    Inspect3dViewsResponse, InspectVideoFramesRequest, InspectVideoFramesResponse, Job, JobStatus,
    License, Modality, ModelViewAngle, Node, NodeConfig, NodeStatus, PathMapping,
    Render3dPassRequest, Render3dPassResponse, RenderPass, ResolvedAssetPaths, RootPathRule,
    SearchAssetsRequest, SearchAssetsResponse, Space, SpaceAccessMode, Visibility,
    normalize_rel_path, now_unix_ms, resolve_mapped_path,
};
use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio_util::io::ReaderStream;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use crate::migrate::{LegacyMigrationReport, migrate_legacy_images_json};

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<NodeConfig>,
    pub db: Arc<SqliteDatabase>,
    pub cache_dir: PathBuf,
    pub public_base_url: Option<String>,
    pub video_pipeline: Arc<dyn VideoPipeline>,
    pub mcp: AtujiiMcpServer,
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
struct ListAssetsParams {
    modality: Option<String>,
    space_id: Option<String>,
    visibility: Option<String>,
    license: Option<String>,
    root_path: Option<String>,
    tag: Option<String>,
    color: Option<String>,
    #[serde(default = "default_color_precision")]
    color_precision: f64,
    min_rating: Option<i32>,
    #[serde(default = "default_gallery_limit")]
    limit: usize,
    #[serde(default)]
    offset: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RootFolderSummary {
    pub path: String,
    pub name: String,
    pub asset_count: usize,
}

#[derive(Debug, Deserialize, Default)]
struct TriggerScanBody {
    root_path: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PatchAssetBody {
    visibility: Option<Visibility>,
    license: Option<License>,
    space_id: Option<String>,
    tags: Option<Vec<String>>,
    rating: Option<i32>,
    ai_summary: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ContactSheetBody {
    start_ms: i64,
    end_ms: i64,
    #[serde(default = "default_grid")]
    grid: String,
}

#[derive(Debug, Deserialize)]
struct ExtractFrameBody {
    timestamp_ms: i64,
    #[serde(default = "default_png")]
    format: String,
}

#[derive(Debug, Deserialize)]
struct Render3dBody {
    #[serde(default = "default_iso")]
    camera_angle: String,
    #[serde(default)]
    pass: RenderPass,
    #[serde(default = "default_render_dim")]
    width: u32,
    #[serde(default = "default_render_dim")]
    height: u32,
}

#[derive(Debug, Deserialize)]
struct CreateSpaceBody {
    id: String,
    name: String,
    #[serde(default)]
    access_mode: SpaceAccessMode,
}

#[derive(Debug, Deserialize)]
struct UpdateNodeRootsBody {
    root_paths: Vec<RootPathRule>,
    path_mappings: Option<Vec<PathMapping>>,
}

#[derive(Debug, Deserialize)]
struct LineageQueryParams {
    #[serde(default = "default_jobs_limit")]
    limit: usize,
}

#[derive(Debug, Deserialize)]
struct LegacyMigrateBody {
    raw_json: String,
    media_root: Option<String>,
}

#[derive(Debug, Deserialize)]
struct JobsQueryParams {
    status: Option<String>,
    #[serde(default = "default_jobs_limit")]
    limit: usize,
}

#[derive(Debug, Deserialize)]
struct ResolvePathsQuery {
    client_id: Option<String>,
    client_os: Option<String>,
}

fn default_limit() -> usize {
    10
}

fn default_gallery_limit() -> usize {
    200
}

fn default_jobs_limit() -> usize {
    50
}

fn default_color_precision() -> f64 {
    0.78
}

fn default_grid() -> String {
    "4x3".to_string()
}

fn default_png() -> String {
    "png".to_string()
}

fn default_iso() -> String {
    "iso".to_string()
}

fn default_render_dim() -> u32 {
    1024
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

    let existing_node = db.get_node(&cfg.node.id).await.ok().flatten();
    let mut roots = if let Some(ref existing) = existing_node {
        // SQLite `nodes.root_paths` is the source of truth once bootstrapped so roots
        // removed in the UI never resurrect from config.toml on the next restart.
        existing.root_paths.clone()
    } else {
        cfg.storage.watch_roots.clone()
    };
    for r in extra_roots {
        let key = normalize_root_cmp_key(&r.path);
        if !roots
            .iter()
            .any(|existing| normalize_root_cmp_key(&existing.path) == key)
        {
            roots.push(r.clone());
        }
    }

    let path_mappings = if let Some(ref existing) = existing_node {
        existing.path_mappings.clone()
    } else {
        cfg.storage.path_mappings.clone()
    };

    let node = Node {
        id: cfg.node.id.clone(),
        owner_id: cfg.node.owner_id.clone(),
        name: cfg.node.name.clone(),
        kind: cfg.node.kind,
        base_url: cfg.node.base_url.clone(),
        root_paths: roots,
        path_mappings,
        capabilities,
        status: NodeStatus::Online,
        last_seen_at: Some(now_unix_ms()),
    };

    db.upsert_node(&node).await?;
    Ok(node)
}

/// Builds the complete Axum router (REST API + HTTP 206 Range stream + SMB paths + `/files/cache` + Streamable HTTP `/mcp`).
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
        public_base_url: public_base_url.clone(),
        metadata: db.clone(),
        vectors: Arc::new(db.vector_store()),
        jobs: db.clone(),
        video_pipeline: video_pipeline.clone(),
        model3d_pipeline,
        embedder: embedder.clone(),
    };
    let mcp_direct = AtujiiMcpServer::new(mcp_ctx.clone());
    let mcp_service = build_streamable_http_service(mcp_ctx);

    let state = AppState {
        config: config.clone(),
        db,
        cache_dir,
        public_base_url,
        video_pipeline,
        mcp: mcp_direct,
        sqlite_vec_version,
        embedder_ready: embedder.is_ready(),
    };

    Router::new()
        .route("/health", get(health_handler))
        .route("/api/v1/node", get(node_info_handler))
        .route("/api/v1/node/roots", put(update_node_roots_handler))
        .route("/api/v1/node/roots/summary", get(roots_summary_handler))
        .route("/api/v1/spaces", get(list_spaces_handler).post(create_space_handler))
        .route("/api/v1/assets", get(list_assets_handler))
        .route("/api/v1/assets/search", get(rest_search_handler))
        .route("/api/v1/assets/search/hybrid", post(hybrid_search_handler))
        .route("/api/v1/assets/{id}", get(get_asset_detail_handler).patch(patch_asset_handler))
        .route("/api/v1/assets/{id}/paths", get(resolve_asset_paths_handler))
        .route("/api/v1/assets/{id}/stream", get(stream_asset_range_handler))
        .route("/api/v1/assets/{id}/thumb", get(serve_asset_thumb_handler))
        .route("/api/v1/assets/{id}/contact-sheet", post(contact_sheet_handler))
        .route("/api/v1/assets/{id}/extract-frame", post(extract_frame_handler))
        .route("/api/v1/assets/{id}/render-3d", post(render_3d_handler))
        .route("/api/v1/assets/{id}/3d-views", get(inspect_3d_views_handler))
        .route("/api/v1/lineage", get(list_lineage_handler))
        .route("/api/v1/jobs", get(list_jobs_handler))
        .route("/api/v1/scan", post(trigger_scan_handler))
        .route("/api/v1/migrate/legacy-json", post(migrate_legacy_json_handler))
        .route("/files/cache/{*path}", get(serve_cache_file_handler))
        .nest_service("/mcp", mcp_service)
        .layer(middleware::from_fn_with_state(
            config.node.bearer_token.clone(),
            bearer_auth_middleware,
        ))
        .layer(
            CorsLayer::permissive()
                .expose_headers([HeaderName::from_static("x-atujii-pruned-assets")]),
        )
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

fn extract_query_token(query: Option<&str>) -> Option<String> {
    let q = query?;
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == "token"
            && !v.is_empty()
        {
            return Some(v.to_string());
        }
    }
    None
}

async fn bearer_auth_middleware(
    State(expected_token): State<Option<String>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(token) = expected_token else {
        return next.run(req).await;
    };

    if req.method() == Method::OPTIONS || req.uri().path() == "/health" {
        return next.run(req).await;
    }

    let provided_header = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));

    if let Some(t) = provided_header
        && t == token
    {
        return next.run(req).await;
    }

    // Allow `?token=` on GET media/cache routes so HTML `<img>` / `<video>` elements work cleanly
    if req.method() == Method::GET
        && let Some(qt) = extract_query_token(req.uri().query())
        && qt == token
    {
        return next.run(req).await;
    }

    (StatusCode::UNAUTHORIZED, "missing or invalid bearer token").into_response()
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

fn sanitize_root_path(raw: &str) -> String {
    let trimmed = raw.trim();
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| trimmed.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(trimmed)
        .trim();
    unquoted.to_string()
}

fn normalize_root_cmp_key(raw: &str) -> String {
    let mut s = sanitize_root_path(raw).replace('\\', "/");
    while s.len() > 1 && s.ends_with('/') {
        s.pop();
    }
    let bytes = s.as_bytes();
    let is_windows_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    if cfg!(target_os = "windows") || is_windows_drive {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

fn root_display_name(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches(['/', '\\']);
    let base = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    if base.is_empty() {
        raw.trim().to_string()
    } else {
        base.to_string()
    }
}

/// Determines whether an asset's stored `rel_path` belongs to `target_root` within `all_roots`.
///
/// - Prefixed multi-root paths (`<folder>@<hash8>/...`) match their exact owning root.
/// - Legacy unprefixed paths belong to `all_roots[0]`.
fn asset_belongs_to_root(rel_path: &str, target_root: &str, all_roots: &[RootPathRule]) -> bool {
    let target_prefix = format!("{}/", root_namespace_prefix(target_root));
    if rel_path.starts_with(&target_prefix) {
        return true;
    }

    // If rel_path explicitly carries another root's prefix, it does not belong to target_root
    let has_other_root_prefix = all_roots.iter().any(|r| {
        let p = format!("{}/", root_namespace_prefix(&r.path));
        rel_path.starts_with(&p)
    });
    if has_other_root_prefix {
        return false;
    }

    // Legacy unprefixed asset -> owned by the primary root (`all_roots[0]`)
    all_roots
        .first()
        .map(|first| normalize_root_cmp_key(&first.path) == normalize_root_cmp_key(target_root))
        .unwrap_or(false)
}

async fn list_all_node_assets(
    db: &SqliteDatabase,
    node_id: &str,
) -> Result<Vec<Asset>, (StatusCode, String)> {
    let mut all = Vec::new();
    let mut offset = 0usize;
    const PAGE: usize = 500;
    loop {
        let batch = db
            .list_assets(&AssetListFilter {
                limit: PAGE,
                offset,
                ..Default::default()
            })
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let fetched = batch.len();
        all.extend(batch.into_iter().filter(|a| a.node_id == node_id));
        if fetched < PAGE {
            break;
        }
        offset += PAGE;
    }
    Ok(all)
}

async fn update_node_roots_handler(
    State(state): State<AppState>,
    Json(body): Json<UpdateNodeRootsBody>,
) -> Result<Response, (StatusCode, String)> {
    let mut node = state
        .db
        .get_node(&state.config.node.id)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| (StatusCode::NOT_FOUND, "local node not registered".to_string()))?;

    let old_roots = node.root_paths.clone();

    let mut cleaned_roots: Vec<RootPathRule> = Vec::with_capacity(body.root_paths.len());
    for mut rule in body.root_paths {
        rule.path = sanitize_root_path(&rule.path);
        if rule.path.is_empty() {
            continue;
        }
        let key = normalize_root_cmp_key(&rule.path);
        let dup = cleaned_roots
            .iter()
            .any(|existing| normalize_root_cmp_key(&existing.path) == key);
        if !dup {
            cleaned_roots.push(rule);
        }
    }

    let removed_roots: Vec<RootPathRule> = old_roots
        .iter()
        .filter(|old| {
            let old_key = normalize_root_cmp_key(&old.path);
            !cleaned_roots
                .iter()
                .any(|cur| normalize_root_cmp_key(&cur.path) == old_key)
        })
        .cloned()
        .collect();

    node.root_paths = cleaned_roots;
    if let Some(mappings) = body.path_mappings {
        node.path_mappings = mappings;
    }
    node.last_seen_at = Some(now_unix_ms());
    state
        .db
        .upsert_node(&node)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    // Cascade-prune indexed records (assets, shots, views, vectors, FTS5, jobs, and proxy caches)
    // belonging to any removed root — NEVER touches original user files on disk.
    let mut pruned_assets = 0usize;
    if !removed_roots.is_empty() {
        let all_assets = list_all_node_assets(&state.db, &node.id).await?;
        for asset in all_assets {
            let owned_by_removed = removed_roots
                .iter()
                .any(|rem| asset_belongs_to_root(&asset.rel_path, &rem.path, &old_roots));
            if owned_by_removed
                && state
                    .db
                    .delete_asset(&asset.id)
                    .await
                    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            {
                pruned_assets += 1;
                let _ =
                    tokio::fs::remove_dir_all(state.cache_dir.join("shots").join(&asset.id)).await;
                let _ =
                    tokio::fs::remove_dir_all(state.cache_dir.join("3d_views").join(&asset.id))
                        .await;
            }
        }
    }

    let mut resp = Json(node).into_response();
    if let Ok(hv) = HeaderValue::from_str(&pruned_assets.to_string()) {
        resp.headers_mut().insert("x-atujii-pruned-assets", hv);
    }
    Ok(resp)
}

async fn roots_summary_handler(
    State(state): State<AppState>,
) -> Result<Json<Vec<RootFolderSummary>>, (StatusCode, String)> {
    let node = state
        .db
        .get_node(&state.config.node.id)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| (StatusCode::NOT_FOUND, "local node not registered".to_string()))?;

    let all_assets = list_all_node_assets(&state.db, &node.id).await?;
    let mut counts = vec![0usize; node.root_paths.len()];

    for asset in &all_assets {
        for (idx, root) in node.root_paths.iter().enumerate() {
            if asset_belongs_to_root(&asset.rel_path, &root.path, &node.root_paths) {
                counts[idx] += 1;
                break;
            }
        }
    }

    let summaries = node
        .root_paths
        .iter()
        .enumerate()
        .map(|(idx, r)| RootFolderSummary {
            path: r.path.clone(),
            name: root_display_name(&r.path),
            asset_count: counts[idx],
        })
        .collect();

    Ok(Json(summaries))
}

async fn list_spaces_handler(
    State(state): State<AppState>,
) -> Result<Json<Vec<Space>>, (StatusCode, String)> {
    state
        .db
        .list_spaces()
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

async fn create_space_handler(
    State(state): State<AppState>,
    Json(body): Json<CreateSpaceBody>,
) -> Result<Json<Space>, (StatusCode, String)> {
    if body.id.trim().is_empty() || body.name.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "space id and name must not be empty".to_string(),
        ));
    }
    let space = Space {
        id: body.id.trim().to_string(),
        name: body.name.trim().to_string(),
        access_mode: body.access_mode,
        created_at: now_unix_ms(),
    };
    state
        .db
        .upsert_space(&space)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(space))
}

fn parse_hex_rgb(hex: &str) -> Option<(f64, f64, f64)> {
    let clean = hex.trim().trim_start_matches('#');
    if clean.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&clean[0..2], 16).ok()? as f64;
    let g = u8::from_str_radix(&clean[2..4], 16).ok()? as f64;
    let b = u8::from_str_radix(&clean[4..6], 16).ok()? as f64;
    Some((r, g, b))
}

/// Euclidean RGB color similarity matching (ported from legacy `isSimilarColor`).
pub fn is_similar_hex_color(a: &str, b: &str, precision: f64) -> bool {
    let Some((r1, g1, b1)) = parse_hex_rgb(a) else {
        return false;
    };
    let Some((r2, g2, b2)) = parse_hex_rgb(b) else {
        return false;
    };
    let dist = ((r1 - r2).powi(2) + (g1 - g2).powi(2) + (b1 - b2).powi(2)).sqrt();
    let max_dist = (3.0_f64 * 255.0_f64.powi(2)).sqrt();
    let sim = 1.0 - (dist / max_dist);
    sim >= precision.clamp(0.1, 1.0)
}

async fn list_assets_handler(
    State(state): State<AppState>,
    Query(params): Query<ListAssetsParams>,
) -> Result<Json<Vec<Asset>>, (StatusCode, String)> {
    let mut filter = AssetListFilter {
        limit: params.limit.clamp(1, 500),
        offset: params.offset,
        ..Default::default()
    };

    if let Some(ref m) = params.modality {
        let parsed = m
            .parse::<Modality>()
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        filter.modalities.push(parsed);
    }
    if let Some(ref sid) = params.space_id {
        filter.space_ids.push(sid.clone());
    }
    if let Some(ref v) = params.visibility {
        let parsed = v
            .parse::<Visibility>()
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        filter.visibilities.push(parsed);
    }
    if let Some(ref l) = params.license {
        let parsed = l
            .parse::<License>()
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        filter.licenses.push(parsed);
    }

    // Overfetch when applying in-memory tag/color/rating/root_path filters
    let has_post_filter = params.tag.is_some()
        || params.color.is_some()
        || params.min_rating.is_some()
        || params.root_path.is_some();
    let requested_limit = filter.limit;
    if has_post_filter {
        filter.limit = if params.root_path.is_some() {
            5000
        } else {
            (requested_limit * 4).min(1000)
        };
    }

    let mut assets = state
        .db
        .list_assets(&filter)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    if let Some(ref root_q) = params.root_path
        && !root_q.trim().is_empty()
        && let Ok(Some(node)) = state.db.get_node(&state.config.node.id).await
    {
        assets.retain(|a| asset_belongs_to_root(&a.rel_path, root_q, &node.root_paths));
    }

    if let Some(ref tag_q) = params.tag {
        let needle = tag_q.trim().to_ascii_lowercase();
        assets.retain(|a| a.tags.iter().any(|t| t.to_ascii_lowercase().contains(&needle)));
    }
    if let Some(ref color_q) = params.color {
        assets.retain(|a| {
            a.dominant_colors
                .iter()
                .any(|c| is_similar_hex_color(c, color_q, params.color_precision))
        });
    }
    if let Some(min_r) = params.min_rating {
        assets.retain(|a| a.rating >= min_r);
    }

    assets.truncate(requested_limit);
    Ok(Json(assets))
}

async fn get_asset_detail_handler(
    State(state): State<AppState>,
    AxumPath(asset_id): AxumPath<String>,
) -> Result<Json<GetAssetDetailResponse>, (StatusCode, String)> {
    state
        .mcp
        .handle_get_asset_detail(GetAssetDetailRequest { asset_id })
        .await
        .map(Json)
        .map_err(|e| (StatusCode::NOT_FOUND, e.message.into_owned()))
}

async fn patch_asset_handler(
    State(state): State<AppState>,
    AxumPath(asset_id): AxumPath<String>,
    Json(body): Json<PatchAssetBody>,
) -> Result<Json<Asset>, (StatusCode, String)> {
    let mut asset = state
        .db
        .get_asset(&asset_id)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| (StatusCode::NOT_FOUND, format!("asset '{asset_id}' not found")))?;

    if let Some(vis) = body.visibility {
        asset.visibility = vis;
    }
    if let Some(lic) = body.license {
        asset.license = lic;
    }
    if let Some(sid) = body.space_id {
        asset.space_id = sid;
    }
    if let Some(tags) = body.tags {
        asset.tags = tags;
    }
    if let Some(rating) = body.rating {
        asset.rating = rating.clamp(0, 5);
    }
    if let Some(summary) = body.ai_summary {
        asset.ai_summary = (!summary.trim().is_empty()).then_some(summary);
    }
    asset.sync_rev += 1;

    state
        .db
        .update_asset(&asset)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(asset))
}

async fn hybrid_search_handler(
    State(state): State<AppState>,
    Json(req): Json<SearchAssetsRequest>,
) -> Result<Json<SearchAssetsResponse>, (StatusCode, String)> {
    state
        .mcp
        .handle_search_assets(req)
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.message.into_owned()))
}

async fn contact_sheet_handler(
    State(state): State<AppState>,
    AxumPath(asset_id): AxumPath<String>,
    Json(body): Json<ContactSheetBody>,
) -> Result<Json<InspectVideoFramesResponse>, (StatusCode, String)> {
    state
        .mcp
        .handle_inspect_video_frames(InspectVideoFramesRequest {
            asset_id,
            start_ms: body.start_ms,
            end_ms: body.end_ms,
            grid: body.grid,
        })
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.message.into_owned()))
}

async fn extract_frame_handler(
    State(state): State<AppState>,
    AxumPath(asset_id): AxumPath<String>,
    Json(body): Json<ExtractFrameBody>,
) -> Result<Json<ExtractFrameResponse>, (StatusCode, String)> {
    state
        .mcp
        .handle_extract_frame(ExtractFrameRequest {
            asset_id,
            timestamp_ms: body.timestamp_ms,
            format: body.format,
        })
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.message.into_owned()))
}

async fn render_3d_handler(
    State(state): State<AppState>,
    AxumPath(asset_id): AxumPath<String>,
    Json(body): Json<Render3dBody>,
) -> Result<Json<Render3dPassResponse>, (StatusCode, String)> {
    state
        .mcp
        .handle_render_3d_pass(Render3dPassRequest {
            asset_id,
            camera_angle: body.camera_angle,
            pass: body.pass,
            width: body.width,
            height: body.height,
        })
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.message.into_owned()))
}

async fn inspect_3d_views_handler(
    State(state): State<AppState>,
    AxumPath(asset_id): AxumPath<String>,
) -> Result<Json<Inspect3dViewsResponse>, (StatusCode, String)> {
    state
        .mcp
        .handle_inspect_3d_views(Inspect3dViewsRequest { asset_id })
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.message.into_owned()))
}

async fn list_lineage_handler(
    State(state): State<AppState>,
    Query(params): Query<LineageQueryParams>,
) -> Result<Json<Vec<AssetLineage>>, (StatusCode, String)> {
    state
        .db
        .list_recent_lineage(params.limit.clamp(1, 200))
        .await
        .map(Json)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

async fn migrate_legacy_json_handler(
    State(state): State<AppState>,
    Json(body): Json<LegacyMigrateBody>,
) -> Result<Json<LegacyMigrationReport>, (StatusCode, String)> {
    let root_path = body.media_root.as_deref().map(Path::new);
    migrate_legacy_images_json(
        state.db.as_ref(),
        &state.config.node.id,
        &state.config.node.owner_id,
        &body.raw_json,
        root_path,
    )
    .await
    .map(Json)
    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))
}

/// Serves a lightweight visual preview for any modality:
/// - `image`: original image bytes
/// - `video`: first shot keyframe proxy PNG (if indexed)
/// - `model_3d`: ISO/Front rendered view proxy PNG (if rendered)
async fn serve_asset_thumb_handler(
    State(state): State<AppState>,
    AxumPath(asset_id): AxumPath<String>,
) -> Response {
    let Ok(Some(asset)) = state.db.get_asset(&asset_id).await else {
        return (StatusCode::NOT_FOUND, "asset not found").into_response();
    };

    let candidate_path: Option<PathBuf> = match asset.modality {
        Modality::Image => state
            .db
            .get_node(&asset.node_id)
            .await
            .ok()
            .flatten()
            .and_then(|node| resolve_asset_local_path(&node, &asset.rel_path)),
        Modality::Video => {
            let preferred_idx = asset
                .extra_meta
                .as_ref()
                .and_then(|m| m.get("chroma_key"))
                .and_then(|c| c.get("best_shot_index"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize);
            state
                .db
                .list_video_shots(&asset.id)
                .await
                .ok()
                .and_then(|shots| {
                    preferred_idx
                        .and_then(|idx| shots.get(idx))
                        .and_then(|s| s.keyframe_proxy_path.as_ref().map(PathBuf::from))
                        .filter(|p| p.is_file())
                        .or_else(|| {
                            shots
                                .into_iter()
                                .find_map(|s| s.keyframe_proxy_path.map(PathBuf::from))
                                .filter(|p| p.is_file())
                        })
                })
        }
        Modality::Model3d => state
            .db
            .list_model_views(&asset.id)
            .await
            .ok()
            .and_then(|views| {
                views
                    .iter()
                    .find(|v| v.view_angle == ModelViewAngle::Iso)
                    .or_else(|| views.first())
                    .map(|v| state.cache_dir.join(&v.proxy_path))
            })
            .filter(|p| p.is_file()),
        Modality::Audio => None,
    };

    let Some(path) = candidate_path else {
        return (StatusCode::NOT_FOUND, "preview thumbnail not available").into_response();
    };
    let Ok(bytes) = tokio::fs::read(&path).await else {
        return (StatusCode::NOT_FOUND, "unable to read thumbnail").into_response();
    };
    let ct = mime_for_path(&path);
    (
        [
            (header::CONTENT_TYPE, ct),
            (header::CACHE_CONTROL, "public, max-age=300"),
        ],
        bytes,
    )
        .into_response()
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

/// Resolves zero-copy SMB mount paths (`path_mappings`) + HTTP 206 streaming URL for an asset.
async fn resolve_asset_paths_handler(
    State(state): State<AppState>,
    AxumPath(asset_id): AxumPath<String>,
    Query(query): Query<ResolvePathsQuery>,
) -> Result<Json<ResolvedAssetPaths>, (StatusCode, String)> {
    let asset = state
        .db
        .get_asset(&asset_id)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| (StatusCode::NOT_FOUND, format!("asset '{asset_id}' not found")))?;

    let node = state
        .db
        .get_node(&asset.node_id)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                format!("node '{}' not found", asset.node_id),
            )
        })?;

    let mapped_local_path = resolve_mapped_path(
        &node.path_mappings,
        query.client_id.as_deref(),
        query.client_os.as_deref(),
        &asset.rel_path,
    )
    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;

    let stream_url = state
        .public_base_url
        .as_deref()
        .map(|base| format!("{}/api/v1/assets/{}/stream", base.trim_end_matches('/'), asset.id));

    Ok(Json(ResolvedAssetPaths {
        asset_id: asset.id,
        node_id: asset.node_id,
        rel_path: asset.rel_path,
        node_status: node.status,
        mapped_local_path,
        stream_url,
    }))
}

/// Parses a single RFC 9110 `Range: bytes=...` header into inclusive `(start, end)` bounds.
pub fn parse_byte_range(header_val: &str, file_len: u64) -> Option<(u64, u64)> {
    if file_len == 0 {
        return None;
    }
    let spec = header_val.trim().strip_prefix("bytes=")?;
    let first = spec.split(',').next()?.trim();
    let (start_s, end_s) = first.split_once('-')?;

    if start_s.is_empty() {
        let suffix: u64 = end_s.trim().parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = file_len.saturating_sub(suffix);
        return Some((start, file_len - 1));
    }

    let start: u64 = start_s.trim().parse().ok()?;
    if start >= file_len {
        return None;
    }
    let end = if end_s.trim().is_empty() {
        file_len - 1
    } else {
        end_s.trim().parse::<u64>().ok()?.min(file_len - 1)
    };
    if end < start {
        return None;
    }
    Some((start, end))
}

fn mime_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "mp4" | "m4v" => "video/mp4",
        "mov" => "video/quicktime",
        "webm" => "video/webm",
        "mkv" => "video/x-matroska",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "glb" => "model/gltf-binary",
        "gltf" => "model/gltf+json",
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        _ => "application/octet-stream",
    }
}

/// Zero-copy streaming HTTP `206 Partial Content` Range media proxy for remote / LAN video playback.
async fn stream_asset_range_handler(
    State(state): State<AppState>,
    AxumPath(asset_id): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let Ok(Some(asset)) = state.db.get_asset(&asset_id).await else {
        return (StatusCode::NOT_FOUND, "asset not found").into_response();
    };
    let Ok(Some(node)) = state.db.get_node(&asset.node_id).await else {
        return (StatusCode::NOT_FOUND, "hosting node not found").into_response();
    };
    let Some(local_path) = resolve_asset_local_path(&node, &asset.rel_path) else {
        return (StatusCode::NOT_FOUND, "backing media file not found on node").into_response();
    };

    let Ok(mut file) = tokio::fs::File::open(&local_path).await else {
        return (StatusCode::NOT_FOUND, "unable to open backing media file").into_response();
    };
    let Ok(meta) = file.metadata().await else {
        return (StatusCode::INTERNAL_SERVER_ERROR, "unable to stat file").into_response();
    };
    let file_len = meta.len();
    let content_type = mime_for_path(&local_path);

    if let Some(range_hdr) = headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
    {
        let Some((start, end)) = parse_byte_range(range_hdr, file_len) else {
            let mut resp =
                (StatusCode::RANGE_NOT_SATISFIABLE, "range not satisfiable").into_response();
            if let Ok(hv) = HeaderValue::from_str(&format!("bytes */{file_len}")) {
                resp.headers_mut().insert(header::CONTENT_RANGE, hv);
            }
            return resp;
        };

        let chunk_len = end - start + 1;
        if file.seek(SeekFrom::Start(start)).await.is_err() {
            return (StatusCode::INTERNAL_SERVER_ERROR, "file seek failed").into_response();
        }
        let limited = file.take(chunk_len);
        let stream = ReaderStream::new(limited);

        return Response::builder()
            .status(StatusCode::PARTIAL_CONTENT)
            .header(header::CONTENT_TYPE, content_type)
            .header(header::ACCEPT_RANGES, "bytes")
            .header(header::CONTENT_LENGTH, chunk_len.to_string())
            .header(
                header::CONTENT_RANGE,
                format!("bytes {start}-{end}/{file_len}"),
            )
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let stream = ReaderStream::new(file);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, file_len.to_string())
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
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
    body: Option<Json<TriggerScanBody>>,
) -> Result<Json<Vec<ScanReport>>, (StatusCode, String)> {
    // Prefer live roots from SQLite `nodes` table so UI-added roots scan immediately
    let mut roots = state
        .db
        .get_node(&state.config.node.id)
        .await
        .ok()
        .flatten()
        .map(|n| n.root_paths)
        .unwrap_or_else(|| state.config.storage.watch_roots.clone());

    if let Some(Json(payload)) = body
        && let Some(target_root) = payload.root_path
        && !target_root.trim().is_empty()
    {
        let target_key = normalize_root_cmp_key(&target_root);
        roots.retain(|r| normalize_root_cmp_key(&r.path) == target_key);
    }

    let scanner = IncrementalScanner::new(
        state.config.node.id.clone(),
        state.config.node.owner_id.clone(),
        state.db.clone(),
        state.db.clone(),
        Some(state.video_pipeline.clone()),
    );

    let mut reports = Vec::new();
    for rule in &roots {
        match scanner.scan_root(rule).await {
            Ok(rep) => reports.push(rep),
            Err(err) => reports.push(ScanReport {
                root_path: rule.path.clone(),
                errors: vec![err.to_string()],
                ..Default::default()
            }),
        }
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
    let content_type = mime_for_path(&full);
    ([(header::CONTENT_TYPE, content_type)], bytes).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rfc9110_byte_ranges() {
        assert_eq!(parse_byte_range("bytes=0-99", 1000), Some((0, 99)));
        assert_eq!(parse_byte_range("bytes=500-", 1000), Some((500, 999)));
        assert_eq!(parse_byte_range("bytes=-200", 1000), Some((800, 999)));
        assert_eq!(parse_byte_range("bytes=0-9999", 1000), Some((0, 999)));
        assert_eq!(parse_byte_range("bytes=1000-1200", 1000), None);
        assert_eq!(parse_byte_range("bytes=500-400", 1000), None);
    }

    #[test]
    fn matches_similar_hex_colors() {
        assert!(is_similar_hex_color("#FF2A85", "#F83080", 0.9));
        assert!(!is_similar_hex_color("#000000", "#FFFFFF", 0.5));
    }

    #[test]
    fn root_ownership_separates_prefixed_and_legacy_assets() {
        let roots = vec![
            RootPathRule {
                path: "K:/dataset/animesfw".to_string(),
                default_space_id: "personal".to_string(),
                default_visibility: Visibility::Private,
                default_license: License::Private,
            },
            RootPathRule {
                path: "E:/memes/greenscreen".to_string(),
                default_space_id: "personal".to_string(),
                default_visibility: Visibility::Private,
                default_license: License::Private,
            },
        ];

        let meme_rel = format!("{}/cat.mp4", root_namespace_prefix("E:/memes/greenscreen"));
        // Legacy unprefixed asset belongs ONLY to primary root[0]
        assert!(asset_belongs_to_root("girl_01.png", "K:/dataset/animesfw", &roots));
        assert!(!asset_belongs_to_root("girl_01.png", "E:/memes/greenscreen", &roots));
        // Prefixed asset belongs ONLY to root[1]
        assert!(!asset_belongs_to_root(&meme_rel, "K:/dataset/animesfw", &roots));
        assert!(asset_belongs_to_root(&meme_rel, "E:/memes/greenscreen", &roots));
    }

    #[tokio::test]
    async fn bootstrap_does_not_resurrect_ui_deleted_roots() {
        let db = SqliteDatabase::connect_in_memory().await.unwrap();
        let mut cfg = NodeConfig::default();
        cfg.storage.watch_roots = vec![RootPathRule {
            path: "K:/dataset/animesfw".to_string(),
            default_space_id: "personal".to_string(),
            default_visibility: Visibility::Private,
            default_license: License::Private,
        }];
        let tools = DiscoveredTools::default();

        // First boot seeds from config.toml
        let n1 = bootstrap_node_state(&db, &cfg, &tools, &[]).await.unwrap();
        assert_eq!(n1.root_paths.len(), 1);

        // User removes the root in UI
        let mut updated = n1;
        updated.root_paths.clear();
        db.upsert_node(&updated).await.unwrap();

        // Next boot must keep root_paths empty rather than resurrecting config.toml's deleted root
        let n2 = bootstrap_node_state(&db, &cfg, &tools, &[]).await.unwrap();
        assert!(n2.root_paths.is_empty());
    }
}
