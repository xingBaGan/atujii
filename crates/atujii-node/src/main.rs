mod worker;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use atujii_ai::{
    EmbeddingProvider, GeminiFallbackProvider, Siglip2OnnxProvider, VlmProvider,
    resolve_execution_provider,
};
use atujii_core::{FtsSearchQuery, JobQueue, MetadataStore, SqliteDatabase};
use atujii_indexer::{
    DiscoveredTools, F3dModelPipeline, FfmpegVideoPipeline, IncrementalScanner, Model3dPipeline,
    ScanReport, VideoPipeline, discover_tools,
};
use atujii_mcp::{McpContext, build_streamable_http_service};
use atujii_proto::{
    ATUJII_PROTOCOL_VERSION, AssetSearchHit, DEFAULT_SPACE_ID, Job, JobStatus, License, Node,
    NodeConfig, NodeStatus, RootPathRule, Space, Visibility, normalize_rel_path, now_unix_ms,
};
use axum::extract::{Path as AxumPath, Query, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;
use tower_http::trace::TraceLayer;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use crate::worker::JobWorker;

#[derive(Debug, Parser)]
#[command(
    name = "atujii-node",
    version,
    about = "Atujii Zero-UI Edge Node Daemon (Axum + rmcp + SQLite WAL/FTS5/sqlite-vec)"
)]
struct Cli {
    /// Path to config.toml (uses built-in defaults if file does not exist)
    #[arg(short, long, env = "ATUJII_CONFIG", default_value = "config.toml")]
    config: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start the HTTP + Streamable HTTP MCP edge node server + background job worker
    Serve {
        /// Optional bind address override (e.g. 127.0.0.1:8787 or 0.0.0.0:8787)
        #[arg(long)]
        bind: Option<String>,
    },
    /// Run the MCP server over stdio for local CLI agents
    Stdio,
    /// Incrementally scan watched asset roots (BLAKE3 dedup + POSIX paths + enqueue jobs)
    Scan {
        /// Optional ad-hoc directory to scan in addition to config.toml watch_roots
        #[arg(long)]
        root: Option<PathBuf>,
        /// Drain all executable pending jobs immediately after scanning
        #[arg(long)]
        process_jobs: bool,
    },
    /// Inspect local toolchain (ffmpeg, ffprobe, f3d, blender), SQLite/sqlite-vec, and SigLIP 2 ONNX readiness
    Doctor,
    /// Write a starter config.toml file
    InitConfig {
        #[arg(short, long, default_value = "config.toml")]
        output: PathBuf,
        #[arg(long)]
        force: bool,
    },
}

#[derive(Clone)]
struct AppState {
    config: Arc<NodeConfig>,
    db: Arc<SqliteDatabase>,
    cache_dir: PathBuf,
    video_pipeline: Arc<dyn VideoPipeline>,
    sqlite_vec_version: String,
    embedder_ready: bool,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    protocol_version: &'static str,
    node_id: String,
    owner_id: String,
    embedding_model_id: String,
    embedder_ready: bool,
    gemini_fallback_enabled: bool,
    sqlite_vec_version: String,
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

fn load_or_default_config(path: &Path) -> Result<NodeConfig> {
    if path.exists() {
        NodeConfig::load_from_file(path)
            .with_context(|| format!("failed to load config from {}", path.display()))
    } else {
        Ok(NodeConfig::default())
    }
}

async fn bootstrap_node_state(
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
        status: "ok",
        protocol_version: ATUJII_PROTOCOL_VERSION,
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

fn init_tracing(to_stderr: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let builder = tracing_subscriber::fmt().with_env_filter(filter);
    if to_stderr {
        builder.with_writer(std::io::stderr).init();
    } else {
        builder.init();
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::InitConfig { output, force } => {
            if output.exists() && !force {
                anyhow::bail!(
                    "{} already exists (pass --force to overwrite)",
                    output.display()
                );
            }
            let cfg = NodeConfig::default();
            let raw = cfg.to_toml_string()?;
            std::fs::write(&output, raw)?;
            println!("Wrote default config to {}", output.display());
            Ok(())
        }
        Command::Doctor => {
            let cfg = load_or_default_config(&cli.config)?;
            let tools = discover_tools(&cfg.tools);
            let backend = resolve_execution_provider(cfg.ai.execution_provider);
            let embedder = Siglip2OnnxProvider::from_config(&cfg.ai);
            let mem_db = SqliteDatabase::connect_in_memory().await?;
            let vec_ver = mem_db.sqlite_vec_version().await?;

            println!("Atujii Node Doctor");
            println!(
                "  OS / Arch         : {} / {}",
                std::env::consts::OS,
                std::env::consts::ARCH
            );
            println!("  sqlite-vec        : {vec_ver}");
            println!("  Embedding contract: {}", cfg.ai.embedding_model_id);
            println!("  ONNX EP fallback  : {:?}", backend.fallback_chain);
            println!(
                "  SigLIP 2 ONNX     : {}",
                if embedder.is_ready() {
                    "READY".to_string()
                } else {
                    format!(
                        "NOT LOADED ({})",
                        embedder.unavailable_reason().unwrap_or("unknown")
                    )
                }
            );
            println!(
                "  Gemini fallback   : {}",
                if cfg.ai.gemini.enabled {
                    "ENABLED"
                } else {
                    "disabled (default)"
                }
            );
            println!(
                "  ffmpeg            : {}",
                tools
                    .ffmpeg
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "MISSING".into())
            );
            println!(
                "  ffprobe           : {}",
                tools
                    .ffprobe
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "MISSING".into())
            );
            println!(
                "  f3d               : {}",
                tools
                    .f3d
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "MISSING".into())
            );
            println!(
                "  blender (optional): {}",
                tools
                    .blender
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "not installed".into())
            );
            Ok(())
        }
        Command::Scan { root, process_jobs } => {
            init_tracing(false);
            let cfg = load_or_default_config(&cli.config)?;
            let tools = discover_tools(&cfg.tools);
            let db = Arc::new(SqliteDatabase::connect_file(&cfg.storage.db_path).await?);

            let mut extra_roots = Vec::new();
            if let Some(dir) = root {
                extra_roots.push(RootPathRule {
                    path: dir.to_string_lossy().into_owned(),
                    default_space_id: DEFAULT_SPACE_ID.to_string(),
                    default_visibility: Visibility::Private,
                    default_license: License::Private,
                });
            }

            let node = bootstrap_node_state(&db, &cfg, &tools, &extra_roots).await?;
            let video_pipeline: Arc<dyn VideoPipeline> =
                Arc::new(FfmpegVideoPipeline::from_tools(&tools));
            let model3d_pipeline: Arc<dyn Model3dPipeline> =
                Arc::new(F3dModelPipeline::from_tools(&tools));
            let scanner = IncrementalScanner::new(
                node.id.clone(),
                node.owner_id.clone(),
                db.clone(),
                db.clone(),
                Some(video_pipeline.clone()),
            );

            if node.root_paths.is_empty() {
                println!(
                    "No watch_roots configured in {} and no --root passed.",
                    cli.config.display()
                );
                return Ok(());
            }

            for rule in &node.root_paths {
                let rep = scanner.scan_root(rule).await?;
                println!(
                    "Scanned {}: files={} added={} updated={} skipped={} queued_jobs={} errors={}",
                    rep.root_path,
                    rep.scanned_files,
                    rep.added,
                    rep.updated,
                    rep.skipped_unchanged,
                    rep.queued_jobs,
                    rep.errors.len()
                );
            }

            if process_jobs {
                let embedder: Arc<dyn EmbeddingProvider> =
                    Arc::new(Siglip2OnnxProvider::from_config(&cfg.ai));
                let vlm: Arc<dyn VlmProvider> =
                    Arc::new(GeminiFallbackProvider::new(cfg.ai.gemini.clone()));
                let worker = JobWorker {
                    cache_dir: PathBuf::from(&cfg.storage.cache_dir),
                    metadata: db.clone(),
                    vectors: Arc::new(db.vector_store()),
                    jobs: db.clone(),
                    video_pipeline,
                    model3d_pipeline,
                    embedder,
                    vlm,
                    has_ffmpeg: tools.ffmpeg.is_some() && tools.ffprobe.is_some(),
                    has_f3d: tools.f3d.is_some(),
                };
                let mut processed = 0usize;
                while worker.process_one_job().await? {
                    processed += 1;
                }
                println!("Processed {processed} queued jobs.");
            }
            Ok(())
        }
        Command::Stdio => {
            init_tracing(true);
            let cfg = load_or_default_config(&cli.config)?;
            let tools = discover_tools(&cfg.tools);
            let db = Arc::new(SqliteDatabase::connect_file(&cfg.storage.db_path).await?);
            let node = bootstrap_node_state(&db, &cfg, &tools, &[]).await?;

            let ctx = McpContext {
                node_id: node.id,
                owner_id: node.owner_id,
                cache_dir: PathBuf::from(&cfg.storage.cache_dir),
                public_base_url: cfg.node.base_url.clone(),
                metadata: db.clone(),
                vectors: Arc::new(db.vector_store()),
                jobs: db,
                video_pipeline: Arc::new(FfmpegVideoPipeline::from_tools(&tools)),
                model3d_pipeline: Arc::new(F3dModelPipeline::from_tools(&tools)),
                embedder: Arc::new(Siglip2OnnxProvider::from_config(&cfg.ai)),
            };
            atujii_mcp::serve_stdio(ctx)
                .await
                .map_err(|e| anyhow::anyhow!("MCP stdio server error: {e}"))?;
            Ok(())
        }
        Command::Serve { bind } => {
            init_tracing(false);
            let cfg = Arc::new(load_or_default_config(&cli.config)?);
            let tools = discover_tools(&cfg.tools);
            let db = Arc::new(SqliteDatabase::connect_file(&cfg.storage.db_path).await?);
            let sqlite_vec_version = db.sqlite_vec_version().await?;
            let node = bootstrap_node_state(&db, &cfg, &tools, &[]).await?;

            if !node.capabilities.ffmpeg {
                warn!("ffmpeg not found in PATH or config; video indexing/extraction unavailable");
            }
            if !node.capabilities.f3d {
                warn!("f3d not found in PATH or config; 3D multi-view/depth rendering unavailable");
            }

            let cache_dir = PathBuf::from(&cfg.storage.cache_dir);
            std::fs::create_dir_all(&cache_dir)?;

            let video_pipeline: Arc<dyn VideoPipeline> =
                Arc::new(FfmpegVideoPipeline::from_tools(&tools));
            let model3d_pipeline: Arc<dyn Model3dPipeline> =
                Arc::new(F3dModelPipeline::from_tools(&tools));
            let embedder: Arc<dyn EmbeddingProvider> =
                Arc::new(Siglip2OnnxProvider::from_config(&cfg.ai));
            let vlm: Arc<dyn VlmProvider> =
                Arc::new(GeminiFallbackProvider::new(cfg.ai.gemini.clone()));
            let vectors = Arc::new(db.vector_store());

            let addr_str = bind.unwrap_or_else(|| cfg.node.bind_addr.clone());
            let addr: SocketAddr = addr_str
                .parse()
                .with_context(|| format!("invalid bind address '{addr_str}'"))?;
            let public_base_url = cfg
                .node
                .base_url
                .clone()
                .or_else(|| Some(format!("http://{addr}")));

            // Spawn persistent background job worker
            let shutdown = CancellationToken::new();
            let worker = JobWorker {
                cache_dir: cache_dir.clone(),
                metadata: db.clone(),
                vectors: vectors.clone(),
                jobs: db.clone(),
                video_pipeline: video_pipeline.clone(),
                model3d_pipeline: model3d_pipeline.clone(),
                embedder: embedder.clone(),
                vlm,
                has_ffmpeg: tools.ffmpeg.is_some() && tools.ffprobe.is_some(),
                has_f3d: tools.f3d.is_some(),
            };
            let worker_handle = tokio::spawn(worker.run_loop(shutdown.clone()));

            let mcp_ctx = McpContext {
                node_id: node.id.clone(),
                owner_id: node.owner_id.clone(),
                cache_dir: cache_dir.clone(),
                public_base_url,
                metadata: db.clone(),
                vectors,
                jobs: db.clone(),
                video_pipeline: video_pipeline.clone(),
                model3d_pipeline,
                embedder: embedder.clone(),
            };
            let mcp_service = build_streamable_http_service(mcp_ctx);

            let state = AppState {
                config: cfg.clone(),
                db,
                cache_dir,
                video_pipeline,
                sqlite_vec_version,
                embedder_ready: embedder.is_ready(),
            };

            let app = Router::new()
                .route("/health", get(health_handler))
                .route("/api/v1/node", get(node_info_handler))
                .route("/api/v1/assets/search", get(rest_search_handler))
                .route("/api/v1/jobs", get(list_jobs_handler))
                .route("/api/v1/scan", post(trigger_scan_handler))
                .route("/files/cache/{*path}", get(serve_cache_file_handler))
                .nest_service("/mcp", mcp_service)
                .layer(middleware::from_fn_with_state(
                    cfg.node.bearer_token.clone(),
                    bearer_auth_middleware,
                ))
                .layer(TraceLayer::new_for_http())
                .with_state(state);

            info!(
                node_id = %node.id,
                owner_id = %node.owner_id,
                bind = %addr,
                db = %cfg.storage.db_path,
                embedder_ready = embedder.is_ready(),
                "starting atujii-node (REST + /files/cache + Streamable HTTP MCP at /mcp)"
            );

            let listener = tokio::net::TcpListener::bind(addr).await?;
            let shutdown_signal = shutdown.clone();
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = tokio::signal::ctrl_c().await;
                    info!("received shutdown signal, stopping atujii-node");
                    shutdown_signal.cancel();
                })
                .await?;

            shutdown.cancel();
            let _ = worker_handle.await;
            Ok(())
        }
    }
}
