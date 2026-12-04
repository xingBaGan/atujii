use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use atujii_ai::resolve_execution_provider;
use atujii_core::{FtsSearchQuery, MetadataStore, SqliteDatabase};
use atujii_indexer::discover_tools;
use atujii_mcp::{McpContext, build_streamable_http_service};
use atujii_proto::{
    ATUJII_PROTOCOL_VERSION, AssetSearchHit, Node, NodeConfig, NodeStatus, Space, now_unix_ms,
};
use axum::extract::{Query, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use tower_http::trace::TraceLayer;
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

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
    /// Start the HTTP + Streamable HTTP MCP edge node server
    Serve {
        /// Optional bind address override (e.g. 127.0.0.1:8787 or 0.0.0.0:8787)
        #[arg(long)]
        bind: Option<String>,
    },
    /// Run the MCP server over stdio for local CLI agents
    Stdio,
    /// Inspect local toolchain (ffmpeg, ffprobe, f3d, blender), SQLite/sqlite-vec, and ONNX provider plan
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
    sqlite_vec_version: String,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    protocol_version: &'static str,
    node_id: String,
    owner_id: String,
    embedding_model_id: String,
    gemini_fallback_enabled: bool,
    sqlite_vec_version: String,
}

#[derive(Debug, Deserialize)]
struct RestSearchParams {
    q: String,
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_limit() -> usize {
    10
}

fn load_or_default_config(path: &Path) -> Result<NodeConfig> {
    if path.exists() {
        NodeConfig::load_from_file(path)
            .with_context(|| format!("failed to load config from {}", path.display()))
    } else {
        Ok(NodeConfig::default())
    }
}

async fn bootstrap_node_state(db: &SqliteDatabase, cfg: &NodeConfig) -> Result<Node> {
    // Ensure default `personal` space exists
    if db.get_space("personal").await?.is_none() {
        db.upsert_space(&Space::personal_default()).await?;
    }

    let tools = discover_tools(&cfg.tools);
    let backend = resolve_execution_provider(cfg.ai.execution_provider);
    let has_gpu = backend.fallback_chain.first().copied() != Some("cpu");
    let gpu_backend = has_gpu.then(|| backend.fallback_chain[0].to_string());
    let capabilities = tools.to_capabilities(has_gpu, gpu_backend);

    let node = Node {
        id: cfg.node.id.clone(),
        owner_id: cfg.node.owner_id.clone(),
        name: cfg.node.name.clone(),
        kind: cfg.node.kind,
        base_url: cfg.node.base_url.clone(),
        root_paths: cfg.storage.watch_roots.clone(),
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
            let mem_db = SqliteDatabase::connect_in_memory().await?;
            let vec_ver = mem_db.sqlite_vec_version().await?;

            println!("Atujii Node Doctor");
            println!("  OS / Arch         : {} / {}", std::env::consts::OS, std::env::consts::ARCH);
            println!("  sqlite-vec        : {vec_ver}");
            println!("  Embedding contract: {}", cfg.ai.embedding_model_id);
            println!("  ONNX EP fallback  : {:?}", backend.fallback_chain);
            println!("  Gemini fallback   : {}", if cfg.ai.gemini.enabled { "ENABLED" } else { "disabled (default)" });
            println!("  ffmpeg            : {}", tools.ffmpeg.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "MISSING".into()));
            println!("  ffprobe           : {}", tools.ffprobe.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "MISSING".into()));
            println!("  f3d               : {}", tools.f3d.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "MISSING".into()));
            println!("  blender (optional): {}", tools.blender.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "not installed".into()));
            Ok(())
        }
        Command::Stdio => {
            // MCP stdio owns stdout for JSON-RPC frames; log strictly to stderr.
            init_tracing(true);
            let cfg = load_or_default_config(&cli.config)?;
            let db = Arc::new(SqliteDatabase::connect_file(&cfg.storage.db_path).await?);
            let node = bootstrap_node_state(&db, &cfg).await?;
            let vectors = Arc::new(db.vector_store());

            let ctx = McpContext {
                node_id: node.id,
                owner_id: node.owner_id,
                metadata: db.clone(),
                vectors,
                jobs: db,
            };
            atujii_mcp::serve_stdio(ctx)
                .await
                .map_err(|e| anyhow::anyhow!("MCP stdio server error: {e}"))?;
            Ok(())
        }
        Command::Serve { bind } => {
            init_tracing(false);
            let cfg = Arc::new(load_or_default_config(&cli.config)?);
            let db = Arc::new(SqliteDatabase::connect_file(&cfg.storage.db_path).await?);
            let sqlite_vec_version = db.sqlite_vec_version().await?;
            let node = bootstrap_node_state(&db, &cfg).await?;

            if !node.capabilities.ffmpeg {
                warn!("ffmpeg not found in PATH or config; video indexing/extraction will be unavailable");
            }
            if !node.capabilities.f3d {
                warn!("f3d not found in PATH or config; 3D multi-view/depth rendering will be unavailable");
            }

            let mcp_ctx = McpContext {
                node_id: node.id.clone(),
                owner_id: node.owner_id.clone(),
                metadata: db.clone(),
                vectors: Arc::new(db.vector_store()),
                jobs: db.clone(),
            };
            let mcp_service = build_streamable_http_service(mcp_ctx);

            let state = AppState {
                config: cfg.clone(),
                db,
                sqlite_vec_version,
            };

            let app = Router::new()
                .route("/health", get(health_handler))
                .route("/api/v1/node", get(node_info_handler))
                .route("/api/v1/assets/search", get(rest_search_handler))
                .nest_service("/mcp", mcp_service)
                .layer(middleware::from_fn_with_state(
                    cfg.node.bearer_token.clone(),
                    bearer_auth_middleware,
                ))
                .layer(TraceLayer::new_for_http())
                .with_state(state);

            let addr_str = bind.unwrap_or_else(|| cfg.node.bind_addr.clone());
            let addr: SocketAddr = addr_str
                .parse()
                .with_context(|| format!("invalid bind address '{addr_str}'"))?;

            info!(
                node_id = %node.id,
                owner_id = %node.owner_id,
                bind = %addr,
                db = %cfg.storage.db_path,
                "starting atujii-node (REST + Streamable HTTP MCP at /mcp)"
            );

            let listener = tokio::net::TcpListener::bind(addr).await?;
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                    info!("received shutdown signal, stopping atujii-node");
                })
                .await?;
            Ok(())
        }
    }
}
