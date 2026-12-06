use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use atujii_ai::{
    AsrProvider, EmbeddingProvider, OpenAiCompatibleAsrProvider, Siglip2OnnxProvider,
    WdOnnxTagger, build_vlm_provider, resolve_execution_provider,
};
use atujii_core::{AssetListFilter, JobQueue, MetadataStore, SqliteDatabase};
use atujii_indexer::{
    BlenderWorker, FfmpegVideoPipeline, HybridModel3dPipeline, IncrementalScanner, Model3dPipeline,
    VideoPipeline, discover_tools, resolve_asset_local_path, run_root_watcher,
};
use atujii_mcp::McpContext;
use atujii_node::migrate::migrate_legacy_images_json;
use atujii_node::server::{bootstrap_node_state, build_router};
use atujii_node::worker::JobWorker;
use atujii_proto::{
    DEFAULT_SPACE_ID, JobType, License, Modality, NewJob, NodeConfig, RootPathRule, Visibility,
};
use clap::{Parser, Subcommand};
use tokio_util::sync::CancellationToken;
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
    /// Start the HTTP + Streamable HTTP MCP edge node server + 7x24 watcher + background job worker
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
        /// Re-enqueue `video_shots` (+ downstream chroma-key/SigLIP 2) for all already-indexed videos
        #[arg(long)]
        reprocess_videos: bool,
        /// Drain all executable pending jobs immediately after scanning
        #[arg(long)]
        process_jobs: bool,
    },
    /// Inspect local toolchain (ffmpeg, ffprobe, f3d, blender), SQLite/sqlite-vec, VLM/ASR, WD Tagger, and SigLIP 2 ONNX readiness
    Doctor,
    /// Batch-tag indexed images using the local WD14 / WD-v3 ONNX tagger and refresh FTS5 index
    TagWd {
        /// Re-tag images that already have tags
        #[arg(long)]
        force: bool,
    },
    /// One-click migration from legacy Electron/PouchDB `images.json` into SQLite WAL + FTS5
    MigrateLegacy {
        /// Path to legacy `images.json`
        #[arg(long)]
        file: PathBuf,
        /// Optional base media directory used to strip absolute paths into POSIX relative paths
        #[arg(long)]
        root: Option<PathBuf>,
    },
    /// Write a starter config.toml file
    InitConfig {
        #[arg(short, long, default_value = "config.toml")]
        output: PathBuf,
        #[arg(long)]
        force: bool,
    },
}

fn load_or_default_config(path: &Path) -> Result<NodeConfig> {
    if path.exists() {
        NodeConfig::load_from_file(path)
            .with_context(|| format!("failed to load config from {}", path.display()))
    } else {
        Ok(NodeConfig::default())
    }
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
            let wd_tagger = WdOnnxTagger::from_ai_config(&cfg.ai);
            let vlm = build_vlm_provider(&cfg.ai);
            let asr = OpenAiCompatibleAsrProvider::new(cfg.ai.asr.clone());
            let blender_worker =
                BlenderWorker::from_tools(&tools, cfg.tools.blender_worker_script.as_deref());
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
                "  WD Tagger ONNX    : {}",
                if !wd_tagger.is_enabled() {
                    "disabled (default)".to_string()
                } else if wd_tagger.is_ready() {
                    format!(
                        "READY ({})",
                        wd_tagger
                            .model_path()
                            .map(|p| p.display().to_string())
                            .unwrap_or_default()
                    )
                } else {
                    format!(
                        "NOT LOADED ({})",
                        wd_tagger.unavailable_reason().unwrap_or("unknown")
                    )
                }
            );
            println!(
                "  VLM captioner     : {} ({})",
                vlm.provider_name(),
                if vlm.is_enabled() { "enabled" } else { "disabled (default)" }
            );
            println!(
                "  ASR alignment     : {}",
                if asr.is_enabled() {
                    format!("enabled ({})", cfg.ai.asr.endpoint)
                } else {
                    "disabled (default)".into()
                }
            );
            println!(
                "  7x24 FS watcher   : {} (debounce {}ms)",
                if cfg.storage.watch_enabled { "enabled" } else { "disabled" },
                cfg.storage.watch_debounce_ms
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
                "  blender (optional): {} (worker ready: {})",
                tools
                    .blender
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "not installed".into()),
                blender_worker.is_available()
            );
            Ok(())
        }
        Command::TagWd { force } => {
            init_tracing(false);
            let cfg = load_or_default_config(&cli.config)?;
            let tools = discover_tools(&cfg.tools);
            let db = Arc::new(SqliteDatabase::connect_file(&cfg.storage.db_path).await?);
            let node = bootstrap_node_state(&db, &cfg, &tools, &[]).await?;

            let tagger = WdOnnxTagger::from_ai_config(&cfg.ai);
            if !tagger.is_ready() {
                anyhow::bail!(
                    "WD Tagger is not ready: {} (enable [ai.wd_tagger] in config.toml and download model files)",
                    tagger.unavailable_reason().unwrap_or("unknown")
                );
            }

            let start = std::time::Instant::now();
            let include_rating = tagger.config().include_rating;
            let mut offset = 0usize;
            let page_size = 500usize;
            let mut tagged = 0usize;
            let mut skipped = 0usize;
            let mut errors = 0usize;

            loop {
                let assets = db
                    .list_assets(&AssetListFilter {
                        node_id: Some(node.id.clone()),
                        modalities: vec![Modality::Image],
                        limit: page_size,
                        offset,
                        ..Default::default()
                    })
                    .await?;
                if assets.is_empty() {
                    break;
                }
                let batch_len = assets.len();
                offset += batch_len;

                for mut asset in assets {
                    if !force && !asset.tags.is_empty() {
                        skipped += 1;
                        continue;
                    }
                    let Some(local_path) = resolve_asset_local_path(&node, &asset.rel_path) else {
                        warn!(rel_path = %asset.rel_path, "image file missing on disk, skipping WD tag");
                        errors += 1;
                        continue;
                    };
                    let bytes = match tokio::fs::read(&local_path).await {
                        Ok(b) => b,
                        Err(err) => {
                            warn!(path = %local_path.display(), "failed to read image: {err}");
                            errors += 1;
                            continue;
                        }
                    };
                    match tagger.tag_image_bytes(&bytes).await {
                        Ok(res) => {
                            let new_tags = res.into_flat_tags(include_rating);
                            if force {
                                asset.tags = new_tags;
                            } else {
                                for t in new_tags {
                                    if !asset.tags.contains(&t) {
                                        asset.tags.push(t);
                                    }
                                }
                            }
                            if let Err(err) = db.update_asset(&asset).await {
                                warn!(asset_id = %asset.id, "failed to save WD tags: {err}");
                                errors += 1;
                            } else {
                                tagged += 1;
                                if tagged.is_multiple_of(100) {
                                    info!(tagged, skipped, errors, "WD tagging progress");
                                }
                            }
                        }
                        Err(err) => {
                            warn!(rel_path = %asset.rel_path, "WD tagger failed: {err}");
                            errors += 1;
                        }
                    }
                }
                if batch_len < page_size {
                    break;
                }
            }

            let elapsed = start.elapsed().as_secs_f64();
            let rate = if elapsed > 0.0 {
                tagged as f64 / elapsed
            } else {
                0.0
            };
            println!(
                "WD tagging complete: tagged={tagged} skipped={skipped} errors={errors} elapsed={elapsed:.2}s ({rate:.1} img/s)"
            );
            Ok(())
        }
        Command::MigrateLegacy { file, root } => {
            init_tracing(false);
            let cfg = load_or_default_config(&cli.config)?;
            let tools = discover_tools(&cfg.tools);
            let db = Arc::new(SqliteDatabase::connect_file(&cfg.storage.db_path).await?);
            let node = bootstrap_node_state(&db, &cfg, &tools, &[]).await?;
            let raw = std::fs::read_to_string(&file)
                .with_context(|| format!("failed to read legacy JSON '{}'", file.display()))?;
            let report = migrate_legacy_images_json(
                db.as_ref(),
                &node.id,
                &node.owner_id,
                &raw,
                root.as_deref(),
            )
            .await?;
            println!(
                "Legacy migration complete: total={} imported={} updated={} skipped={} errors={}",
                report.total,
                report.imported,
                report.updated,
                report.skipped,
                report.errors.len()
            );
            Ok(())
        }
        Command::Scan {
            root,
            reprocess_videos,
            process_jobs,
        } => {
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
            let hybrid_3d =
                HybridModel3dPipeline::from_tools(&tools, cfg.tools.blender_worker_script.as_deref());
            let has_blender = hybrid_3d.blender_worker().is_available();
            let scanner = IncrementalScanner::new(
                node.id.clone(),
                node.owner_id.clone(),
                db.clone(),
                db.clone(),
                Some(video_pipeline.clone()),
            )
            .with_blender_worker(hybrid_3d.blender_worker().clone());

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

            if reprocess_videos {
                let videos = db
                    .list_assets(&AssetListFilter {
                        modalities: vec![Modality::Video],
                        limit: 100_000,
                        ..Default::default()
                    })
                    .await?;
                for video in &videos {
                    db.enqueue_job(&NewJob {
                        asset_id: Some(video.id.clone()),
                        job_type: JobType::VideoShots,
                        priority: 5,
                        max_attempts: 3,
                        payload: None,
                    })
                    .await?;
                }
                println!(
                    "Re-enqueued video_shots (chroma-key + peak-frame + SigLIP 2) for {} video(s).",
                    videos.len()
                );
            }

            if process_jobs {
                let embedder: Arc<dyn EmbeddingProvider> =
                    Arc::new(Siglip2OnnxProvider::from_config(&cfg.ai));
                let wd_tagger = Some(Arc::new(WdOnnxTagger::from_ai_config(&cfg.ai)));
                let vlm = build_vlm_provider(&cfg.ai);
                let asr: Arc<dyn AsrProvider> =
                    Arc::new(OpenAiCompatibleAsrProvider::new(cfg.ai.asr.clone()));
                let model3d_pipeline: Arc<dyn Model3dPipeline> = Arc::new(hybrid_3d);
                let worker = JobWorker {
                    cache_dir: PathBuf::from(&cfg.storage.cache_dir),
                    metadata: db.clone(),
                    vectors: Arc::new(db.vector_store()),
                    jobs: db.clone(),
                    video_pipeline,
                    model3d_pipeline,
                    embedder,
                    wd_tagger,
                    vlm,
                    asr,
                    has_ffmpeg: tools.ffmpeg.is_some() && tools.ffprobe.is_some(),
                    has_f3d: tools.f3d.is_some(),
                    has_blender,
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
            let model3d_pipeline: Arc<dyn Model3dPipeline> = Arc::new(
                HybridModel3dPipeline::from_tools(&tools, cfg.tools.blender_worker_script.as_deref()),
            );

            let ctx = McpContext {
                node_id: node.id,
                owner_id: node.owner_id,
                cache_dir: PathBuf::from(&cfg.storage.cache_dir),
                public_base_url: cfg.node.base_url.clone(),
                metadata: db.clone(),
                vectors: Arc::new(db.vector_store()),
                jobs: db,
                video_pipeline: Arc::new(FfmpegVideoPipeline::from_tools(&tools)),
                model3d_pipeline,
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
            let hybrid_3d =
                HybridModel3dPipeline::from_tools(&tools, cfg.tools.blender_worker_script.as_deref());
            let has_blender = hybrid_3d.blender_worker().is_available();
            let blender_worker = hybrid_3d.blender_worker().clone();
            let model3d_pipeline: Arc<dyn Model3dPipeline> = Arc::new(hybrid_3d);

            let embedder: Arc<dyn EmbeddingProvider> =
                Arc::new(Siglip2OnnxProvider::from_config(&cfg.ai));
            let wd_tagger = Some(Arc::new(WdOnnxTagger::from_ai_config(&cfg.ai)));
            let vlm = build_vlm_provider(&cfg.ai);
            let asr: Arc<dyn AsrProvider> =
                Arc::new(OpenAiCompatibleAsrProvider::new(cfg.ai.asr.clone()));

            let addr_str = bind.unwrap_or_else(|| cfg.node.bind_addr.clone());
            let addr: SocketAddr = addr_str
                .parse()
                .with_context(|| format!("invalid bind address '{addr_str}'"))?;
            let public_base_url = cfg
                .node
                .base_url
                .clone()
                .or_else(|| Some(format!("http://{addr}")));

            let shutdown = CancellationToken::new();
            let worker = JobWorker {
                cache_dir: cache_dir.clone(),
                metadata: db.clone(),
                vectors: Arc::new(db.vector_store()),
                jobs: db.clone(),
                video_pipeline: video_pipeline.clone(),
                model3d_pipeline: model3d_pipeline.clone(),
                embedder: embedder.clone(),
                wd_tagger,
                vlm: vlm.clone(),
                asr: asr.clone(),
                has_ffmpeg: tools.ffmpeg.is_some() && tools.ffprobe.is_some(),
                has_f3d: tools.f3d.is_some(),
                has_blender,
            };
            let worker_handle = tokio::spawn(worker.run_loop(shutdown.clone()));

            // Spawn 7x24 real-time filesystem watcher when enabled and roots are configured
            let watcher_handle = if cfg.storage.watch_enabled && !node.root_paths.is_empty() {
                let scanner = Arc::new(
                    IncrementalScanner::new(
                        node.id.clone(),
                        node.owner_id.clone(),
                        db.clone(),
                        db.clone(),
                        Some(video_pipeline.clone()),
                    )
                    .with_blender_worker(blender_worker),
                );
                let roots = node.root_paths.clone();
                let debounce = cfg.storage.watch_debounce_ms;
                let watch_shutdown = shutdown.clone();
                Some(tokio::spawn(async move {
                    if let Err(err) = run_root_watcher(roots, scanner, debounce, watch_shutdown).await
                    {
                        warn!("filesystem watcher exited with error: {err}");
                    }
                }))
            } else {
                None
            };

            let app = build_router(
                cfg.clone(),
                db,
                cache_dir,
                public_base_url,
                video_pipeline,
                model3d_pipeline,
                embedder.clone(),
                sqlite_vec_version,
            );

            info!(
                node_id = %node.id,
                owner_id = %node.owner_id,
                bind = %addr,
                db = %cfg.storage.db_path,
                embedder_ready = embedder.is_ready(),
                vlm = vlm.provider_name(),
                asr_enabled = asr.is_enabled(),
                watch_enabled = cfg.storage.watch_enabled,
                "starting atujii-node (REST + HTTP 206 Range + /files/cache + Streamable HTTP MCP at /mcp)"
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
            if let Some(wh) = watcher_handle {
                let _ = wh.await;
            }
            Ok(())
        }
    }
}
