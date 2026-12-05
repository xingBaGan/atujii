use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use atujii_ai::{
    AsrProvider, EmbeddingProvider, OpenAiCompatibleAsrProvider, Siglip2OnnxProvider, WdOnnxTagger,
    build_vlm_provider,
};
use atujii_core::SqliteDatabase;
use atujii_indexer::{
    FfmpegVideoPipeline, HybridModel3dPipeline, IncrementalScanner, Model3dPipeline, VideoPipeline,
    discover_tools, run_root_watcher,
};
use atujii_node::server::{bootstrap_node_state, build_router};
use atujii_node::worker::JobWorker;
use atujii_proto::NodeConfig;
use serde::Serialize;
use tauri::{AppHandle, Manager};
use tauri_plugin_dialog::DialogExt;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

#[derive(Debug, Clone, Serialize)]
pub struct EmbeddedNodeInfo {
    pub base_url: String,
    pub bearer_token: Option<String>,
    pub node_id: String,
    pub db_path: String,
    pub cache_dir: String,
    pub host_os: String,
}

static EMBEDDED_NODE: OnceLock<EmbeddedNodeInfo> = OnceLock::new();

async fn spawn_embedded_node(app_data_dir: PathBuf) -> anyhow::Result<EmbeddedNodeInfo> {
    std::fs::create_dir_all(&app_data_dir)?;
    let cfg_path = app_data_dir.join("config.toml");

    let mut cfg = if cfg_path.is_file() {
        NodeConfig::load_from_file(&cfg_path)?
    } else {
        let mut default_cfg = NodeConfig::default();
        default_cfg.storage.db_path = app_data_dir.join("atujii.db").to_string_lossy().into_owned();
        default_cfg.storage.cache_dir = app_data_dir.join("cache").to_string_lossy().into_owned();
        default_cfg
    };

    // Always bind embedded node to an ephemeral localhost port so it never conflicts with standalone daemons
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");
    cfg.node.bind_addr = addr.to_string();
    cfg.node.base_url = Some(base_url.clone());

    let cfg = Arc::new(cfg);
    let tools = discover_tools(&cfg.tools);
    let db = Arc::new(SqliteDatabase::connect_file(&cfg.storage.db_path).await?);
    let vec_ver = db.sqlite_vec_version().await?;
    let node = bootstrap_node_state(&db, &cfg, &tools, &[]).await?;

    let cache_dir = PathBuf::from(&cfg.storage.cache_dir);
    std::fs::create_dir_all(&cache_dir)?;

    let video_pipeline: Arc<dyn VideoPipeline> = Arc::new(FfmpegVideoPipeline::from_tools(&tools));
    let hybrid_3d =
        HybridModel3dPipeline::from_tools(&tools, cfg.tools.blender_worker_script.as_deref());
    let has_blender = hybrid_3d.blender_worker().is_available();
    let blender_worker = hybrid_3d.blender_worker().clone();
    let model3d_pipeline: Arc<dyn Model3dPipeline> = Arc::new(hybrid_3d);

    let embedder: Arc<dyn EmbeddingProvider> = Arc::new(Siglip2OnnxProvider::from_config(&cfg.ai));
    let wd_tagger = Some(Arc::new(WdOnnxTagger::from_ai_config(&cfg.ai)));
    let vlm = build_vlm_provider(&cfg.ai);
    let asr: Arc<dyn AsrProvider> = Arc::new(OpenAiCompatibleAsrProvider::new(cfg.ai.asr.clone()));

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
        vlm,
        asr,
        has_ffmpeg: tools.ffmpeg.is_some() && tools.ffprobe.is_some(),
        has_f3d: tools.f3d.is_some(),
        has_blender,
    };
    tokio::spawn(worker.run_loop(shutdown.clone()));

    if cfg.storage.watch_enabled && !node.root_paths.is_empty() {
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
        tokio::spawn(async move {
            if let Err(err) = run_root_watcher(roots, scanner, debounce, shutdown).await {
                warn!("embedded watcher stopped: {err}");
            }
        });
    }

    let router = build_router(
        cfg.clone(),
        db,
        cache_dir.clone(),
        Some(base_url.clone()),
        video_pipeline,
        model3d_pipeline,
        embedder,
        vec_ver,
    );

    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            warn!("embedded atujii-node stopped: {err}");
        }
    });

    info!(url = %base_url, node_id = %node.id, "embedded atujii-node ready inside Tauri v2 shell");

    Ok(EmbeddedNodeInfo {
        base_url,
        bearer_token: cfg.node.bearer_token.clone(),
        node_id: node.id,
        db_path: cfg.storage.db_path.clone(),
        cache_dir: cfg.storage.cache_dir.clone(),
        host_os: std::env::consts::OS.to_string(),
    })
}

#[tauri::command]
fn get_embedded_node_info() -> Result<EmbeddedNodeInfo, String> {
    EMBEDDED_NODE
        .get()
        .cloned()
        .ok_or_else(|| "embedded atujii-node is still initializing".to_string())
}

/// Ensures a file (local path or remote NAS HTTP URL) is materialized locally as an absolute path
/// so `tauri-plugin-drag` (`plugin:drag|start_drag`) can drag it natively into Jianying / PR / Blender.
#[tauri::command]
async fn prepare_drag_file(
    source_path_or_url: String,
    filename_hint: Option<String>,
    bearer_token: Option<String>,
) -> Result<String, String> {
    if source_path_or_url.starts_with("http://") || source_path_or_url.starts_with("https://") {
        let client = reqwest::Client::new();
        let mut req = client.get(&source_path_or_url);
        if let Some(tok) = bearer_token
            && !tok.trim().is_empty()
        {
            req = req.bearer_auth(tok);
        }
        let bytes = req
            .send()
            .await
            .map_err(|e| format!("failed to fetch remote asset for drag: {e}"))?
            .error_for_status()
            .map_err(|e| format!("remote drag download status error: {e}"))?
            .bytes()
            .await
            .map_err(|e| e.to_string())?;

        let drag_dir = std::env::temp_dir().join("atujii_drag_cache");
        tokio::fs::create_dir_all(&drag_dir)
            .await
            .map_err(|e| e.to_string())?;
        let raw_name = filename_hint.unwrap_or_else(|| format!("{}.bin", uuid::Uuid::now_v7()));
        let safe_name: String = raw_name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' { c } else { '_' })
            .collect();
        let dest = drag_dir.join(safe_name);
        tokio::fs::write(&dest, &bytes)
            .await
            .map_err(|e| e.to_string())?;
        return Ok(dest.to_string_lossy().into_owned());
    }

    let p = Path::new(&source_path_or_url);
    if !p.exists() {
        return Err(format!("local drag file does not exist: {source_path_or_url}"));
    }
    let abs = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    Ok(abs.to_string_lossy().into_owned())
}

#[tauri::command]
async fn pick_directory(app: AppHandle) -> Result<Option<String>, String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    app.dialog().file().pick_folder(move |folder| {
        let _ = tx.send(folder.map(|f| f.to_string()));
    });
    rx.await.map_err(|e| e.to_string())
}

#[tauri::command]
async fn pick_json_file(app: AppHandle) -> Result<Option<(String, String)>, String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    app.dialog()
        .file()
        .add_filter("Legacy images.json", &["json"])
        .pick_file(move |file| {
            let _ = tx.send(file.map(|f| f.to_string()));
        });
    let Some(path) = rx.await.map_err(|e| e.to_string())? else {
        return Ok(None);
    };
    let content = tokio::fs::read_to_string(&path)
        .await
        .map_err(|e| format!("failed to read '{path}': {e}"))?;
    Ok(Some((path, content)))
}

#[tauri::command]
fn reveal_in_file_manager(path: String) -> Result<(), String> {
    let target = Path::new(&path);
    if !target.exists() {
        return Err(format!("path does not exist: {path}"));
    }
    #[cfg(target_os = "macos")]
    let status = std::process::Command::new("open")
        .args(["-R", &path])
        .status();
    #[cfg(target_os = "windows")]
    let status = std::process::Command::new("explorer")
        .arg(format!("/select,{}", path.replace('/', "\\")))
        .status();
    #[cfg(target_os = "linux")]
    let status = {
        let dir = target.parent().unwrap_or(target);
        std::process::Command::new("xdg-open").arg(dir).status()
    };
    status
        .map(|_| ())
        .map_err(|e| format!("failed to reveal file: {e}"))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_drag::init())
        .setup(|app| {
            let data_dir = app
                .path()
                .app_data_dir()
                .unwrap_or_else(|_| PathBuf::from("./data"));

            tauri::async_runtime::block_on(async move {
                match spawn_embedded_node(data_dir).await {
                    Ok(info) => {
                        let _ = EMBEDDED_NODE.set(info);
                    }
                    Err(err) => {
                        warn!("failed to start embedded atujii-node: {err}");
                    }
                }
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_embedded_node_info,
            prepare_drag_file,
            pick_directory,
            pick_json_file,
            reveal_in_file_manager,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Atujii Studio Tauri v2 application");
}
