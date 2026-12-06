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

fn find_config_in_ancestors(start: &Path, max_depth: usize) -> Option<PathBuf> {
    let mut cur = Some(start);
    for _ in 0..=max_depth {
        let dir = cur?;
        let candidate = dir.join("config.toml");
        if candidate.is_file() {
            return Some(candidate);
        }
        cur = dir.parent();
    }
    None
}

fn find_config_path(app_data_dir: &Path) -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("ATUJII_CONFIG") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }

    let app_cfg = app_data_dir.join("config.toml");
    if app_cfg.is_file() {
        return Some(app_cfg);
    }

    if let Ok(cwd) = std::env::current_dir()
        && let Some(found) = find_config_in_ancestors(&cwd, 6)
    {
        return Some(found);
    }

    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
        && let Some(found) = find_config_in_ancestors(exe_dir, 6)
    {
        return Some(found);
    }

    None
}

fn resolve_relative_str(base_dir: &Path, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return raw.to_string();
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return trimmed.to_string();
    }
    base_dir.join(p).to_string_lossy().into_owned()
}

fn resolve_optional_path(base_dir: &Path, opt: &mut Option<String>, pathlike_only: bool) {
    if let Some(val) = opt.as_mut() {
        let trimmed = val.trim();
        if trimmed.is_empty() {
            return;
        }
        let p = Path::new(trimmed);
        if p.is_absolute() {
            return;
        }
        let is_pathlike = trimmed.contains('/') || trimmed.contains('\\') || base_dir.join(p).exists();
        if !pathlike_only || is_pathlike {
            *val = base_dir.join(p).to_string_lossy().into_owned();
        }
    }
}

fn resolve_config_paths(cfg: &mut NodeConfig, base_dir: &Path) {
    cfg.storage.db_path = resolve_relative_str(base_dir, &cfg.storage.db_path);
    cfg.storage.cache_dir = resolve_relative_str(base_dir, &cfg.storage.cache_dir);
    for root in &mut cfg.storage.watch_roots {
        root.path = resolve_relative_str(base_dir, &root.path);
    }
    cfg.ai.onnx_model_dir = resolve_relative_str(base_dir, &cfg.ai.onnx_model_dir);
    resolve_optional_path(base_dir, &mut cfg.ai.onnx_runtime_dylib_path, true);
    cfg.ai.wd_tagger.model_dir = resolve_relative_str(base_dir, &cfg.ai.wd_tagger.model_dir);
    resolve_optional_path(base_dir, &mut cfg.ai.wd_tagger.model_path, false);
    resolve_optional_path(base_dir, &mut cfg.ai.wd_tagger.tags_csv_path, false);
    resolve_optional_path(base_dir, &mut cfg.tools.blender_worker_script, true);
}

async fn spawn_embedded_node(app_data_dir: PathBuf) -> anyhow::Result<EmbeddedNodeInfo> {
    std::fs::create_dir_all(&app_data_dir)?;

    let mut cfg = if let Some(cfg_path) = find_config_path(&app_data_dir) {
        let mut loaded = NodeConfig::load_from_file(&cfg_path)?;
        if let Some(base_dir) = cfg_path.parent() {
            resolve_config_paths(&mut loaded, base_dir);
        }
        info!(
            config = %cfg_path.display(),
            db_path = %loaded.storage.db_path,
            model_dir = %loaded.ai.onnx_model_dir,
            watch_roots = loaded.storage.watch_roots.len(),
            "loaded config.toml for embedded atujii-node"
        );
        loaded
    } else {
        let mut default_cfg = NodeConfig::default();
        default_cfg.storage.db_path = app_data_dir.join("atujii.db").to_string_lossy().into_owned();
        default_cfg.storage.cache_dir = app_data_dir.join("cache").to_string_lossy().into_owned();
        info!(
            db_path = %default_cfg.storage.db_path,
            "no config.toml found; using Tauri app data directory for embedded atujii-node"
        );
        default_cfg
    };

    if let Some(db_parent) = Path::new(&cfg.storage.db_path).parent()
        && !db_parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(db_parent)?;
    }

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
fn resolve_dropped_directories(paths: Vec<String>) -> Vec<String> {
    let mut dirs: Vec<String> = Vec::new();
    for raw in paths {
        let trimmed = raw.trim();
        let unquoted = trimmed
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| trimmed.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(trimmed)
            .trim();
        if unquoted.is_empty() {
            continue;
        }
        let p = Path::new(unquoted);
        let target_dir = if p.is_dir() {
            p.to_path_buf()
        } else if p.is_file() {
            match p.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
                _ => continue,
            }
        } else {
            continue;
        };

        let dir_str = target_dir.to_string_lossy().into_owned();
        let already = dirs.iter().any(|existing| {
            if cfg!(target_os = "windows") {
                existing.eq_ignore_ascii_case(&dir_str)
            } else {
                existing == &dir_str
            }
        });
        if !already {
            dirs.push(dir_str);
        }
    }
    dirs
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
            resolve_dropped_directories,
            reveal_in_file_manager,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Atujii Studio Tauri v2 application");
}
