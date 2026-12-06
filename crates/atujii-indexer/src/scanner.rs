use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use atujii_core::{JobQueue, MetadataStore};
use atujii_proto::{
    Asset, JobType, Modality, NewJob, Node, RootPathRule, join_posix_to_os, new_uuid_v7,
    normalize_rel_path, now_unix_ms,
};
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};
use walkdir::WalkDir;

use crate::blender::BlenderWorker;
use crate::image_meta::extract_image_metadata;
use crate::model3d::inspect_model3d_metadata;
use crate::pipeline::{IndexerError, VideoPipeline};

/// Classifies a file extension (case-insensitive, with or without leading dot) into an Atujii `Modality`.
pub fn classify_modality(ext: &str) -> Option<Modality> {
    let normalized = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    match normalized.as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "avif" | "bmp" | "tif" | "tiff" | "exr" | "hdr" => {
            Some(Modality::Image)
        }
        "mp4" | "mov" | "mkv" | "webm" | "avi" | "mxf" | "m4v" | "ts" => Some(Modality::Video),
        "glb" | "gltf" | "fbx" | "obj" | "usd" | "usda" | "usdc" | "usdz" | "stl" | "ply"
        | "blend" => Some(Modality::Model3d),
        "wav" | "mp3" | "flac" | "ogg" | "aac" | "m4a" => Some(Modality::Audio),
        _ => None,
    }
}

/// Computes a streaming BLAKE3 hex digest for a file without loading it fully into memory.
pub fn hash_file_blake3(path: &Path) -> io::Result<String> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }

    Ok(hasher.finalize().to_hex().to_string())
}

/// Normalizes a root directory path string for deterministic hashing and cross-call equality.
fn normalize_root_key(root_path: &str) -> String {
    let mut s = root_path.trim().replace('\\', "/");
    while s.len() > 1 && s.ends_with('/') {
        // Keep bare POSIX root "/" or Windows drive root "D:/" -> "D:"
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

/// Computes a deterministic, human-readable, collision-free POSIX namespace segment
/// (`<folder>@<blake3_8hex>`) for a watch root directory so multiple watch roots on the
/// same node can contain identically named files without colliding on `UNIQUE(node_id, rel_path)`.
pub fn root_namespace_prefix(root_path: &str) -> String {
    let key = normalize_root_key(root_path);
    let digest = blake3::hash(key.as_bytes()).to_hex();
    let short_hash = &digest[..8];

    let trimmed = root_path.trim().trim_end_matches(['/', '\\']);
    let raw_name = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("root")
        .trim_end_matches(':');

    let mut clean: String = raw_name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed_clean = clean.trim_matches(['_', '.']);
    if trimmed_clean.is_empty() {
        clean = "root".to_string();
    } else if trimmed_clean.len() != clean.len() {
        clean = trimmed_clean.to_string();
    }

    format!("{clean}@{short_hash}")
}

fn roots_match(a: &str, b: &str) -> bool {
    normalize_root_key(a) == normalize_root_key(b)
}

/// Resolves a stored POSIX `rel_path` back into an existing OS-native local path across a node's `root_paths`.
///
/// Supports both root-prefixed multi-root paths (`<folder>@<hash8>/sub/file.png`) and legacy
/// unprefixed single-root paths (`sub/file.png`).
pub fn resolve_asset_local_path(node: &Node, rel_path: &str) -> Option<PathBuf> {
    if let Some((prefix, inner_rel)) = rel_path.split_once('/') {
        for root in &node.root_paths {
            if root_namespace_prefix(&root.path) == prefix {
                if let Ok(candidate) = join_posix_to_os(Path::new(&root.path), inner_rel)
                    && candidate.is_file()
                {
                    return Some(candidate);
                }
                // Prefix unambiguously identified this root; do not return a same-named file from another root
                return None;
            }
        }
    }

    for root in &node.root_paths {
        if let Ok(candidate) = join_posix_to_os(Path::new(&root.path), rel_path)
            && candidate.is_file()
        {
            return Some(candidate);
        }
    }
    None
}

fn should_skip_entry(name: &str) -> bool {
    name.starts_with('.')
        || name.eq_ignore_ascii_case("@eaDir")
        || name.eq_ignore_ascii_case("$RECYCLE.BIN")
        || name.eq_ignore_ascii_case("System Volume Information")
        || name.eq_ignore_ascii_case("Thumbs.db")
}

/// Computes canonical POSIX `rel_path` for `path` relative to `root_dir`, handling macOS
/// `/var` -> `/private/var` symlinks even after the target file has already been deleted.
fn strip_root_to_posix(root_dir: &Path, path: &Path) -> Result<String, IndexerError> {
    let rel: PathBuf = if let Ok(r) = path.strip_prefix(root_dir) {
        r.to_path_buf()
    } else {
        let canon_root = root_dir
            .canonicalize()
            .unwrap_or_else(|_| root_dir.to_path_buf());
        if let Ok(r) = path.strip_prefix(&canon_root) {
            r.to_path_buf()
        } else if let Ok(canon_path) = path.canonicalize() {
            canon_path
                .strip_prefix(&canon_root)
                .map(Path::to_path_buf)
                .map_err(|e| IndexerError::InvalidInput(format!("{}: {e}", path.display())))?
        } else if let (Some(parent), Some(fname)) = (path.parent(), path.file_name()) {
            let canon_parent = parent
                .canonicalize()
                .unwrap_or_else(|_| parent.to_path_buf());
            canon_parent
                .join(fname)
                .strip_prefix(&canon_root)
                .map(Path::to_path_buf)
                .map_err(|e| IndexerError::InvalidInput(format!("{}: {e}", path.display())))?
        } else {
            return Err(IndexerError::InvalidInput(format!(
                "path '{}' is outside root '{}'",
                path.display(),
                root_dir.display()
            )));
        }
    };
    let rel_str = rel.to_string_lossy();
    normalize_rel_path(&rel_str).map_err(|e| IndexerError::InvalidInput(e.to_string()))
}

/// Outcome of single-file incremental ingestion (used by both `scan_root` and 7x24 `watcher`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SingleFileOutcome {
    Ignored,
    SkippedUnchanged,
    Added { asset_id: String, queued_jobs: usize },
    Updated { asset_id: String, queued_jobs: usize },
}

/// Summary returned by an incremental root scan pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanReport {
    pub root_path: String,
    pub scanned_files: usize,
    pub added: usize,
    pub updated: usize,
    pub skipped_unchanged: usize,
    pub queued_jobs: usize,
    pub errors: Vec<String>,
}

/// Cross-platform incremental directory scanner (BLAKE3 dedup + POSIX relative paths + persistent job enqueueing).
#[derive(Clone)]
pub struct IncrementalScanner {
    node_id: String,
    owner_id: String,
    metadata: Arc<dyn MetadataStore>,
    jobs: Arc<dyn JobQueue>,
    video_pipeline: Option<Arc<dyn VideoPipeline>>,
    blender_worker: Option<BlenderWorker>,
}

impl IncrementalScanner {
    pub fn new(
        node_id: impl Into<String>,
        owner_id: impl Into<String>,
        metadata: Arc<dyn MetadataStore>,
        jobs: Arc<dyn JobQueue>,
        video_pipeline: Option<Arc<dyn VideoPipeline>>,
    ) -> Self {
        Self {
            node_id: node_id.into(),
            owner_id: owner_id.into(),
            metadata,
            jobs,
            video_pipeline,
            blender_worker: None,
        }
    }

    pub fn with_blender_worker(mut self, worker: BlenderWorker) -> Self {
        self.blender_worker = Some(worker);
        self
    }

    /// Resolves the canonical stored `rel_path` for `inner_rel` under `rule`.
    ///
    /// - Single-root nodes keep clean unprefixed relative paths (`clips/a.mp4`) for backwards
    ///   compatibility and simple SMB mappings.
    /// - Multi-root nodes isolate every root with `<folder>@<hash8>/clips/a.mp4`, while preserving
    ///   any pre-existing legacy unprefixed record on `root_paths[0]` so adding a 2nd root never
    ///   duplicates already-indexed assets.
    async fn resolve_storage_rel_path(
        &self,
        rule: &RootPathRule,
        inner_rel: &str,
    ) -> Result<(String, Option<Asset>), IndexerError> {
        let node = self.metadata.get_node(&self.node_id).await?;
        let is_multi_root = node
            .as_ref()
            .map(|n| n.root_paths.len() > 1)
            .unwrap_or(false);

        let prefixed = format!("{}/{}", root_namespace_prefix(&rule.path), inner_rel);
        if let Some(existing) = self
            .metadata
            .get_asset_by_path(&self.node_id, &prefixed)
            .await?
        {
            return Ok((prefixed, Some(existing)));
        }

        if !is_multi_root {
            let existing = self.metadata.get_asset_by_path(&self.node_id, inner_rel).await?;
            return Ok((inner_rel.to_string(), existing));
        }

        // Preserve legacy unprefixed records previously scanned when only the 1st root existed
        let is_primary_root = node
            .as_ref()
            .and_then(|n| n.root_paths.first())
            .map(|first| roots_match(&first.path, &rule.path))
            .unwrap_or(false);
        if is_primary_root
            && let Some(legacy) = self.metadata.get_asset_by_path(&self.node_id, inner_rel).await?
        {
            return Ok((inner_rel.to_string(), Some(legacy)));
        }

        Ok((prefixed, None))
    }

    /// Incrementally ingests or updates a single file under `rule`, enqueuing downstream jobs if changed.
    pub async fn ingest_single_file(
        &self,
        rule: &RootPathRule,
        path: &Path,
    ) -> Result<SingleFileOutcome, IndexerError> {
        if !path.is_file() {
            return Ok(SingleFileOutcome::Ignored);
        }

        let Some(ext_raw) = path.extension().and_then(|e| e.to_str()) else {
            return Ok(SingleFileOutcome::Ignored);
        };
        let Some(modality) = classify_modality(ext_raw) else {
            return Ok(SingleFileOutcome::Ignored);
        };
        let ext = ext_raw.to_ascii_lowercase();

        let root_dir = Path::new(&rule.path);
        let inner_rel = strip_root_to_posix(root_dir, path)?;
        // Only apply hidden/system skip rules to segments INSIDE `root_dir`, never ancestor dirs
        if inner_rel.split('/').any(should_skip_entry) {
            return Ok(SingleFileOutcome::Ignored);
        }
        let file_size = std::fs::metadata(path)?.len() as i64;

        let hash_path = path.to_path_buf();
        let content_hash = tokio::task::spawn_blocking(move || hash_file_blake3(&hash_path))
            .await
            .map_err(|e| IndexerError::InvalidInput(format!("hash task failed: {e}")))??;

        let (rel_path, existing) = self.resolve_storage_rel_path(rule, &inner_rel).await?;
        if let Some(ref ex) = existing
            && ex.content_hash == content_hash
            && ex.file_size == file_size
        {
            return Ok(SingleFileOutcome::SkippedUnchanged);
        }

        let now = now_unix_ms();
        let mut asset = match existing {
            Some(mut ex) => {
                ex.content_hash = content_hash;
                ex.file_size = file_size;
                ex.modality = modality;
                ex.ext = ext.clone();
                ex.sync_rev += 1;
                ex.indexed_at = Some(now);
                ex
            }
            None => Asset {
                id: new_uuid_v7(),
                owner_id: self.owner_id.clone(),
                node_id: self.node_id.clone(),
                space_id: rule.default_space_id.clone(),
                visibility: rule.default_visibility,
                license: rule.default_license,
                rel_path: rel_path.clone(),
                content_hash,
                modality,
                ext: ext.clone(),
                file_size,
                width: None,
                height: None,
                aspect_ratio: None,
                duration_ms: None,
                fps: None,
                dominant_colors: Vec::new(),
                extra_meta: None,
                ai_summary: None,
                tags: Vec::new(),
                rating: 0,
                sync_rev: 1,
                created_at: now,
                indexed_at: Some(now),
            },
        };

        // Modality-specific metadata extraction during ingest
        match modality {
            Modality::Image => {
                let p = path.to_path_buf();
                match tokio::task::spawn_blocking(move || extract_image_metadata(&p)).await {
                    Ok(Ok(meta)) => {
                        asset.width = Some(meta.width);
                        asset.height = Some(meta.height);
                        asset.aspect_ratio = Some(meta.aspect_ratio);
                        asset.dominant_colors = meta.dominant_colors.clone();
                        if asset.ai_summary.is_none() {
                            asset.ai_summary = meta.extracted_prompt_text.clone();
                        }
                        asset.extra_meta = meta.to_extra_meta();
                    }
                    Ok(Err(err)) => debug!(path = %path.display(), "image metadata skipped: {err}"),
                    Err(err) => warn!("image metadata task failed: {err}"),
                }
            }
            Modality::Video => {
                if let Some(ref vp) = self.video_pipeline {
                    match vp.probe(path).await {
                        Ok(info) => {
                            asset.width = info.width;
                            asset.height = info.height;
                            asset.aspect_ratio = info.aspect_ratio;
                            asset.duration_ms = info.duration_ms;
                            asset.fps = info.fps;
                            asset.extra_meta = serde_json::to_value(&info).ok();
                        }
                        Err(err) => debug!(path = %path.display(), "ffprobe skipped: {err}"),
                    }
                }
            }
            Modality::Model3d => {
                if ext == "blend"
                    && let Some(ref bw) = self.blender_worker
                    && bw.is_available()
                {
                    match bw.inspect_async(path).await {
                        Ok(meta) => asset.extra_meta = serde_json::to_value(&meta).ok(),
                        Err(err) => debug!(path = %path.display(), "blender inspect skipped: {err}"),
                    }
                } else {
                    let p = path.to_path_buf();
                    match tokio::task::spawn_blocking(move || inspect_model3d_metadata(&p)).await {
                        Ok(Ok(meta)) => {
                            asset.extra_meta = serde_json::to_value(&meta).ok();
                        }
                        Ok(Err(err)) => debug!(path = %path.display(), "3D metadata skipped: {err}"),
                        Err(err) => warn!("3D metadata task failed: {err}"),
                    }
                }
            }
            Modality::Audio => {
                if let Some(ref vp) = self.video_pipeline
                    && let Ok(info) = vp.probe(path).await
                {
                    asset.duration_ms = info.duration_ms;
                }
            }
        }

        let is_update = asset.sync_rev > 1;
        let asset_id = asset.id.clone();
        self.metadata.upsert_asset(&asset).await?;

        let next_jobs: &[JobType] = match modality {
            Modality::Image => &[JobType::EmbedSiglip],
            Modality::Video => &[JobType::VideoShots],
            Modality::Model3d => &[JobType::Views3d],
            Modality::Audio => &[JobType::Asr],
        };

        let mut queued_jobs = 0usize;
        for &jt in next_jobs {
            let priority = match jt {
                JobType::EmbedSiglip => 10,
                JobType::VideoShots | JobType::Views3d => 5,
                _ => 0,
            };
            self.jobs
                .enqueue_job(&NewJob {
                    asset_id: Some(asset_id.clone()),
                    job_type: jt,
                    priority,
                    max_attempts: 3,
                    payload: None,
                })
                .await?;
            queued_jobs += 1;
        }

        if is_update {
            Ok(SingleFileOutcome::Updated {
                asset_id,
                queued_jobs,
            })
        } else {
            Ok(SingleFileOutcome::Added {
                asset_id,
                queued_jobs,
            })
        }
    }

    /// Removes an indexed asset when the backing file has been deleted from `rule`.
    pub async fn remove_missing_file(
        &self,
        rule: &RootPathRule,
        path: &Path,
    ) -> Result<bool, IndexerError> {
        let root_dir = Path::new(&rule.path);
        let Ok(inner_rel) = strip_root_to_posix(root_dir, path) else {
            return Ok(false);
        };
        let (_, Some(existing)) = self.resolve_storage_rel_path(rule, &inner_rel).await? else {
            return Ok(false);
        };
        Ok(self.metadata.delete_asset(&existing.id).await?)
    }

    /// Scans a configured `RootPathRule` directory incrementally, persisting new/changed assets
    /// and enqueuing downstream processing jobs (`video_shots`, `3d_views`, `embed_siglip`, `asr`).
    pub async fn scan_root(&self, rule: &RootPathRule) -> Result<ScanReport, IndexerError> {
        let root_dir = Path::new(&rule.path);
        if !root_dir.is_dir() {
            return Err(IndexerError::InvalidInput(format!(
                "watch root '{}' does not exist or is not a directory",
                rule.path
            )));
        }

        let mut report = ScanReport {
            root_path: rule.path.clone(),
            ..Default::default()
        };

        let walker = WalkDir::new(root_dir).into_iter().filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            e.file_name()
                .to_str()
                .map(|n| !should_skip_entry(n))
                .unwrap_or(true)
        });

        let mut candidate_paths: Vec<PathBuf> = Vec::new();
        for entry in walker {
            let entry = match entry {
                Ok(e) => e,
                Err(err) => {
                    report.errors.push(err.to_string());
                    continue;
                }
            };
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            if path
                .extension()
                .and_then(|e| e.to_str())
                .and_then(classify_modality)
                .is_none()
            {
                continue;
            }
            candidate_paths.push(path.to_path_buf());
        }

        report.scanned_files = candidate_paths.len();

        // Ingest up to 6 files concurrently (parallel BLAKE3 hashing, image metadata, and ffprobe)
        let concurrency = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 6))
            .unwrap_or(4);
        let sem = Arc::new(tokio::sync::Semaphore::new(concurrency));
        let mut set = tokio::task::JoinSet::new();

        for path in candidate_paths {
            let permit = sem
                .clone()
                .acquire_owned()
                .await
                .map_err(|e| IndexerError::InvalidInput(format!("scan semaphore closed: {e}")))?;
            let scanner = self.clone();
            let rule_owned = rule.clone();
            set.spawn(async move {
                let _permit = permit;
                let res = scanner.ingest_single_file(&rule_owned, &path).await;
                (path, res)
            });
        }

        while let Some(joined) = set.join_next().await {
            match joined {
                Ok((_, Ok(SingleFileOutcome::Ignored))) => {}
                Ok((_, Ok(SingleFileOutcome::SkippedUnchanged))) => report.skipped_unchanged += 1,
                Ok((_, Ok(SingleFileOutcome::Added { queued_jobs, .. }))) => {
                    report.added += 1;
                    report.queued_jobs += queued_jobs;
                }
                Ok((_, Ok(SingleFileOutcome::Updated { queued_jobs, .. }))) => {
                    report.updated += 1;
                    report.queued_jobs += queued_jobs;
                }
                Ok((path, Err(err))) => {
                    report.errors.push(format!("{}: {err}", path.display()));
                }
                Err(err) => {
                    report.errors.push(format!("scan task panicked: {err}"));
                }
            }
        }

        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn classifies_supported_modalities() {
        assert_eq!(classify_modality(".MP4"), Some(Modality::Video));
        assert_eq!(classify_modality("glb"), Some(Modality::Model3d));
        assert_eq!(classify_modality("webp"), Some(Modality::Image));
        assert_eq!(classify_modality("wav"), Some(Modality::Audio));
        assert_eq!(classify_modality("txt"), None);
    }

    #[test]
    fn hashes_file_with_blake3() {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(b"atujii-multimodal-engine").unwrap();
        f.flush().unwrap();

        let digest = hash_file_blake3(f.path()).unwrap();
        assert_eq!(digest.len(), 64);
        assert_eq!(
            digest,
            blake3::hash(b"atujii-multimodal-engine").to_hex().as_str()
        );
    }
}
