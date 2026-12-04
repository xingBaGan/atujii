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

/// Resolves a stored POSIX `rel_path` back into an existing OS-native local path across a node's `root_paths`.
pub fn resolve_asset_local_path(node: &Node, rel_path: &str) -> Option<PathBuf> {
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
pub struct IncrementalScanner {
    node_id: String,
    owner_id: String,
    metadata: Arc<dyn MetadataStore>,
    jobs: Arc<dyn JobQueue>,
    video_pipeline: Option<Arc<dyn VideoPipeline>>,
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
        }
    }

    /// Scans a configured `RootPathRule` directory incrementally, persisting new/changed assets
    /// and enqueuing downstream processing jobs (`video_shots`, `3d_views`, `embed_siglip`).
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
            let Some(ext_raw) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            let Some(modality) = classify_modality(ext_raw) else {
                continue;
            };
            let ext = ext_raw.to_ascii_lowercase();

            report.scanned_files += 1;

            let rel_native = match path.strip_prefix(root_dir) {
                Ok(r) => r.to_string_lossy().into_owned(),
                Err(err) => {
                    report.errors.push(format!("{}: {err}", path.display()));
                    continue;
                }
            };
            let rel_path = match normalize_rel_path(&rel_native) {
                Ok(p) => p,
                Err(err) => {
                    report.errors.push(format!("{}: {err}", path.display()));
                    continue;
                }
            };

            let file_size = match entry.metadata() {
                Ok(m) => m.len() as i64,
                Err(err) => {
                    report.errors.push(format!("{}: {err}", path.display()));
                    continue;
                }
            };

            let hash_path = path.to_path_buf();
            let content_hash = match tokio::task::spawn_blocking(move || hash_file_blake3(&hash_path))
                .await
            {
                Ok(Ok(h)) => h,
                Ok(Err(err)) => {
                    report.errors.push(format!("hash {}: {err}", path.display()));
                    continue;
                }
                Err(err) => {
                    report.errors.push(format!("hash task {}: {err}", path.display()));
                    continue;
                }
            };

            let existing = self.metadata.get_asset_by_path(&self.node_id, &rel_path).await?;
            if let Some(ref ex) = existing
                && ex.content_hash == content_hash
                && ex.file_size == file_size
            {
                report.skipped_unchanged += 1;
                continue;
            }

            let now = now_unix_ms();
            let mut asset = match existing {
                Some(mut ex) => {
                    ex.content_hash = content_hash;
                    ex.file_size = file_size;
                    ex.modality = modality;
                    ex.ext = ext;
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
                    ext,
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

            // Fast modality-specific metadata extraction during ingest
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
                    let p = path.to_path_buf();
                    match tokio::task::spawn_blocking(move || inspect_model3d_metadata(&p)).await {
                        Ok(Ok(meta)) => {
                            asset.extra_meta = serde_json::to_value(&meta).ok();
                        }
                        Ok(Err(err)) => debug!(path = %path.display(), "3D metadata skipped: {err}"),
                        Err(err) => warn!("3D metadata task failed: {err}"),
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
            self.metadata.upsert_asset(&asset).await?;
            if is_update {
                report.updated += 1;
            } else {
                report.added += 1;
            }

            // Enqueue downstream asynchronous jobs
            let next_jobs: &[JobType] = match modality {
                Modality::Image => &[JobType::EmbedSiglip],
                Modality::Video => &[JobType::VideoShots],
                Modality::Model3d => &[JobType::Views3d],
                Modality::Audio => &[],
            };

            for &jt in next_jobs {
                let priority = match jt {
                    JobType::EmbedSiglip => 10,
                    JobType::VideoShots | JobType::Views3d => 5,
                    _ => 0,
                };
                self.jobs
                    .enqueue_job(&NewJob {
                        asset_id: Some(asset.id.clone()),
                        job_type: jt,
                        priority,
                        max_attempts: 3,
                        payload: None,
                    })
                    .await?;
                report.queued_jobs += 1;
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
