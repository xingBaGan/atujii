use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::Result;
use atujii_ai::{
    AsrProvider, EmbeddingProvider, VlmProvider, WdOnnxTagger, align_transcript_to_shots,
};
use atujii_core::{JobQueue, MetadataStore, VectorStore};
use atujii_indexer::{
    Model3dPipeline, VideoPipeline, analyze_video_shots_chroma, prepare_chroma_embedding_bytes,
    resolve_asset_local_path,
};
use atujii_proto::{
    Job, JobType, Modality, NewJob, VectorEntityType, VectorPayload, VectorRecord,
};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};

/// Persistent background job worker draining SQLite `jobs`
/// (`video_shots`, `3d_views`, `embed_siglip`, optional `vlm_caption`, optional `asr`).
#[derive(Clone)]
pub struct JobWorker {
    pub cache_dir: PathBuf,
    pub metadata: Arc<dyn MetadataStore>,
    pub vectors: Arc<dyn VectorStore>,
    pub jobs: Arc<dyn JobQueue>,
    pub video_pipeline: Arc<dyn VideoPipeline>,
    pub model3d_pipeline: Arc<dyn Model3dPipeline>,
    pub embedder: Arc<dyn EmbeddingProvider>,
    pub wd_tagger: Option<Arc<WdOnnxTagger>>,
    pub vlm: Arc<dyn VlmProvider>,
    pub asr: Arc<dyn AsrProvider>,
    pub has_ffmpeg: bool,
    pub has_f3d: bool,
    pub has_blender: bool,
}

impl JobWorker {
    fn claimable_job_types(&self) -> Vec<JobType> {
        let mut types = Vec::new();
        if self.has_ffmpeg {
            types.push(JobType::VideoShots);
        }
        if self.has_f3d || self.has_blender {
            types.push(JobType::Views3d);
        }
        if self.embedder.is_ready() {
            types.push(JobType::EmbedSiglip);
        }
        if self.vlm.is_enabled() {
            types.push(JobType::VlmCaption);
        }
        if self.asr.is_enabled() && self.has_ffmpeg {
            types.push(JobType::Asr);
        }
        types
    }

    /// Recovers stale `running` jobs from previous unclean node shutdowns.
    pub async fn recover_stale_jobs(&self) -> Result<u64> {
        let count = self.jobs.requeue_stale_running_jobs(60_000).await?;
        if count > 0 {
            warn!(count, "requeued stale running jobs after node restart");
        }
        Ok(count)
    }

    /// Claims and executes at most one ready job. Returns `Ok(true)` if a job was processed.
    pub async fn process_one_job(&self) -> Result<bool> {
        let allowed = self.claimable_job_types();
        if allowed.is_empty() {
            return Ok(false);
        }

        let Some(job) = self.jobs.claim_next_job(Some(&allowed)).await? else {
            return Ok(false);
        };

        debug!(job_id = %job.id, job_type = %job.job_type, asset_id = ?job.asset_id, "claimed job");
        match self.execute_job(&job).await {
            Ok(()) => {
                self.jobs.complete_job(&job.id).await?;
                info!(job_id = %job.id, job_type = %job.job_type, "job succeeded");
            }
            Err((err_msg, retryable)) => {
                let updated = self.jobs.fail_job(&job.id, &err_msg, retryable).await?;
                warn!(
                    job_id = %job.id,
                    job_type = %job.job_type,
                    status = %updated.status,
                    attempts = updated.attempts,
                    error = %err_msg,
                    "job execution failed"
                );
            }
        }
        Ok(true)
    }

    async fn execute_job(&self, job: &Job) -> Result<(), (String, bool)> {
        let Some(ref asset_id) = job.asset_id else {
            return Err(("job missing asset_id".into(), false));
        };

        let asset = self
            .metadata
            .get_asset(asset_id)
            .await
            .map_err(|e| (e.to_string(), true))?
            .ok_or_else(|| (format!("asset '{asset_id}' not found"), false))?;

        let node = self
            .metadata
            .get_node(&asset.node_id)
            .await
            .map_err(|e| (e.to_string(), true))?
            .ok_or_else(|| (format!("node '{}' not found", asset.node_id), false))?;

        match job.job_type {
            JobType::VideoShots => {
                let local_path = resolve_asset_local_path(&node, &asset.rel_path)
                    .ok_or_else(|| (format!("source video '{}' not found", asset.rel_path), false))?;
                let shots = self
                    .video_pipeline
                    .detect_shots(&local_path, &asset.id, &self.cache_dir.join("shots"))
                    .await
                    .map_err(|e| (e.to_string(), true))?;
                self.metadata
                    .replace_video_shots(&asset.id, &shots)
                    .await
                    .map_err(|e| (e.to_string(), true))?;

                // Pure-local heuristic chroma-key (green/blue screen) analysis, auto-tagging,
                // foreground-only dominant color extraction, and peak thumbnail shot selection.
                let proxy_refs: Vec<Option<&str>> = shots
                    .iter()
                    .map(|s| s.keyframe_proxy_path.as_deref())
                    .collect();
                if let Some(summary) = analyze_video_shots_chroma(&proxy_refs) {
                    let mut updated = asset.clone();

                    if !summary.dominant_colors.is_empty() {
                        updated.dominant_colors = summary.dominant_colors.clone();
                    }

                    if summary.kind.is_chroma_key() {
                        for &tag in summary.kind.auto_tags() {
                            if !updated.tags.iter().any(|t| t.eq_ignore_ascii_case(tag)) {
                                updated.tags.push(tag.to_string());
                            }
                        }
                    }

                    let chroma_meta = serde_json::json!({
                        "kind": summary.kind,
                        "best_shot_index": summary.best_shot_index,
                        "max_foreground_ratio": summary.max_foreground_ratio,
                        "avg_bg_ratio": summary.avg_bg_ratio,
                    });
                    match updated.extra_meta.as_mut() {
                        Some(serde_json::Value::Object(map)) => {
                            map.insert("chroma_key".to_string(), chroma_meta);
                        }
                        _ => {
                            updated.extra_meta = Some(serde_json::json!({
                                "chroma_key": chroma_meta,
                            }));
                        }
                    }

                    updated.sync_rev += 1;
                    if let Err(err) = self.metadata.update_asset(&updated).await {
                        warn!(
                            asset_id = %asset.id,
                            "failed to persist video chroma-key metadata/tags: {err}"
                        );
                    }
                }

                let _ = self
                    .jobs
                    .enqueue_job(&NewJob {
                        asset_id: Some(asset.id.clone()),
                        job_type: JobType::EmbedSiglip,
                        priority: 10,
                        max_attempts: 3,
                        payload: None,
                    })
                    .await;

                if self.vlm.is_enabled() {
                    let _ = self
                        .jobs
                        .enqueue_job(&NewJob {
                            asset_id: Some(asset.id.clone()),
                            job_type: JobType::VlmCaption,
                            priority: 1,
                            max_attempts: 2,
                            payload: None,
                        })
                        .await;
                }

                if self.asr.is_enabled() {
                    let _ = self
                        .jobs
                        .enqueue_job(&NewJob {
                            asset_id: Some(asset.id.clone()),
                            job_type: JobType::Asr,
                            priority: 1,
                            max_attempts: 2,
                            payload: None,
                        })
                        .await;
                }
                Ok(())
            }
            JobType::Views3d => {
                let local_path = resolve_asset_local_path(&node, &asset.rel_path)
                    .ok_or_else(|| (format!("source 3D model '{}' not found", asset.rel_path), false))?;
                let views = self
                    .model3d_pipeline
                    .render_standard_views(&local_path, &asset.id, &self.cache_dir.join("3d_views"))
                    .await
                    .map_err(|e| (e.to_string(), true))?;
                self.metadata
                    .replace_model_views(&asset.id, &views)
                    .await
                    .map_err(|e| (e.to_string(), true))?;

                let _ = self
                    .jobs
                    .enqueue_job(&NewJob {
                        asset_id: Some(asset.id.clone()),
                        job_type: JobType::EmbedSiglip,
                        priority: 10,
                        max_attempts: 3,
                        payload: None,
                    })
                    .await;
                Ok(())
            }
            JobType::EmbedSiglip => {
                let model_id = self.embedder.contract().model_id.clone();
                let mut records = Vec::new();

                match asset.modality {
                    Modality::Image => {
                        let local_path = resolve_asset_local_path(&node, &asset.rel_path)
                            .ok_or_else(|| (format!("image '{}' not found", asset.rel_path), false))?;
                        let bytes = tokio::fs::read(&local_path)
                            .await
                            .map_err(|e| (e.to_string(), false))?;
                        let vec = self
                            .embedder
                            .embed_image_bytes(&bytes)
                            .await
                            .map_err(|e| (e.to_string(), true))?;
                        records.push(VectorRecord {
                            id: format!("img:{}:{model_id}", asset.id),
                            payload: VectorPayload {
                                embedding_model_id: model_id.clone(),
                                entity_type: VectorEntityType::Image,
                                entity_id: asset.id.clone(),
                                asset_id: asset.id.clone(),
                                owner_id: asset.owner_id.clone(),
                                space_id: asset.space_id.clone(),
                                visibility: asset.visibility,
                                license: asset.license,
                                node_id: asset.node_id.clone(),
                                modality: asset.modality,
                                timestamp_ms: None,
                                view_angle: None,
                            },
                            embedding: vec,
                        });
                        if let Some(ref tagger) = self.wd_tagger
                            && tagger.is_ready()
                        {
                            match tagger.tag_image_bytes(&bytes).await {
                                Ok(tag_res) => {
                                    let include_rating = tagger.config().include_rating;
                                    let new_tags = tag_res.into_flat_tags(include_rating);
                                    if !new_tags.is_empty() {
                                        let mut updated = asset.clone();
                                        for t in new_tags {
                                            if !updated.tags.contains(&t) {
                                                updated.tags.push(t);
                                            }
                                        }
                                        if let Err(err) = self.metadata.update_asset(&updated).await {
                                            warn!(asset_id = %asset.id, "WD tagger DB update failed: {err}");
                                        }
                                    }
                                }
                                Err(err) => {
                                    warn!(asset_id = %asset.id, "WD tagger inference skipped: {err}");
                                }
                            }
                        }
                    }
                    Modality::Video => {
                        let shots = self
                            .metadata
                            .list_video_shots(&asset.id)
                            .await
                            .map_err(|e| (e.to_string(), true))?;
                        for shot in shots {
                            let Some(proxy) = shot.keyframe_proxy_path.as_deref() else {
                                continue;
                            };
                            let proxy_path = Path::new(proxy);
                            if !proxy_path.is_file() {
                                continue;
                            }
                            let raw_bytes = tokio::fs::read(proxy_path)
                                .await
                                .map_err(|e| (e.to_string(), true))?;
                            // For green/blue-screen keyframes, tightly crop the foreground and
                            // neutralize the chroma-key backdrop before SigLIP 2 encoding so
                            // embeddings reflect the meme subject rather than the green backdrop.
                            let (embed_bytes, neutralized) = tokio::task::spawn_blocking(move || {
                                prepare_chroma_embedding_bytes(&raw_bytes)
                            })
                            .await
                            .map_err(|e| (e.to_string(), true))?;
                            if neutralized {
                                debug!(
                                    asset_id = %asset.id,
                                    shot_id = %shot.id,
                                    "using foreground-cropped neutralized frame for SigLIP 2 embedding"
                                );
                            }
                            let vec = self
                                .embedder
                                .embed_image_bytes(&embed_bytes)
                                .await
                                .map_err(|e| (e.to_string(), true))?;
                            records.push(VectorRecord {
                                id: format!("shot:{}:{model_id}", shot.id),
                                payload: VectorPayload {
                                    embedding_model_id: model_id.clone(),
                                    entity_type: VectorEntityType::VideoShot,
                                    entity_id: shot.id.clone(),
                                    asset_id: asset.id.clone(),
                                    owner_id: asset.owner_id.clone(),
                                    space_id: asset.space_id.clone(),
                                    visibility: asset.visibility,
                                    license: asset.license,
                                    node_id: asset.node_id.clone(),
                                    modality: asset.modality,
                                    timestamp_ms: Some(shot.keyframe_ms),
                                    view_angle: None,
                                },
                                embedding: vec,
                            });
                        }
                    }
                    Modality::Model3d => {
                        let views = self
                            .metadata
                            .list_model_views(&asset.id)
                            .await
                            .map_err(|e| (e.to_string(), true))?;
                        for view in views {
                            let proxy_path = self.cache_dir.join(&view.proxy_path);
                            if !proxy_path.is_file() {
                                continue;
                            }
                            let bytes = tokio::fs::read(&proxy_path)
                                .await
                                .map_err(|e| (e.to_string(), true))?;
                            let vec = self
                                .embedder
                                .embed_image_bytes(&bytes)
                                .await
                                .map_err(|e| (e.to_string(), true))?;
                            records.push(VectorRecord {
                                id: format!("view:{}:{model_id}", view.id),
                                payload: VectorPayload {
                                    embedding_model_id: model_id.clone(),
                                    entity_type: VectorEntityType::ModelView,
                                    entity_id: view.id.clone(),
                                    asset_id: asset.id.clone(),
                                    owner_id: asset.owner_id.clone(),
                                    space_id: asset.space_id.clone(),
                                    visibility: asset.visibility,
                                    license: asset.license,
                                    node_id: asset.node_id.clone(),
                                    modality: asset.modality,
                                    timestamp_ms: None,
                                    view_angle: Some(view.view_angle),
                                },
                                embedding: vec,
                            });
                        }
                    }
                    Modality::Audio => {}
                }

                if !records.is_empty() {
                    self.vectors
                        .upsert_vectors(&records)
                        .await
                        .map_err(|e| (e.to_string(), true))?;
                }
                Ok(())
            }
            JobType::VlmCaption => {
                let mut shots = self
                    .metadata
                    .list_video_shots(&asset.id)
                    .await
                    .map_err(|e| (e.to_string(), true))?;
                let mut collected_tags: Vec<String> = Vec::new();
                for shot in &mut shots {
                    if shot.caption.is_some() {
                        continue;
                    }
                    let Some(proxy) = shot.keyframe_proxy_path.as_deref() else {
                        continue;
                    };
                    let bytes = tokio::fs::read(proxy)
                        .await
                        .map_err(|e| (e.to_string(), true))?;
                    let desc = self
                        .vlm
                        .describe_contact_sheet(&bytes, None)
                        .await
                        .map_err(|e| (e.to_string(), true))?;
                    shot.caption = Some(desc.caption);
                    shot.camera_motion = desc.camera_motion;
                    shot.shot_type = desc.shot_type;
                    for tag in desc.tags {
                        let clean = tag.trim().to_string();
                        if !clean.is_empty() && !collected_tags.contains(&clean) {
                            collected_tags.push(clean);
                        }
                    }
                }
                self.metadata
                    .replace_video_shots(&asset.id, &shots)
                    .await
                    .map_err(|e| (e.to_string(), true))?;
                if !collected_tags.is_empty() {
                    let mut updated = asset.clone();
                    let mut changed = false;
                    for tag in collected_tags {
                        if !updated.tags.iter().any(|t| t.eq_ignore_ascii_case(&tag)) {
                            updated.tags.push(tag);
                            changed = true;
                        }
                    }
                    if changed {
                        updated.sync_rev += 1;
                        let _ = self.metadata.update_asset(&updated).await;
                    }
                }
                Ok(())
            }
            JobType::Asr => {
                let local_path = resolve_asset_local_path(&node, &asset.rel_path)
                    .ok_or_else(|| (format!("source media '{}' not found", asset.rel_path), false))?;

                let wav_path = self.cache_dir.join("asr").join(format!("{}.wav", asset.id));
                self.video_pipeline
                    .extract_audio_wav(&local_path, &wav_path)
                    .await
                    .map_err(|e| (e.to_string(), false))?;

                let wav_bytes = tokio::fs::read(&wav_path)
                    .await
                    .map_err(|e| (e.to_string(), true))?;
                let _ = tokio::fs::remove_file(&wav_path).await;

                let segments = self
                    .asr
                    .transcribe_wav(&wav_bytes)
                    .await
                    .map_err(|e| (e.to_string(), true))?;

                if asset.modality == Modality::Video {
                    let mut shots = self
                        .metadata
                        .list_video_shots(&asset.id)
                        .await
                        .map_err(|e| (e.to_string(), true))?;
                    align_transcript_to_shots(&segments, &mut shots);
                    self.metadata
                        .replace_video_shots(&asset.id, &shots)
                        .await
                        .map_err(|e| (e.to_string(), true))?;
                } else if !segments.is_empty() {
                    let mut updated = asset.clone();
                    let full_text = segments
                        .iter()
                        .map(|s| s.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    updated.ai_summary = Some(full_text);
                    updated.sync_rev += 1;
                    self.metadata
                        .update_asset(&updated)
                        .await
                        .map_err(|e| (e.to_string(), true))?;
                }
                Ok(())
            }
            other => Err((format!("unsupported worker job_type '{other}'"), false)),
        }
    }

    /// Recommended worker pool concurrency based on host CPU cores (2..=4 workers so
    /// FFmpeg video decoding, disk I/O, and GPU ONNX inference pipeline smoothly in parallel).
    pub fn default_concurrency() -> usize {
        std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 4))
            .unwrap_or(2)
    }

    /// Drains all claimable pending jobs concurrently (including newly enqueued downstream
    /// `embed_siglip` jobs spawned by `video_shots` / `3d_views`) and returns the processed count.
    pub async fn drain_all_concurrent(&self) -> Result<usize> {
        let concurrency = Self::default_concurrency();
        let active = Arc::new(AtomicUsize::new(0));
        let processed = Arc::new(AtomicUsize::new(0));
        let mut set = tokio::task::JoinSet::new();

        for _ in 0..concurrency {
            let worker = self.clone();
            let active = active.clone();
            let processed = processed.clone();
            set.spawn(async move {
                loop {
                    active.fetch_add(1, Ordering::SeqCst);
                    let res = worker.process_one_job().await;
                    match res {
                        Ok(true) => {
                            processed.fetch_add(1, Ordering::Relaxed);
                            active.fetch_sub(1, Ordering::SeqCst);
                        }
                        Ok(false) => {
                            let still_active = active.fetch_sub(1, Ordering::SeqCst) - 1;
                            if still_active == 0 {
                                // Double-check once more in case another worker enqueued a follow-up job
                                if !worker.process_one_job().await.unwrap_or(false) {
                                    break;
                                }
                                processed.fetch_add(1, Ordering::Relaxed);
                            } else {
                                tokio::time::sleep(Duration::from_millis(80)).await;
                            }
                        }
                        Err(err) => {
                            active.fetch_sub(1, Ordering::SeqCst);
                            warn!("concurrent drain worker error: {err}");
                            tokio::time::sleep(Duration::from_millis(150)).await;
                        }
                    }
                }
            });
        }

        while set.join_next().await.is_some() {}
        Ok(processed.load(Ordering::Relaxed))
    }

    /// Runs a concurrent background worker pool until `shutdown` is cancelled.
    pub async fn run_loop(self, shutdown: CancellationToken) {
        let _ = self.recover_stale_jobs().await;
        let concurrency = Self::default_concurrency();
        info!(concurrency, "starting concurrent background job worker pool");

        let mut set = tokio::task::JoinSet::new();
        for worker_idx in 0..concurrency {
            let worker = self.clone();
            let shutdown = shutdown.clone();
            set.spawn(async move {
                loop {
                    if shutdown.is_cancelled() {
                        break;
                    }
                    match worker.process_one_job().await {
                        Ok(true) => continue,
                        Ok(false) => {
                            tokio::select! {
                                _ = shutdown.cancelled() => break,
                                _ = tokio::time::sleep(Duration::from_millis(800)) => {}
                            }
                        }
                        Err(err) => {
                            warn!(worker_idx, "background worker error: {err}");
                            tokio::select! {
                                _ = shutdown.cancelled() => break,
                                _ = tokio::time::sleep(Duration::from_secs(2)) => {}
                            }
                        }
                    }
                }
            });
        }

        while set.join_next().await.is_some() {}
        info!("background job worker pool stopped");
    }
}
