use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use atujii_ai::EmbeddingProvider;
use atujii_core::{FtsSearchQuery, JobQueue, MetadataStore, VectorStore, rrf_fuse};
use atujii_indexer::{
    IncrementalScanner, Model3dPipeline, SingleFileOutcome, VideoPipeline, resolve_asset_local_path,
};
use atujii_proto::{
    Asset, AssetLineage, AssetSearchHit, ExtractClipRequest, ExtractClipResponse,
    ExtractFrameRequest, ExtractFrameResponse, GetAssetDetailRequest, GetAssetDetailResponse,
    IngestGeneratedRequest, IngestGeneratedResponse, Inspect3dViewsRequest, Inspect3dViewsResponse,
    InspectVideoFramesRequest, InspectVideoFramesResponse, Modality, ModelViewAngle, NodeStatus,
    Render3dPassRequest, Render3dPassResponse, SearchAssetsRequest, SearchAssetsResponse,
    SearchScope, SearchSimilarRequest, SearchSimilarResponse, VectorSearchFilter, VectorSearchHit,
    Visibility, new_uuid_v7, now_unix_ms,
};
use rmcp::{
    ErrorData, ServerHandler, ServiceExt,
    handler::server::{
        router::tool::ToolRouter,
        wrapper::{Json, Parameters},
    },
    model::{ErrorCode, ServerCapabilities, ServerConfig},
    tool, tool_handler, tool_router,
    transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
    },
};
use tracing::warn;

/// Shared runtime context injected into `AtujiiMcpServer`.
#[derive(Clone)]
pub struct McpContext {
    pub node_id: String,
    pub owner_id: String,
    pub cache_dir: PathBuf,
    /// Optional HTTP base URL (e.g. `http://127.0.0.1:8787`) used to emit `/files/cache/...` download URLs.
    pub public_base_url: Option<String>,
    pub metadata: Arc<dyn MetadataStore>,
    pub vectors: Arc<dyn VectorStore>,
    pub jobs: Arc<dyn JobQueue>,
    pub video_pipeline: Arc<dyn VideoPipeline>,
    pub model3d_pipeline: Arc<dyn Model3dPipeline>,
    pub embedder: Arc<dyn EmbeddingProvider>,
}

impl McpContext {
    fn cache_download_url(&self, rel_under_cache: &str) -> Option<String> {
        let base = self.public_base_url.as_deref()?.trim_end_matches('/');
        let clean = rel_under_cache.trim_start_matches('/');
        Some(format!("{base}/files/cache/{clean}"))
    }
}

/// Official `rmcp` Agent-First MCP Server exposing Atujii's 8 Phase-1 multimodal asset tools.
#[derive(Clone)]
pub struct AtujiiMcpServer {
    ctx: McpContext,
    tool_router: ToolRouter<Self>,
}

impl AtujiiMcpServer {
    pub fn new(ctx: McpContext) -> Self {
        Self {
            ctx,
            tool_router: Self::tool_router(),
        }
    }

    pub fn tool_names(&self) -> Vec<String> {
        self.tool_router
            .list_all()
            .into_iter()
            .map(|t| t.name.into_owned())
            .collect()
    }

    async fn resolve_local_asset_file(
        &self,
        asset_id: &str,
        expected_modality: Option<Modality>,
    ) -> Result<(Asset, PathBuf), ErrorData> {
        let asset = self
            .ctx
            .metadata
            .get_asset(asset_id)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
            .ok_or_else(|| {
                ErrorData::resource_not_found(format!("asset '{asset_id}' not found"), None)
            })?;

        if let Some(expected) = expected_modality
            && asset.modality != expected
        {
            return Err(ErrorData::new(
                ErrorCode::INVALID_PARAMS,
                format!(
                    "asset '{asset_id}' has modality '{}', expected '{}'",
                    asset.modality, expected
                ),
                None,
            ));
        }

        let node = self
            .ctx
            .metadata
            .get_node(&asset.node_id)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
            .ok_or_else(|| {
                ErrorData::resource_not_found(
                    format!("hosting node '{}' not found", asset.node_id),
                    None,
                )
            })?;

        let local_path = resolve_asset_local_path(&node, &asset.rel_path).ok_or_else(|| {
            ErrorData::resource_not_found(
                format!(
                    "source file '{}' could not be resolved under node '{}' roots",
                    asset.rel_path, node.id
                ),
                None,
            )
        })?;

        Ok((asset, local_path))
    }
}

fn parse_aspect_ratio_spec(spec: &str) -> Option<f64> {
    let trimmed = spec.trim();
    if let Some((w_s, h_s)) = trimmed.split_once(':') {
        let w: f64 = w_s.trim().parse().ok()?;
        let h: f64 = h_s.trim().parse().ok()?;
        if w > 0.0 && h > 0.0 {
            return Some(w / h);
        }
        None
    } else {
        let ratio: f64 = trimmed.parse().ok()?;
        (ratio > 0.0).then_some(ratio)
    }
}

fn asset_matches_post_filters(asset: &Asset, req: &SearchAssetsRequest) -> bool {
    if let Some(ref ar_spec) = req.aspect_ratio
        && let Some(target_ar) = parse_aspect_ratio_spec(ar_spec)
    {
        match asset.aspect_ratio {
            Some(actual) if ((actual - target_ar).abs() / target_ar) <= 0.12 => {}
            _ => return false,
        }
    }

    if let Some(min_res) = req.min_res {
        let max_dim = asset.width.unwrap_or(0).max(asset.height.unwrap_or(0));
        if max_dim < min_res {
            return false;
        }
    }

    if let Some(require_rig) = req.has_rig {
        let actual_rig = asset
            .extra_meta
            .as_ref()
            .and_then(|m| m.get("has_rig"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if actual_rig != require_rig {
            return false;
        }
    }

    if let Some(min_dur) = req.min_duration_ms {
        match asset.duration_ms {
            Some(d) if d >= min_dur => {}
            _ => return false,
        }
    }

    if let Some(max_dur) = req.max_duration_ms {
        match asset.duration_ms {
            Some(d) if d <= max_dur => {}
            _ => return false,
        }
    }

    true
}

fn sanitize_filename_token(raw: &str) -> String {
    raw.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

/// Publicly callable tool handlers (also used directly by integration tests).
impl AtujiiMcpServer {
    pub async fn handle_search_assets(
        &self,
        req: SearchAssetsRequest,
    ) -> Result<SearchAssetsResponse, ErrorData> {
        let limit = req.limit.clamp(1, 50);
        let overfetch = (limit * 3).min(150);

        // 1. Lexical FTS5 retrieval channel
        let mut fts = FtsSearchQuery::new(req.query.clone(), overfetch);
        fts.modalities = req.modalities.clone();
        fts.licenses = req.licenses.clone();
        fts.online_only = req.online_only;

        match &req.scope {
            SearchScope::MyNodes => {
                fts.owner_id = Some(self.ctx.owner_id.clone());
            }
            SearchScope::Space(space_id) => {
                fts.space_ids = vec![space_id.clone()];
            }
            SearchScope::Public => {
                fts.visibilities = vec![Visibility::Public];
            }
            SearchScope::AllAccessible => {}
        }

        let fts_hits = self
            .ctx
            .metadata
            .search_fts(&fts)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;

        // 2. Semantic Vector retrieval channel (when SigLIP 2 ONNX or another EmbeddingProvider is active)
        let mut vec_hits: Vec<VectorSearchHit> = Vec::new();
        if self.ctx.embedder.is_ready() && !req.query.trim().is_empty() {
            match self.ctx.embedder.embed_text(&req.query).await {
                Ok(query_vec) => {
                    let mut vfilter =
                        VectorSearchFilter::for_model(&self.ctx.embedder.contract().model_id);
                    vfilter.modalities = req.modalities.clone();
                    vfilter.licenses = req.licenses.clone();
                    match &req.scope {
                        SearchScope::MyNodes => {
                            vfilter.owner_id = Some(self.ctx.owner_id.clone());
                        }
                        SearchScope::Space(space_id) => {
                            vfilter.space_ids = vec![space_id.clone()];
                        }
                        SearchScope::Public => {
                            vfilter.visibilities = vec![Visibility::Public];
                        }
                        SearchScope::AllAccessible => {}
                    }

                    match self.ctx.vectors.search_vectors(&query_vec, &vfilter, overfetch).await {
                        Ok(found) => vec_hits = found,
                        Err(err) => warn!("vector search skipped during hybrid query: {err}"),
                    }
                }
                Err(err) => warn!("query embedding skipped during hybrid query: {err}"),
            }
        }

        // 3. Fuse rankings via Reciprocal Rank Fusion (RRF)
        let lexical_ids: Vec<String> = fts_hits.iter().map(|h| h.asset.id.clone()).collect();
        let vector_ids: Vec<String> = vec_hits
            .iter()
            .map(|h| h.payload.asset_id.clone())
            .collect();

        let fts_map: HashMap<String, _> = fts_hits
            .into_iter()
            .map(|h| (h.asset.id.clone(), h))
            .collect();

        // Keep best-scoring vector hit per asset to surface matched video timestamp / 3D view angle
        let mut best_vec_by_asset: HashMap<String, VectorSearchHit> = HashMap::new();
        for vh in vec_hits {
            best_vec_by_asset
                .entry(vh.payload.asset_id.clone())
                .or_insert(vh);
        }

        let fused = rrf_fuse(&lexical_ids, &vector_ids, 60.0, overfetch);
        let mut node_status_cache: HashMap<String, NodeStatus> = HashMap::new();
        let mut results = Vec::with_capacity(limit);

        for item in fused {
            if results.len() >= limit {
                break;
            }

            let (asset, node_status, snippet) = if let Some(fh) = fts_map.get(&item.asset_id) {
                (fh.asset.clone(), fh.node_status, fh.snippet.clone())
            } else {
                let Some(asset) = self
                    .ctx
                    .metadata
                    .get_asset(&item.asset_id)
                    .await
                    .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
                else {
                    continue;
                };
                let status = if let Some(&cached) = node_status_cache.get(&asset.node_id) {
                    cached
                } else {
                    let st = self
                        .ctx
                        .metadata
                        .get_node(&asset.node_id)
                        .await
                        .map_err(|e| {
                            ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None)
                        })?
                        .map(|n| n.status)
                        .unwrap_or(NodeStatus::Offline);
                    node_status_cache.insert(asset.node_id.clone(), st);
                    st
                };
                if req.online_only && status != NodeStatus::Online {
                    continue;
                }
                (asset, status, None)
            };

            if !asset_matches_post_filters(&asset, &req) {
                continue;
            }

            let vhit = best_vec_by_asset.get(&asset.id);
            let matched_shot_id = vhit.and_then(|v| {
                (v.payload.entity_type == atujii_proto::VectorEntityType::VideoShot)
                    .then(|| v.payload.entity_id.clone())
            });
            let timestamp_ms = vhit.and_then(|v| v.payload.timestamp_ms);
            let view_angle = vhit.and_then(|v| v.payload.view_angle);

            results.push(AssetSearchHit {
                asset_id: asset.id,
                node_id: asset.node_id,
                owner_id: asset.owner_id,
                space_id: asset.space_id,
                visibility: asset.visibility,
                license: asset.license,
                node_status,
                modality: asset.modality,
                rel_path: asset.rel_path,
                score: item.rrf_score,
                matched_shot_id,
                start_ms: None,
                end_ms: None,
                timestamp_ms,
                view_angle,
                summary: asset.ai_summary,
                snippet,
                width: asset.width,
                height: asset.height,
                duration_ms: asset.duration_ms,
            });
        }

        Ok(SearchAssetsResponse {
            total: results.len(),
            hits: results,
        })
    }

    pub async fn handle_search_similar(
        &self,
        req: SearchSimilarRequest,
    ) -> Result<SearchSimilarResponse, ErrorData> {
        if !self.ctx.embedder.is_ready() {
            return Err(ErrorData::new(
                ErrorCode::INTERNAL_ERROR,
                "SigLIP 2 ONNX embedding provider is not loaded yet; place tokenizer.json, text_model.onnx, and vision_model.onnx in ai.onnx_model_dir",
                None,
            ));
        }

        let image_bytes = if req.image_path_or_url.starts_with("http://")
            || req.image_path_or_url.starts_with("https://")
        {
            let resp = reqwest::get(&req.image_path_or_url).await.map_err(|e| {
                ErrorData::new(
                    ErrorCode::INVALID_PARAMS,
                    format!("failed to fetch image URL: {e}"),
                    None,
                )
            })?;
            resp.bytes()
                .await
                .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
                .to_vec()
        } else {
            tokio::fs::read(&req.image_path_or_url).await.map_err(|e| {
                ErrorData::new(
                    ErrorCode::INVALID_PARAMS,
                    format!("failed to read local image '{}': {e}", req.image_path_or_url),
                    None,
                )
            })?
        };

        let query_vec = self
            .ctx
            .embedder
            .embed_image_bytes(&image_bytes)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;

        let model_id = self.ctx.embedder.contract().model_id.clone();
        let mut filter = VectorSearchFilter::for_model(&model_id);
        filter.modalities = req.modalities;
        filter.licenses = req.licenses;
        match req.scope {
            SearchScope::MyNodes => filter.owner_id = Some(self.ctx.owner_id.clone()),
            SearchScope::Space(space_id) => filter.space_ids = vec![space_id],
            SearchScope::Public => filter.visibilities = vec![Visibility::Public],
            SearchScope::AllAccessible => {}
        }

        let limit = req.limit.clamp(1, 50);
        let raw_hits = self
            .ctx
            .vectors
            .search_vectors(&query_vec, &filter, limit)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;

        let mut hits = Vec::with_capacity(raw_hits.len());
        for vh in raw_hits {
            let Some(asset) = self
                .ctx
                .metadata
                .get_asset(&vh.payload.asset_id)
                .await
                .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
            else {
                continue;
            };
            let node_status = self
                .ctx
                .metadata
                .get_node(&asset.node_id)
                .await
                .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
                .map(|n| n.status)
                .unwrap_or(NodeStatus::Offline);

            hits.push(AssetSearchHit {
                asset_id: asset.id,
                node_id: asset.node_id,
                owner_id: asset.owner_id,
                space_id: asset.space_id,
                visibility: asset.visibility,
                license: asset.license,
                node_status,
                modality: asset.modality,
                rel_path: asset.rel_path,
                score: vh.score as f64,
                matched_shot_id: (vh.payload.entity_type
                    == atujii_proto::VectorEntityType::VideoShot)
                    .then_some(vh.payload.entity_id),
                start_ms: None,
                end_ms: None,
                timestamp_ms: vh.payload.timestamp_ms,
                view_angle: vh.payload.view_angle,
                summary: asset.ai_summary,
                snippet: None,
                width: asset.width,
                height: asset.height,
                duration_ms: asset.duration_ms,
            });
        }

        Ok(SearchSimilarResponse {
            embedding_model_id: model_id,
            hits,
        })
    }

    pub async fn handle_get_asset_detail(
        &self,
        req: GetAssetDetailRequest,
    ) -> Result<GetAssetDetailResponse, ErrorData> {
        let Some(detail) = self
            .ctx
            .metadata
            .get_asset_detail(&req.asset_id)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
        else {
            return Err(ErrorData::resource_not_found(
                format!("asset '{}' not found", req.asset_id),
                None,
            ));
        };

        let node_status = self
            .ctx
            .metadata
            .get_node(&detail.asset.node_id)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
            .map(|n| n.status)
            .unwrap_or(NodeStatus::Offline);

        Ok(GetAssetDetailResponse {
            detail,
            node_status,
        })
    }

    pub async fn handle_inspect_video_frames(
        &self,
        req: InspectVideoFramesRequest,
    ) -> Result<InspectVideoFramesResponse, ErrorData> {
        let (asset, video_path) = self
            .resolve_local_asset_file(&req.asset_id, Some(Modality::Video))
            .await?;

        let grid_tok = sanitize_filename_token(&req.grid);
        let rel = format!(
            "contact_sheets/{}_{}_{}_{}.png",
            sanitize_filename_token(&asset.id),
            req.start_ms.max(0),
            req.end_ms.max(0),
            grid_tok
        );
        let out_path = self.ctx.cache_dir.join(&rel);

        let frame_timestamps_ms = self
            .ctx
            .video_pipeline
            .render_contact_sheet(&video_path, req.start_ms, req.end_ms, &req.grid, &out_path)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;

        Ok(InspectVideoFramesResponse {
            asset_id: asset.id,
            contact_sheet_path: Some(out_path.to_string_lossy().into_owned()),
            contact_sheet_url: self.ctx.cache_download_url(&rel),
            frame_timestamps_ms,
        })
    }

    pub async fn handle_inspect_3d_views(
        &self,
        req: Inspect3dViewsRequest,
    ) -> Result<Inspect3dViewsResponse, ErrorData> {
        let asset = self
            .ctx
            .metadata
            .get_asset(&req.asset_id)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
            .ok_or_else(|| {
                ErrorData::resource_not_found(format!("asset '{}' not found", req.asset_id), None)
            })?;

        if asset.modality != Modality::Model3d {
            return Err(ErrorData::new(
                ErrorCode::INVALID_PARAMS,
                format!("asset '{}' is not a 3D model", req.asset_id),
                None,
            ));
        }

        let mut views = self
            .ctx
            .metadata
            .list_model_views(&asset.id)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;

        // Render standard 4 views on-demand if not yet materialized
        if views.is_empty()
            && let Ok((_, model_path)) = self
                .resolve_local_asset_file(&asset.id, Some(Modality::Model3d))
                .await
        {
            let rendered = self
                .ctx
                .model3d_pipeline
                .render_standard_views(&model_path, &asset.id, &self.ctx.cache_dir.join("3d_views"))
                .await
                .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;
            self.ctx
                .metadata
                .replace_model_views(&asset.id, &rendered)
                .await
                .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;
            views = rendered;
        }

        let view_pairs: Vec<(ModelViewAngle, String)> = views
            .into_iter()
            .map(|v| {
                let full_or_url = self
                    .ctx
                    .cache_download_url(&v.proxy_path)
                    .unwrap_or_else(|| {
                        Path::new(&self.ctx.cache_dir)
                            .join(&v.proxy_path)
                            .to_string_lossy()
                            .into_owned()
                    });
                (v.view_angle, full_or_url)
            })
            .collect();

        Ok(Inspect3dViewsResponse {
            asset_id: asset.id,
            views: view_pairs,
            metadata: asset.extra_meta,
        })
    }

    pub async fn handle_extract_frame(
        &self,
        req: ExtractFrameRequest,
    ) -> Result<ExtractFrameResponse, ErrorData> {
        let (asset, video_path) = self
            .resolve_local_asset_file(&req.asset_id, Some(Modality::Video))
            .await?;

        let ext = match req.format.trim().to_ascii_lowercase().as_str() {
            "png" => "png",
            "webp" => "webp",
            "jpg" | "jpeg" => "jpg",
            other => {
                return Err(ErrorData::new(
                    ErrorCode::INVALID_PARAMS,
                    format!("unsupported frame format '{other}' (expected png, webp, or jpg)"),
                    None,
                ));
            }
        };

        let rel = format!(
            "frames/{}_{}ms.{ext}",
            sanitize_filename_token(&asset.id),
            req.timestamp_ms.max(0)
        );
        let out_path = self.ctx.cache_dir.join(&rel);

        self.ctx
            .video_pipeline
            .extract_frame(&video_path, req.timestamp_ms, &out_path)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;

        Ok(ExtractFrameResponse {
            asset_id: asset.id,
            timestamp_ms: req.timestamp_ms,
            local_path: Some(out_path.to_string_lossy().into_owned()),
            download_url: self.ctx.cache_download_url(&rel),
        })
    }

    pub async fn handle_extract_clip(
        &self,
        req: ExtractClipRequest,
    ) -> Result<ExtractClipResponse, ErrorData> {
        let (asset, video_path) = self
            .resolve_local_asset_file(&req.asset_id, Some(Modality::Video))
            .await?;

        let rel = format!(
            "clips/{}_{}_{}.mp4",
            sanitize_filename_token(&asset.id),
            req.start_ms.max(0),
            req.end_ms.max(0)
        );
        let out_path = self.ctx.cache_dir.join(&rel);

        self.ctx
            .video_pipeline
            .extract_clip(
                &video_path,
                req.start_ms,
                req.end_ms,
                req.transcode,
                &out_path,
            )
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;

        Ok(ExtractClipResponse {
            asset_id: asset.id,
            start_ms: req.start_ms,
            end_ms: req.end_ms,
            local_path: Some(out_path.to_string_lossy().into_owned()),
            download_url: self.ctx.cache_download_url(&rel),
        })
    }

    pub async fn handle_render_3d_pass(
        &self,
        req: Render3dPassRequest,
    ) -> Result<Render3dPassResponse, ErrorData> {
        let (asset, model_path) = self
            .resolve_local_asset_file(&req.asset_id, Some(Modality::Model3d))
            .await?;

        let pass_name = serde_json::to_value(req.pass)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_else(|| "rgb".to_string());
        let rel = format!(
            "renders/{}_{}_{}_{}x{}.png",
            sanitize_filename_token(&asset.id),
            sanitize_filename_token(&req.camera_angle),
            pass_name,
            req.width,
            req.height
        );
        let out_path = self.ctx.cache_dir.join(&rel);

        self.ctx
            .model3d_pipeline
            .render_pass(
                &model_path,
                &req.camera_angle,
                req.pass,
                req.width,
                req.height,
                &out_path,
            )
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;

        Ok(Render3dPassResponse {
            asset_id: asset.id,
            pass: req.pass,
            local_path: Some(out_path.to_string_lossy().into_owned()),
            download_url: self.ctx.cache_download_url(&rel),
        })
    }

    pub async fn handle_ingest_generated(
        &self,
        req: IngestGeneratedRequest,
    ) -> Result<IngestGeneratedResponse, ErrorData> {
        // Verify source asset exists before recording lineage
        let _source = self
            .ctx
            .metadata
            .get_asset(&req.source_asset_id)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
            .ok_or_else(|| {
                ErrorData::resource_not_found(
                    format!("source_asset_id '{}' not found", req.source_asset_id),
                    None,
                )
            })?;

        let src_file = PathBuf::from(&req.file_path);
        if !src_file.is_file() {
            return Err(ErrorData::new(
                ErrorCode::INVALID_PARAMS,
                format!("generated file '{}' does not exist", req.file_path),
                None,
            ));
        }

        let node = self
            .ctx
            .metadata
            .get_node(&self.ctx.node_id)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
            .ok_or_else(|| {
                ErrorData::resource_not_found(format!("node '{}' not found", self.ctx.node_id), None)
            })?;

        let first_root = node.root_paths.first().ok_or_else(|| {
            ErrorData::new(
                ErrorCode::INTERNAL_ERROR,
                "node has no configured watch_roots to store generated assets",
                None,
            )
        })?;

        // Use matching watch_root directly if file is already inside one; otherwise copy into `<first_root>/generated/`
        let (target_rule, target_file) = if let Some(matching) = node.root_paths.iter().find(|r| {
            let rp = Path::new(&r.path);
            src_file.starts_with(rp)
                || rp
                    .canonicalize()
                    .ok()
                    .zip(src_file.canonicalize().ok())
                    .is_some_and(|(cr, cf)| cf.starts_with(&cr))
        }) {
            (matching.clone(), src_file)
        } else {
            let gen_dir = Path::new(&first_root.path).join("generated");
            tokio::fs::create_dir_all(&gen_dir)
                .await
                .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;
            let fname = src_file
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("generated.bin");
            let dest = gen_dir.join(format!("{}_{}", new_uuid_v7(), fname));
            tokio::fs::copy(&src_file, &dest)
                .await
                .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;
            (first_root.clone(), dest)
        };

        let scanner = IncrementalScanner::new(
            self.ctx.node_id.clone(),
            self.ctx.owner_id.clone(),
            self.ctx.metadata.clone(),
            self.ctx.jobs.clone(),
            Some(self.ctx.video_pipeline.clone()),
        );

        let output_asset_id = match scanner
            .ingest_single_file(&target_rule, &target_file)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
        {
            SingleFileOutcome::Added { asset_id, .. }
            | SingleFileOutcome::Updated { asset_id, .. } => asset_id,
            SingleFileOutcome::SkippedUnchanged => {
                // Already indexed at this exact path; resolve its ID
                let rel = target_file
                    .strip_prefix(&target_rule.path)
                    .map(|p| p.to_string_lossy().into_owned())
                    .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;
                self.ctx
                    .metadata
                    .get_asset_by_path(&self.ctx.node_id, &rel)
                    .await
                    .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?
                    .map(|a| a.id)
                    .ok_or_else(|| {
                        ErrorData::new(
                            ErrorCode::INTERNAL_ERROR,
                            "ingested generated asset not found after scan",
                            None,
                        )
                    })?
            }
            SingleFileOutcome::Ignored => {
                return Err(ErrorData::new(
                    ErrorCode::INVALID_PARAMS,
                    format!("unsupported media extension for '{}'", target_file.display()),
                    None,
                ));
            }
        };

        let lineage_id = new_uuid_v7();
        self.ctx
            .metadata
            .add_lineage(&AssetLineage {
                id: lineage_id.clone(),
                output_asset_id: output_asset_id.clone(),
                source_asset_id: req.source_asset_id,
                source_timestamp_ms: req.source_timestamp_ms,
                role: req.role,
                prompt: req.prompt,
                workflow_json: req.workflow_json,
                created_at: now_unix_ms(),
            })
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;

        Ok(IngestGeneratedResponse {
            output_asset_id,
            lineage_id,
        })
    }
}

#[tool_router]
impl AtujiiMcpServer {
    #[tool(
        name = "search_assets",
        description = "Token-efficient hybrid multimodal recall (FTS5 + SigLIP 2 RRF) across images, video shots, 3D models, and audio. Returns lightweight JSON summaries with owner, license, and node_status."
    )]
    async fn search_assets(
        &self,
        Parameters(req): Parameters<SearchAssetsRequest>,
    ) -> Result<Json<SearchAssetsResponse>, ErrorData> {
        self.handle_search_assets(req).await.map(Json)
    }

    #[tool(
        name = "search_similar",
        description = "Image-to-everything visual similarity search across images, video shots, and 3D model views using the unified SigLIP 2 vector space."
    )]
    async fn search_similar(
        &self,
        Parameters(req): Parameters<SearchSimilarRequest>,
    ) -> Result<Json<SearchSimilarResponse>, ErrorData> {
        self.handle_search_similar(req).await.map(Json)
    }

    #[tool(
        name = "get_asset_detail",
        description = "Returns full structured metadata for an asset: video shot list & transcripts, 3D views & rig/polycount metadata, generative lineage, license, and node status."
    )]
    async fn get_asset_detail(
        &self,
        Parameters(req): Parameters<GetAssetDetailRequest>,
    ) -> Result<Json<GetAssetDetailResponse>, ErrorData> {
        self.handle_get_asset_detail(req).await.map(Json)
    }

    #[tool(
        name = "inspect_video_frames",
        description = "Dynamically renders a timestamped contact sheet (e.g. 4x3 grid) for a video interval so a VLM agent can pick the exact target frame."
    )]
    async fn inspect_video_frames(
        &self,
        Parameters(req): Parameters<InspectVideoFramesRequest>,
    ) -> Result<Json<InspectVideoFramesResponse>, ErrorData> {
        self.handle_inspect_video_frames(req).await.map(Json)
    }

    #[tool(
        name = "inspect_3d_views",
        description = "Returns standard 4-view rendered proxies (front/side/back/iso) and geometry/rig metadata for a 3D model."
    )]
    async fn inspect_3d_views(
        &self,
        Parameters(req): Parameters<Inspect3dViewsRequest>,
    ) -> Result<Json<Inspect3dViewsResponse>, ErrorData> {
        self.handle_inspect_3d_views(req).await.map(Json)
    }

    #[tool(
        name = "extract_frame",
        description = "Losslessly extracts a full-resolution frame at timestamp_ms from the hosting edge node for I2V / ComfyUI workflows."
    )]
    async fn extract_frame(
        &self,
        Parameters(req): Parameters<ExtractFrameRequest>,
    ) -> Result<Json<ExtractFrameResponse>, ErrorData> {
        self.handle_extract_frame(req).await.map(Json)
    }

    #[tool(
        name = "extract_clip",
        description = "Extracts a precise reference video clip [start_ms, end_ms] from the hosting edge node."
    )]
    async fn extract_clip(
        &self,
        Parameters(req): Parameters<ExtractClipRequest>,
    ) -> Result<Json<ExtractClipResponse>, ErrorData> {
        self.handle_extract_clip(req).await.map(Json)
    }

    #[tool(
        name = "render_3d_pass",
        description = "On-demand headless rendering of a 3D model pass (rgb, depth, wireframe, normal) from a requested camera angle via F3D/Blender."
    )]
    async fn render_3d_pass(
        &self,
        Parameters(req): Parameters<Render3dPassRequest>,
    ) -> Result<Json<Render3dPassResponse>, ErrorData> {
        self.handle_render_3d_pass(req).await.map(Json)
    }

    #[tool(
        name = "ingest_generated",
        description = "Ingests a newly AI-generated image or video into the asset index and records generative provenance in asset_lineage."
    )]
    async fn ingest_generated(
        &self,
        Parameters(req): Parameters<IngestGeneratedRequest>,
    ) -> Result<Json<IngestGeneratedResponse>, ErrorData> {
        self.handle_ingest_generated(req).await.map(Json)
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for AtujiiMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "Atujii Agent-First Multimodal Asset Engine. Use search_assets first for token-efficient recall, \
             then inspect_video_frames / inspect_3d_views / get_asset_detail, and finally extract_frame / extract_clip / render_3d_pass.",
        )
    }
}

/// Constructs an Axum-mountable Streamable HTTP MCP service (`POST/GET /mcp`).
pub fn build_streamable_http_service(
    ctx: McpContext,
) -> StreamableHttpService<AtujiiMcpServer, LocalSessionManager> {
    let mut cfg = StreamableHttpServerConfig::default();
    // Allow LAN / NAS / Docker host IPs when bound beyond loopback.
    cfg.allowed_hosts.clear();
    StreamableHttpService::new(
        move || Ok(AtujiiMcpServer::new(ctx.clone())),
        LocalSessionManager::default().into(),
        cfg,
    )
}

/// Runs `AtujiiMcpServer` over stdio for local CLI AI agents.
pub async fn serve_stdio(ctx: McpContext) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let server = AtujiiMcpServer::new(ctx);
    let running = server.serve(rmcp::transport::stdio()).await?;
    running.waiting().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use atujii_ai::DeterministicTestEmbeddingProvider;
    use atujii_core::SqliteDatabase;
    use atujii_indexer::{F3dModelPipeline, FfmpegVideoPipeline, discover_tools};
    use atujii_proto::ToolsConfig;

    #[tokio::test]
    async fn registers_all_eight_phase1_mcp_tools() {
        let db = SqliteDatabase::connect_in_memory().await.unwrap();
        let vec_store = Arc::new(db.vector_store());
        let db_arc = Arc::new(db);
        let tools = discover_tools(&ToolsConfig::default());
        let server = AtujiiMcpServer::new(McpContext {
            node_id: "node-test".to_string(),
            owner_id: "local".to_string(),
            cache_dir: std::env::temp_dir(),
            public_base_url: None,
            metadata: db_arc.clone(),
            vectors: vec_store,
            jobs: db_arc,
            video_pipeline: Arc::new(FfmpegVideoPipeline::from_tools(&tools)),
            model3d_pipeline: Arc::new(F3dModelPipeline::from_tools(&tools)),
            embedder: Arc::new(DeterministicTestEmbeddingProvider::default()),
        });

        let mut names = server.tool_names();
        names.sort();
        assert_eq!(
            names,
            vec![
                "extract_clip",
                "extract_frame",
                "get_asset_detail",
                "ingest_generated",
                "inspect_3d_views",
                "inspect_video_frames",
                "render_3d_pass",
                "search_assets",
                "search_similar",
            ]
        );
    }
}
