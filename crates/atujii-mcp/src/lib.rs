use std::sync::Arc;

use atujii_core::{FtsSearchQuery, JobQueue, MetadataStore, VectorStore};
use atujii_proto::{
    AssetSearchHit, ExtractClipRequest, ExtractFrameRequest, GetAssetDetailRequest,
    GetAssetDetailResponse, Inspect3dViewsRequest, InspectVideoFramesRequest, NodeStatus,
    Render3dPassRequest, SearchAssetsRequest, SearchAssetsResponse, SearchScope,
    SearchSimilarRequest, Visibility,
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

/// Shared runtime context injected into `AtujiiMcpServer`.
#[derive(Clone)]
pub struct McpContext {
    pub node_id: String,
    pub owner_id: String,
    pub metadata: Arc<dyn MetadataStore>,
    pub vectors: Arc<dyn VectorStore>,
    pub jobs: Arc<dyn JobQueue>,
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
}

fn not_implemented_error(tool_name: &str, phase_note: &str) -> ErrorData {
    ErrorData::new(
        ErrorCode::METHOD_NOT_FOUND,
        format!("tool '{tool_name}' is scaffolded but not yet wired ({phase_note})"),
        None,
    )
}

#[tool_router]
impl AtujiiMcpServer {
    #[tool(
        name = "search_assets",
        description = "Token-efficient multimodal recall across images, video shots, 3D models, and audio. Returns lightweight JSON summaries with owner, license, and node_status."
    )]
    async fn search_assets(
        &self,
        Parameters(req): Parameters<SearchAssetsRequest>,
    ) -> Result<Json<SearchAssetsResponse>, ErrorData> {
        let limit = req.limit.clamp(1, 50);
        let mut fts = FtsSearchQuery::new(req.query, limit);
        fts.modalities = req.modalities;
        fts.licenses = req.licenses;
        fts.online_only = req.online_only;

        match req.scope {
            SearchScope::MyNodes => {
                fts.owner_id = Some(self.ctx.owner_id.clone());
            }
            SearchScope::Space(space_id) => {
                fts.space_ids = vec![space_id];
            }
            SearchScope::Public => {
                fts.visibilities = vec![Visibility::Public];
            }
            SearchScope::AllAccessible => {}
        }

        let hits = self
            .ctx
            .metadata
            .search_fts(&fts)
            .await
            .map_err(|e| ErrorData::new(ErrorCode::INTERNAL_ERROR, e.to_string(), None))?;

        let mapped: Vec<AssetSearchHit> = hits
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

        Ok(Json(SearchAssetsResponse {
            total: mapped.len(),
            hits: mapped,
        }))
    }

    #[tool(
        name = "search_similar",
        description = "Image-to-everything visual similarity search across images, video shots, and 3D model views using the unified SigLIP 2 vector space."
    )]
    async fn search_similar(
        &self,
        Parameters(_req): Parameters<SearchSimilarRequest>,
    ) -> Result<String, ErrorData> {
        Err(not_implemented_error(
            "search_similar",
            "requires SigLIP 2 ONNX inference in Phase 1 Step 2",
        ))
    }

    #[tool(
        name = "get_asset_detail",
        description = "Returns full structured metadata for an asset: video shot list & transcripts, 3D views & rig/polycount metadata, generative lineage, license, and node status."
    )]
    async fn get_asset_detail(
        &self,
        Parameters(req): Parameters<GetAssetDetailRequest>,
    ) -> Result<Json<GetAssetDetailResponse>, ErrorData> {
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

        Ok(Json(GetAssetDetailResponse {
            detail,
            node_status,
        }))
    }

    #[tool(
        name = "inspect_video_frames",
        description = "Dynamically renders a timestamped contact sheet (e.g. 4x3 grid) for a video interval so a VLM agent can pick the exact target frame."
    )]
    async fn inspect_video_frames(
        &self,
        Parameters(_req): Parameters<InspectVideoFramesRequest>,
    ) -> Result<String, ErrorData> {
        Err(not_implemented_error(
            "inspect_video_frames",
            "requires FFmpeg worker pipeline in Phase 1 Step 2",
        ))
    }

    #[tool(
        name = "inspect_3d_views",
        description = "Returns standard 4-view rendered proxies (front/side/back/iso) and geometry/rig metadata for a 3D model."
    )]
    async fn inspect_3d_views(
        &self,
        Parameters(_req): Parameters<Inspect3dViewsRequest>,
    ) -> Result<String, ErrorData> {
        Err(not_implemented_error(
            "inspect_3d_views",
            "requires F3D pipeline in Phase 1 Step 2",
        ))
    }

    #[tool(
        name = "extract_frame",
        description = "Losslessly extracts a full-resolution frame at timestamp_ms from the hosting edge node for I2V / ComfyUI workflows."
    )]
    async fn extract_frame(
        &self,
        Parameters(_req): Parameters<ExtractFrameRequest>,
    ) -> Result<String, ErrorData> {
        Err(not_implemented_error(
            "extract_frame",
            "requires FFmpeg worker pipeline in Phase 1 Step 2",
        ))
    }

    #[tool(
        name = "extract_clip",
        description = "Extracts a precise reference video clip [start_ms, end_ms] from the hosting edge node."
    )]
    async fn extract_clip(
        &self,
        Parameters(_req): Parameters<ExtractClipRequest>,
    ) -> Result<String, ErrorData> {
        Err(not_implemented_error(
            "extract_clip",
            "requires FFmpeg worker pipeline in Phase 1 Step 2",
        ))
    }

    #[tool(
        name = "render_3d_pass",
        description = "On-demand headless rendering of a 3D model pass (rgb, depth, wireframe, normal) from a requested camera angle via F3D/Blender."
    )]
    async fn render_3d_pass(
        &self,
        Parameters(_req): Parameters<Render3dPassRequest>,
    ) -> Result<String, ErrorData> {
        Err(not_implemented_error(
            "render_3d_pass",
            "requires F3D pipeline in Phase 1 Step 2",
        ))
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for AtujiiMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "Atujii Agent-First Multimodal Asset Engine. Use search_assets first for token-efficient recall, \
             then inspect_video_frames / inspect_3d_views / get_asset_detail, and finally extract_frame / render_3d_pass.",
        )
    }
}

/// Constructs an Axum-mountable Streamable HTTP MCP service (`POST/GET /mcp`).
pub fn build_streamable_http_service(
    ctx: McpContext,
) -> StreamableHttpService<AtujiiMcpServer, LocalSessionManager> {
    StreamableHttpService::new(
        move || Ok(AtujiiMcpServer::new(ctx.clone())),
        LocalSessionManager::default().into(),
        StreamableHttpServerConfig::default(),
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
    use atujii_core::SqliteDatabase;

    #[tokio::test]
    async fn registers_all_eight_phase1_mcp_tools() {
        let db = SqliteDatabase::connect_in_memory().await.unwrap();
        let vec_store = Arc::new(db.vector_store());
        let db_arc = Arc::new(db);
        let server = AtujiiMcpServer::new(McpContext {
            node_id: "node-test".to_string(),
            owner_id: "local".to_string(),
            metadata: db_arc.clone(),
            vectors: vec_store,
            jobs: db_arc,
        });

        let mut names = server.tool_names();
        names.sort();
        assert_eq!(
            names,
            vec![
                "extract_clip",
                "extract_frame",
                "get_asset_detail",
                "inspect_3d_views",
                "inspect_video_frames",
                "render_3d_pass",
                "search_assets",
                "search_similar",
            ]
        );
    }
}
