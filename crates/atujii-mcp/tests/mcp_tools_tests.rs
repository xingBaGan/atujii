use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use atujii_ai::{DeterministicTestEmbeddingProvider, EmbeddingProvider};
use atujii_core::{MetadataStore, SqliteDatabase, VectorStore};
use atujii_indexer::{F3dModelPipeline, FfmpegVideoPipeline, discover_tools};
use atujii_mcp::{AtujiiMcpServer, McpContext};
use atujii_proto::{
    Asset, DEFAULT_EMBEDDING_MODEL_ID, DEFAULT_OWNER_ID, DEFAULT_SPACE_ID, ExtractClipRequest,
    ExtractFrameRequest, GetAssetDetailRequest, InspectVideoFramesRequest, License, Modality,
    ModelViewAngle, Node, NodeCapabilities, NodeKind, NodeStatus, RootPathRule,
    SearchAssetsRequest, SearchScope, SearchSimilarRequest, ToolsConfig, VectorEntityType,
    VectorPayload, VectorRecord, Visibility, new_uuid_v7, now_unix_ms,
};
use serde_json::json;
use tempfile::TempDir;

fn generate_test_mp4(ffmpeg: &Path, output: &Path) {
    let status = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=320x180:rate=24",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            output.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg run failed");
    assert!(status.success());
}

#[tokio::test]
async fn mcp_hybrid_search_similar_detail_and_video_delivery_work_end_to_end() {
    let root_dir = TempDir::new().unwrap();
    let cache_dir = TempDir::new().unwrap();
    let tools = discover_tools(&ToolsConfig::default());

    let db = Arc::new(SqliteDatabase::connect_in_memory().await.unwrap());
    let vec_store = Arc::new(db.vector_store());
    let embedder = Arc::new(DeterministicTestEmbeddingProvider::default());

    let node = Node {
        id: "node-mcp-e2e".to_string(),
        owner_id: DEFAULT_OWNER_ID.to_string(),
        name: "E2E Node".to_string(),
        kind: NodeKind::Local,
        base_url: Some("http://127.0.0.1:8787".to_string()),
        root_paths: vec![RootPathRule {
            path: root_dir.path().to_string_lossy().into_owned(),
            default_space_id: DEFAULT_SPACE_ID.to_string(),
            default_visibility: Visibility::Private,
            default_license: License::Private,
        }],
        path_mappings: Vec::new(),
        capabilities: NodeCapabilities::default(),
        status: NodeStatus::Online,
        last_seen_at: Some(now_unix_ms()),
    };
    db.upsert_node(&node).await.unwrap();

    // Create sample image, video, and 3D model assets
    let query_img_path = root_dir.path().join("neon_ref.png");
    let img_bytes = b"synthetic-neon-mecha-rain-image-bytes".to_vec();
    std::fs::write(&query_img_path, &img_bytes).unwrap();

    let video_file = root_dir.path().join("demo.mp4");
    if let Some(ref ff) = tools.ffmpeg {
        generate_test_mp4(ff, &video_file);
    } else {
        std::fs::write(&video_file, b"placeholder").unwrap();
    }

    let now = now_unix_ms();
    let img_asset = Asset {
        id: new_uuid_v7(),
        owner_id: DEFAULT_OWNER_ID.to_string(),
        node_id: node.id.clone(),
        space_id: DEFAULT_SPACE_ID.to_string(),
        visibility: Visibility::Private,
        license: License::Private,
        rel_path: "neon_ref.png".to_string(),
        content_hash: "hash_img_e2e".to_string(),
        modality: Modality::Image,
        ext: "png".to_string(),
        file_size: img_bytes.len() as i64,
        width: Some(1920),
        height: Some(1080),
        aspect_ratio: Some(16.0 / 9.0),
        duration_ms: None,
        fps: None,
        dominant_colors: vec!["#FF00AA".to_string()],
        extra_meta: None,
        ai_summary: Some("赛博朋克雨夜霓虹机甲概念参考图".to_string()),
        tags: vec!["cyberpunk".to_string()],
        rating: 5,
        sync_rev: 1,
        created_at: now,
        indexed_at: Some(now),
    };
    let vid_asset = Asset {
        id: new_uuid_v7(),
        owner_id: DEFAULT_OWNER_ID.to_string(),
        node_id: node.id.clone(),
        space_id: DEFAULT_SPACE_ID.to_string(),
        visibility: Visibility::Private,
        license: License::Private,
        rel_path: "demo.mp4".to_string(),
        content_hash: "hash_vid_e2e".to_string(),
        modality: Modality::Video,
        ext: "mp4".to_string(),
        file_size: 4096,
        width: Some(320),
        height: Some(180),
        aspect_ratio: Some(16.0 / 9.0),
        duration_ms: Some(2000),
        fps: Some(24.0),
        dominant_colors: Vec::new(),
        extra_meta: None,
        ai_summary: Some("实拍测试镜头".to_string()),
        tags: Vec::new(),
        rating: 0,
        sync_rev: 1,
        created_at: now,
        indexed_at: Some(now),
    };
    let model_asset = Asset {
        id: new_uuid_v7(),
        owner_id: DEFAULT_OWNER_ID.to_string(),
        node_id: node.id.clone(),
        space_id: DEFAULT_SPACE_ID.to_string(),
        visibility: Visibility::Private,
        license: License::Private,
        rel_path: "hero_mech.glb".to_string(),
        content_hash: "hash_3d_e2e".to_string(),
        modality: Modality::Model3d,
        ext: "glb".to_string(),
        file_size: 8192,
        width: None,
        height: None,
        aspect_ratio: None,
        duration_ms: None,
        fps: None,
        dominant_colors: Vec::new(),
        extra_meta: Some(json!({ "has_rig": true, "triangle_count": 42000 })),
        ai_summary: Some("绑定机甲 3D 模型".to_string()),
        tags: vec!["mecha".to_string()],
        rating: 4,
        sync_rev: 1,
        created_at: now,
        indexed_at: Some(now),
    };

    db.create_asset(&img_asset).await.unwrap();
    db.create_asset(&vid_asset).await.unwrap();
    db.create_asset(&model_asset).await.unwrap();

    // Index vectors in unified SigLIP 2 vector space across all 3 modalities
    let img_vec = embedder.embed_image_bytes(&img_bytes).await.unwrap();
    let vid_vec = embedder.embed_text("rainy neon alley shot").await.unwrap();
    let m3d_vec = embedder.embed_text("cyberpunk rigged mech").await.unwrap();

    vec_store
        .upsert_vectors(&[
            VectorRecord {
                id: "v1".to_string(),
                payload: VectorPayload {
                    embedding_model_id: DEFAULT_EMBEDDING_MODEL_ID.to_string(),
                    entity_type: VectorEntityType::Image,
                    entity_id: img_asset.id.clone(),
                    asset_id: img_asset.id.clone(),
                    owner_id: DEFAULT_OWNER_ID.to_string(),
                    space_id: DEFAULT_SPACE_ID.to_string(),
                    visibility: Visibility::Private,
                    license: License::Private,
                    node_id: node.id.clone(),
                    modality: Modality::Image,
                    timestamp_ms: None,
                    view_angle: None,
                },
                embedding: img_vec,
            },
            VectorRecord {
                id: "v2".to_string(),
                payload: VectorPayload {
                    embedding_model_id: DEFAULT_EMBEDDING_MODEL_ID.to_string(),
                    entity_type: VectorEntityType::VideoShot,
                    entity_id: "shot-99".to_string(),
                    asset_id: vid_asset.id.clone(),
                    owner_id: DEFAULT_OWNER_ID.to_string(),
                    space_id: DEFAULT_SPACE_ID.to_string(),
                    visibility: Visibility::Private,
                    license: License::Private,
                    node_id: node.id.clone(),
                    modality: Modality::Video,
                    timestamp_ms: Some(1200),
                    view_angle: None,
                },
                embedding: vid_vec,
            },
            VectorRecord {
                id: "v3".to_string(),
                payload: VectorPayload {
                    embedding_model_id: DEFAULT_EMBEDDING_MODEL_ID.to_string(),
                    entity_type: VectorEntityType::ModelView,
                    entity_id: "view-iso".to_string(),
                    asset_id: model_asset.id.clone(),
                    owner_id: DEFAULT_OWNER_ID.to_string(),
                    space_id: DEFAULT_SPACE_ID.to_string(),
                    visibility: Visibility::Private,
                    license: License::Private,
                    node_id: node.id.clone(),
                    modality: Modality::Model3d,
                    timestamp_ms: None,
                    view_angle: Some(ModelViewAngle::Iso),
                },
                embedding: m3d_vec,
            },
        ])
        .await
        .unwrap();

    let server = AtujiiMcpServer::new(McpContext {
        node_id: node.id.clone(),
        owner_id: DEFAULT_OWNER_ID.to_string(),
        cache_dir: cache_dir.path().to_path_buf(),
        public_base_url: Some("http://127.0.0.1:8787".to_string()),
        metadata: db.clone(),
        vectors: vec_store,
        jobs: db.clone(),
        video_pipeline: Arc::new(FfmpegVideoPipeline::from_tools(&tools)),
        model3d_pipeline: Arc::new(F3dModelPipeline::from_tools(&tools)),
        embedder,
    });

    // 1. Hybrid search_assets with pure semantic vector match (video shot timestamp preserved!)
    let sem_resp = server
        .handle_search_assets(SearchAssetsRequest {
            query: "rainy neon alley shot".to_string(),
            modalities: vec![Modality::Video],
            scope: SearchScope::MyNodes,
            licenses: Vec::new(),
            online_only: true,
            aspect_ratio: Some("16:9".to_string()),
            min_res: None,
            has_rig: None,
            min_duration_ms: Some(1000),
            max_duration_ms: Some(5000),
            limit: 5,
        })
        .await
        .unwrap();
    assert_eq!(sem_resp.hits.len(), 1);
    assert_eq!(sem_resp.hits[0].asset_id, vid_asset.id);
    assert_eq!(sem_resp.hits[0].timestamp_ms, Some(1200));
    assert_eq!(sem_resp.hits[0].matched_shot_id.as_deref(), Some("shot-99"));

    // 2. Hybrid search_assets with `has_rig = true` filter on 3D models
    let rig_resp = server
        .handle_search_assets(SearchAssetsRequest {
            query: "机甲".to_string(),
            modalities: vec![Modality::Model3d],
            scope: SearchScope::MyNodes,
            licenses: Vec::new(),
            online_only: false,
            aspect_ratio: None,
            min_res: None,
            has_rig: Some(true),
            min_duration_ms: None,
            max_duration_ms: None,
            limit: 5,
        })
        .await
        .unwrap();
    assert_eq!(rig_resp.hits.len(), 1);
    assert_eq!(rig_resp.hits[0].asset_id, model_asset.id);
    assert_eq!(rig_resp.hits[0].view_angle, Some(ModelViewAngle::Iso));

    // 3. search_similar (image-to-everything) returns exact image at rank #1 with score ~1.0
    let sim_resp = server
        .handle_search_similar(SearchSimilarRequest {
            image_path_or_url: query_img_path.to_string_lossy().into_owned(),
            modalities: Vec::new(),
            scope: SearchScope::MyNodes,
            licenses: Vec::new(),
            limit: 5,
        })
        .await
        .unwrap();
    assert_eq!(sim_resp.embedding_model_id, DEFAULT_EMBEDDING_MODEL_ID);
    assert_eq!(sim_resp.hits[0].asset_id, img_asset.id);
    assert!((sim_resp.hits[0].score - 1.0).abs() < 1e-4);

    // 4. get_asset_detail
    let detail_resp = server
        .handle_get_asset_detail(GetAssetDetailRequest {
            asset_id: model_asset.id.clone(),
        })
        .await
        .unwrap();
    assert_eq!(detail_resp.node_status, NodeStatus::Online);
    assert_eq!(detail_resp.detail.asset.rel_path, "hero_mech.glb");

    // 5. Real FFmpeg MCP tools: inspect_video_frames + extract_frame + extract_clip
    if tools.ffmpeg.is_some() {
        let cs = server
            .handle_inspect_video_frames(InspectVideoFramesRequest {
                asset_id: vid_asset.id.clone(),
                start_ms: 0,
                end_ms: 1800,
                grid: "2x2".to_string(),
            })
            .await
            .unwrap();
        assert_eq!(cs.frame_timestamps_ms.len(), 4);
        assert!(PathBuf::from(cs.contact_sheet_path.unwrap()).is_file());
        assert!(
            cs.contact_sheet_url
                .as_deref()
                .unwrap()
                .starts_with("http://127.0.0.1:8787/files/cache/contact_sheets/")
        );

        let frame = server
            .handle_extract_frame(ExtractFrameRequest {
                asset_id: vid_asset.id.clone(),
                timestamp_ms: 900,
                format: "png".to_string(),
            })
            .await
            .unwrap();
        assert!(PathBuf::from(frame.local_path.unwrap()).is_file());

        let clip = server
            .handle_extract_clip(ExtractClipRequest {
                asset_id: vid_asset.id.clone(),
                start_ms: 200,
                end_ms: 1400,
                transcode: true,
            })
            .await
            .unwrap();
        assert!(PathBuf::from(clip.local_path.unwrap()).is_file());
    }
}
