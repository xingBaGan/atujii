use atujii_core::{
    AssetListFilter, CoreError, FtsSearchQuery, JobQueue, MetadataStore, SqliteDatabase,
    VectorStore, rrf_fuse,
};
use atujii_proto::{
    Asset, AssetLineage, DEFAULT_EMBEDDING_DIM, DEFAULT_EMBEDDING_MODEL_ID, DEFAULT_OWNER_ID,
    DEFAULT_SPACE_ID, EmbeddingContract, JobStatus, JobType, License, LineageRole, Modality,
    ModelView, ModelViewAngle, NewJob, Node, NodeCapabilities, NodeKind, NodeStatus, PathMapping,
    RootPathRule, Space, SpaceAccessMode, VectorEntityType, VectorPayload, VectorRecord,
    VectorSearchFilter, VideoShot, Visibility, new_uuid_v7, now_unix_ms,
};
use serde_json::json;
use tempfile::TempDir;

fn sample_node(id: &str, owner_id: &str, status: NodeStatus) -> Node {
    Node {
        id: id.to_string(),
        owner_id: owner_id.to_string(),
        name: format!("Node {id}"),
        kind: NodeKind::Local,
        base_url: Some("http://192.168.1.50:8787".to_string()),
        root_paths: vec![RootPathRule {
            path: "D:/Assets".to_string(),
            default_space_id: DEFAULT_SPACE_ID.to_string(),
            default_visibility: Visibility::Private,
            default_license: License::Private,
        }],
        path_mappings: vec![PathMapping {
            client_id: "macbook-air".to_string(),
            os: "macos".to_string(),
            mount_prefix: "/Volumes/Assets".to_string(),
        }],
        capabilities: NodeCapabilities {
            ffmpeg: true,
            ffprobe: true,
            f3d: true,
            blender: false,
            gpu: true,
            gpu_backend: Some("cuda".to_string()),
            embedding_models: vec![DEFAULT_EMBEDDING_MODEL_ID.to_string()],
        },
        status,
        last_seen_at: Some(now_unix_ms()),
    }
}

fn sample_asset(
    node_id: &str,
    rel_path: &str,
    modality: Modality,
    content_hash: &str,
) -> Asset {
    let now = now_unix_ms();
    Asset {
        id: new_uuid_v7(),
        owner_id: DEFAULT_OWNER_ID.to_string(),
        node_id: node_id.to_string(),
        space_id: DEFAULT_SPACE_ID.to_string(),
        visibility: Visibility::Private,
        license: License::Private,
        rel_path: rel_path.to_string(),
        content_hash: content_hash.to_string(),
        modality,
        ext: rel_path.rsplit('.').next().unwrap_or("bin").to_string(),
        file_size: 1024 * 1024,
        width: Some(1920),
        height: Some(1080),
        aspect_ratio: Some(16.0 / 9.0),
        duration_ms: if modality == Modality::Video {
            Some(15_000)
        } else {
            None
        },
        fps: if modality == Modality::Video {
            Some(24.0)
        } else {
            None
        },
        dominant_colors: vec!["#0A1128".to_string(), "#FF2A85".to_string()],
        extra_meta: None,
        ai_summary: None,
        tags: Vec::new(),
        rating: 0,
        sync_rev: 1,
        created_at: now,
        indexed_at: Some(now),
    }
}

#[tokio::test]
async fn file_db_enables_wal_and_loads_sqlite_vec() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("nested").join("atujii.db");

    let db = SqliteDatabase::connect_file(&db_path).await.unwrap();
    let mode = db.journal_mode().await.unwrap();
    assert_eq!(mode.to_ascii_lowercase(), "wal");

    let vec_ver = db.sqlite_vec_version().await.unwrap();
    assert!(
        vec_ver.starts_with('v'),
        "unexpected sqlite-vec version: {vec_ver}"
    );

    // Default `personal` space is seeded by initial migration
    let personal = db.get_space(DEFAULT_SPACE_ID).await.unwrap().unwrap();
    assert_eq!(personal.access_mode, SpaceAccessMode::Private);

    // Migrations are idempotent across reconnects
    drop(db);
    let db2 = SqliteDatabase::connect_file(&db_path).await.unwrap();
    assert!(db2.get_space(DEFAULT_SPACE_ID).await.unwrap().is_some());
}

#[tokio::test]
async fn nodes_spaces_assets_crud_and_posix_normalization() {
    let db = SqliteDatabase::connect_in_memory().await.unwrap();

    // Node CRUD
    let node = sample_node("win-gpu-01", "alice", NodeStatus::Online);
    db.upsert_node(&node).await.unwrap();
    let loaded_node = db.get_node("win-gpu-01").await.unwrap().unwrap();
    assert_eq!(loaded_node.owner_id, "alice");
    assert!(loaded_node.capabilities.ffmpeg);
    assert!(loaded_node.capabilities.f3d);
    assert_eq!(loaded_node.path_mappings.len(), 1);
    assert_eq!(loaded_node.path_mappings[0].mount_prefix, "/Volumes/Assets");

    assert!(
        db.update_node_status("win-gpu-01", NodeStatus::Degraded, 123456)
            .await
            .unwrap()
    );
    assert_eq!(
        db.get_node("win-gpu-01").await.unwrap().unwrap().status,
        NodeStatus::Degraded
    );

    // Space CRUD
    let team_space = Space {
        id: "team_cyber".to_string(),
        name: "Cyberpunk Studio".to_string(),
        access_mode: SpaceAccessMode::InviteOnly,
        created_at: now_unix_ms(),
    };
    db.upsert_space(&team_space).await.unwrap();
    assert_eq!(db.list_spaces().await.unwrap().len(), 2);

    // Create asset using Windows backslash path; must be normalized to POSIX '/'
    let mut asset = sample_asset(
        "win-gpu-01",
        r"footage\2026\rain_neon.mp4",
        Modality::Video,
        "blake3_deadbeef01",
    );
    asset.owner_id = "alice".to_string();
    asset.space_id = "team_cyber".to_string();
    asset.visibility = Visibility::Space;
    asset.license = License::CommercialOk;
    asset.ai_summary = Some("赛博朋克雨夜霓虹街道慢推镜头".to_string());
    asset.tags = vec!["cyberpunk".to_string(), "rain".to_string()];
    asset.extra_meta = Some(json!({ "codec": "h265", "camera": "FX3" }));

    db.create_asset(&asset).await.unwrap();

    // Lookup by both Windows and POSIX path returns normalized POSIX rel_path
    let by_win = db
        .get_asset_by_path("win-gpu-01", r"footage\2026\rain_neon.mp4")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(by_win.rel_path, "footage/2026/rain_neon.mp4");
    assert_eq!(by_win.visibility, Visibility::Space);
    assert_eq!(by_win.license, License::CommercialOk);

    let by_hash = db.find_assets_by_hash("blake3_deadbeef01").await.unwrap();
    assert_eq!(by_hash.len(), 1);
    assert_eq!(by_hash[0].id, asset.id);

    // Path traversal must be rejected
    let bad = sample_asset("win-gpu-01", "../escape.png", Modality::Image, "hash_bad");
    assert!(matches!(
        db.create_asset(&bad).await,
        Err(CoreError::InvalidPath(_))
    ));

    // Update asset & verify sync_rev filter
    let mut updated = by_win.clone();
    updated.rating = 5;
    updated.sync_rev = 42;
    assert!(db.update_asset(&updated).await.unwrap());

    let synced = db
        .list_assets(&AssetListFilter {
            space_ids: vec!["team_cyber".to_string()],
            modalities: vec![Modality::Video],
            min_sync_rev: Some(40),
            limit: 10,
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(synced.len(), 1);
    assert_eq!(synced[0].rating, 5);
    assert_eq!(synced[0].sync_rev, 42);
}

#[tokio::test]
async fn video_shots_model_views_lineage_and_cascade_delete() {
    let db = SqliteDatabase::connect_in_memory().await.unwrap();
    db.upsert_node(&sample_node("node-1", "local", NodeStatus::Online))
        .await
        .unwrap();

    let video = sample_asset("node-1", "clips/chase.mp4", Modality::Video, "hash_vid");
    let model = sample_asset("node-1", "models/mecha.glb", Modality::Model3d, "hash_3d");
    let generated = sample_asset(
        "node-1",
        "outputs/i2v_mecha_01.mp4",
        Modality::Video,
        "hash_gen",
    );
    db.create_asset(&video).await.unwrap();
    db.create_asset(&model).await.unwrap();
    db.create_asset(&generated).await.unwrap();

    // Video shots
    let shots = vec![
        VideoShot {
            id: new_uuid_v7(),
            asset_id: video.id.clone(),
            shot_index: 0,
            start_ms: 0,
            end_ms: 4200,
            keyframe_ms: 1800,
            keyframe_proxy_path: Some("cache/shots/s0.webp".to_string()),
            caption: Some("人物回头特写，冷色调电影感".to_string()),
            camera_motion: Some("push_in".to_string()),
            shot_type: Some("close_up".to_string()),
            transcript: Some("小心后面有追兵".to_string()),
        },
        VideoShot {
            id: new_uuid_v7(),
            asset_id: video.id.clone(),
            shot_index: 1,
            start_ms: 4200,
            end_ms: 9800,
            keyframe_ms: 6500,
            keyframe_proxy_path: Some("cache/shots/s1.webp".to_string()),
            caption: Some("雨夜街道飞车追逐".to_string()),
            camera_motion: Some("tracking".to_string()),
            shot_type: Some("wide".to_string()),
            transcript: None,
        },
    ];
    db.replace_video_shots(&video.id, &shots).await.unwrap();

    // 3D four views + wireframe
    let views = vec![
        ModelView {
            id: new_uuid_v7(),
            asset_id: model.id.clone(),
            view_angle: ModelViewAngle::Front,
            proxy_path: r"cache\3d\mecha_front.png".to_string(),
        },
        ModelView {
            id: new_uuid_v7(),
            asset_id: model.id.clone(),
            view_angle: ModelViewAngle::Side,
            proxy_path: "cache/3d/mecha_side.png".to_string(),
        },
        ModelView {
            id: new_uuid_v7(),
            asset_id: model.id.clone(),
            view_angle: ModelViewAngle::Back,
            proxy_path: "cache/3d/mecha_back.png".to_string(),
        },
        ModelView {
            id: new_uuid_v7(),
            asset_id: model.id.clone(),
            view_angle: ModelViewAngle::Iso,
            proxy_path: "cache/3d/mecha_iso.png".to_string(),
        },
    ];
    db.replace_model_views(&model.id, &views).await.unwrap();

    // Generative lineage: generated video uses frame from `video` + 3D depth from `model`
    db.add_lineage(&AssetLineage {
        id: new_uuid_v7(),
        output_asset_id: generated.id.clone(),
        source_asset_id: video.id.clone(),
        source_timestamp_ms: Some(1800),
        role: LineageRole::FirstFrame,
        prompt: Some("cinematic cyberpunk mecha turnaround".to_string()),
        workflow_json: Some(json!({ "engine": "seedance", "steps": 30 })),
        created_at: now_unix_ms(),
    })
    .await
    .unwrap();

    db.add_lineage(&AssetLineage {
        id: new_uuid_v7(),
        output_asset_id: generated.id.clone(),
        source_asset_id: model.id.clone(),
        source_timestamp_ms: None,
        role: LineageRole::Depth3dRef,
        prompt: None,
        workflow_json: None,
        created_at: now_unix_ms(),
    })
    .await
    .unwrap();

    let video_detail = db.get_asset_detail(&video.id).await.unwrap().unwrap();
    assert_eq!(video_detail.video_shots.len(), 2);
    assert_eq!(video_detail.downstream_lineage.len(), 1);
    assert_eq!(
        video_detail.downstream_lineage[0].source_timestamp_ms,
        Some(1800)
    );

    let model_detail = db.get_asset_detail(&model.id).await.unwrap().unwrap();
    assert_eq!(model_detail.model_views.len(), 4);
    assert!(
        model_detail
            .model_views
            .iter()
            .any(|v| v.view_angle == ModelViewAngle::Front
                && v.proxy_path == "cache/3d/mecha_front.png")
    );

    let gen_detail = db.get_asset_detail(&generated.id).await.unwrap().unwrap();
    assert_eq!(gen_detail.upstream_lineage.len(), 2);

    // Deleting `video` cascades shots and lineage cleanly
    assert!(db.delete_asset(&video.id).await.unwrap());
    assert!(db.list_video_shots(&video.id).await.unwrap().is_empty());
    assert_eq!(
        db.list_lineage_for_output(&generated.id)
            .await
            .unwrap()
            .len(),
        1
    );
}

#[tokio::test]
async fn fts5_search_supports_cjk_english_shots_and_acl_filters() {
    let db = SqliteDatabase::connect_in_memory().await.unwrap();
    db.upsert_node(&sample_node("node-online", "alice", NodeStatus::Online))
        .await
        .unwrap();
    db.upsert_node(&sample_node("node-offline", "bob", NodeStatus::Offline))
        .await
        .unwrap();

    let mut img = sample_asset(
        "node-online",
        "concepts/cyberpunk_alley.png",
        Modality::Image,
        "hash_img",
    );
    img.owner_id = "alice".to_string();
    img.visibility = Visibility::Public;
    img.license = License::Cc0;
    img.ai_summary = Some("赛博朋克雨夜霓虹机甲概念原画，仰拍视角".to_string());
    img.tags = vec!["neon".to_string(), "concept_art".to_string()];
    img.extra_meta = Some(json!({ "comfyui_prompt": "volumetric fog, wet asphalt, mech" }));
    db.create_asset(&img).await.unwrap();

    let mut vid = sample_asset(
        "node-online",
        "footage/hero_turnaround.mp4",
        Modality::Video,
        "hash_vid",
    );
    vid.owner_id = "alice".to_string();
    vid.visibility = Visibility::Private;
    vid.ai_summary = Some("室内测试实拍素材".to_string());
    db.create_asset(&vid).await.unwrap();

    // Add video shot with Chinese caption & transcript -> automatically indexed into fts_assets!
    db.replace_video_shots(
        &vid.id,
        &[VideoShot {
            id: new_uuid_v7(),
            asset_id: vid.id.clone(),
            shot_index: 0,
            start_ms: 10_000,
            end_ms: 14_800,
            keyframe_ms: 12_400,
            keyframe_proxy_path: None,
            caption: Some("人物回头特写，慢镜头电影感".to_string()),
            camera_motion: Some("dolly_in".to_string()),
            shot_type: Some("close_up".to_string()),
            transcript: Some("引擎已启动准备起飞".to_string()),
        }],
    )
    .await
    .unwrap();

    let mut offline_model = sample_asset(
        "node-offline",
        "3d/cyber_mech.fbx",
        Modality::Model3d,
        "hash_off",
    );
    offline_model.owner_id = "bob".to_string();
    offline_model.visibility = Visibility::Public;
    offline_model.license = License::CcBy;
    offline_model.ai_summary = Some("赛博朋克重装机甲 3D 绑定模型".to_string());
    db.create_asset(&offline_model).await.unwrap();

    // 1. Mixed Chinese + English search
    let hits = db
        .search_fts(&FtsSearchQuery::new("赛博朋克 neon", 10))
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].asset.id, img.id);

    // 2. Chinese exact-order phrase match: "机甲" matches both img & offline_model, "甲机" matches 0
    let mech_hits = db
        .search_fts(&FtsSearchQuery::new("机甲", 10))
        .await
        .unwrap();
    assert_eq!(mech_hits.len(), 2);

    let reversed_hits = db
        .search_fts(&FtsSearchQuery::new("甲机", 10))
        .await
        .unwrap();
    assert!(reversed_hits.is_empty());

    // 3. `online_only = true` filters out offline_model
    let mut online_q = FtsSearchQuery::new("机甲", 10);
    online_q.online_only = true;
    let online_hits = db.search_fts(&online_q).await.unwrap();
    assert_eq!(online_hits.len(), 1);
    assert_eq!(online_hits[0].asset.id, img.id);

    // 4. Search inside video shot caption AND transcript
    let shot_hits = db
        .search_fts(&FtsSearchQuery::new("人物回头特写", 10))
        .await
        .unwrap();
    assert_eq!(shot_hits.len(), 1);
    assert_eq!(shot_hits[0].asset.id, vid.id);

    let transcript_hits = db
        .search_fts(&FtsSearchQuery::new("准备起飞", 10))
        .await
        .unwrap();
    assert_eq!(transcript_hits.len(), 1);
    assert_eq!(transcript_hits[0].asset.id, vid.id);

    // 5. Prefix + metadata search (`volumet*`)
    let prefix_hits = db
        .search_fts(&FtsSearchQuery::new("volumet*", 10))
        .await
        .unwrap();
    assert_eq!(prefix_hits.len(), 1);
    assert_eq!(prefix_hits[0].asset.id, img.id);

    // 6. Malformed punctuation never crashes FTS5
    let noisy = db
        .search_fts(&FtsSearchQuery::new("foo:bar (baz) -\"*\"", 10))
        .await
        .unwrap();
    assert!(noisy.is_empty());

    // 7. Visibility & license filters
    let mut pub_q = FtsSearchQuery::new("机甲", 10);
    pub_q.visibilities = vec![Visibility::Public];
    pub_q.licenses = vec![License::Cc0];
    let cc0_hits = db.search_fts(&pub_q).await.unwrap();
    assert_eq!(cc0_hits.len(), 1);
    assert_eq!(cc0_hits[0].asset.id, img.id);

    // 8. Deleting asset immediately removes it from FTS5
    db.delete_asset(&img.id).await.unwrap();
    let after_delete = db
        .search_fts(&FtsSearchQuery::new("赛博朋克 neon", 10))
        .await
        .unwrap();
    assert!(after_delete.is_empty());
}

fn basis_vec(dim: usize, idx_a: usize, w_a: f32, idx_b: usize, w_b: f32) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    v[idx_a] = w_a;
    v[idx_b] = w_b;
    v
}

#[tokio::test]
async fn sqlite_vec_store_multimodal_search_model_isolation_and_contracts() {
    let db = SqliteDatabase::connect_in_memory().await.unwrap();
    let vec_store = db.vector_store().with_contract(EmbeddingContract {
        model_id: "alt-test-model-4d".to_string(),
        dimension: 4,
        normalized: true,
        metric: atujii_proto::DistanceMetric::Cosine,
    });

    db.upsert_node(&sample_node("node-1", "alice", NodeStatus::Online))
        .await
        .unwrap();

    let img = sample_asset("node-1", "img/neon.png", Modality::Image, "h1");
    let mut vid = sample_asset("node-1", "vid/rain.mp4", Modality::Video, "h2");
    vid.visibility = Visibility::Public;
    vid.license = License::Cc0;
    let mut m3d = sample_asset("node-1", "3d/mech.glb", Modality::Model3d, "h3");
    m3d.visibility = Visibility::Public;
    m3d.license = License::CommercialOk;

    db.create_asset(&img).await.unwrap();
    db.create_asset(&vid).await.unwrap();
    db.create_asset(&m3d).await.unwrap();

    // 1. Contract enforcement: default SigLIP 2 model MUST be 768-d
    let bad_dim_rec = VectorRecord {
        id: new_uuid_v7(),
        payload: VectorPayload {
            embedding_model_id: DEFAULT_EMBEDDING_MODEL_ID.to_string(),
            entity_type: VectorEntityType::Image,
            entity_id: img.id.clone(),
            asset_id: img.id.clone(),
            owner_id: "alice".to_string(),
            space_id: DEFAULT_SPACE_ID.to_string(),
            visibility: Visibility::Private,
            license: License::Private,
            node_id: "node-1".to_string(),
            modality: Modality::Image,
            timestamp_ms: None,
            view_angle: None,
        },
        embedding: vec![1.0, 0.0, 0.0, 0.0],
    };
    assert!(matches!(
        vec_store.upsert_vector(&bad_dim_rec).await,
        Err(CoreError::VectorDimensionMismatch {
            expected: 768,
            actual: 4,
            ..
        })
    ));

    // 2. Insert real 768-d SigLIP 2 vectors across image, video_shot, and 3D model_view
    let records = vec![
        VectorRecord {
            id: "vec-img".to_string(),
            payload: VectorPayload {
                embedding_model_id: DEFAULT_EMBEDDING_MODEL_ID.to_string(),
                entity_type: VectorEntityType::Image,
                entity_id: img.id.clone(),
                asset_id: img.id.clone(),
                owner_id: "alice".to_string(),
                space_id: DEFAULT_SPACE_ID.to_string(),
                visibility: Visibility::Private,
                license: License::Private,
                node_id: "node-1".to_string(),
                modality: Modality::Image,
                timestamp_ms: None,
                view_angle: None,
            },
            embedding: basis_vec(DEFAULT_EMBEDDING_DIM, 0, 1.0, 1, 0.0),
        },
        VectorRecord {
            id: "vec-vid-shot".to_string(),
            payload: VectorPayload {
                embedding_model_id: DEFAULT_EMBEDDING_MODEL_ID.to_string(),
                entity_type: VectorEntityType::VideoShot,
                entity_id: "shot-01".to_string(),
                asset_id: vid.id.clone(),
                owner_id: "alice".to_string(),
                space_id: DEFAULT_SPACE_ID.to_string(),
                visibility: Visibility::Public,
                license: License::Cc0,
                node_id: "node-1".to_string(),
                modality: Modality::Video,
                timestamp_ms: Some(12_400),
                view_angle: None,
            },
            embedding: basis_vec(DEFAULT_EMBEDDING_DIM, 0, 0.92, 1, 0.39),
        },
        VectorRecord {
            id: "vec-3d-iso".to_string(),
            payload: VectorPayload {
                embedding_model_id: DEFAULT_EMBEDDING_MODEL_ID.to_string(),
                entity_type: VectorEntityType::ModelView,
                entity_id: "view-iso".to_string(),
                asset_id: m3d.id.clone(),
                owner_id: "alice".to_string(),
                space_id: DEFAULT_SPACE_ID.to_string(),
                visibility: Visibility::Public,
                license: License::CommercialOk,
                node_id: "node-1".to_string(),
                modality: Modality::Model3d,
                timestamp_ms: None,
                view_angle: Some(ModelViewAngle::Iso),
            },
            embedding: basis_vec(DEFAULT_EMBEDDING_DIM, 0, 0.60, 1, 0.80),
        },
        // Separate model namespace: MUST NEVER leak into SigLIP 2 search
        VectorRecord {
            id: "vec-alt-model".to_string(),
            payload: VectorPayload {
                embedding_model_id: "alt-test-model-4d".to_string(),
                entity_type: VectorEntityType::Image,
                entity_id: img.id.clone(),
                asset_id: img.id.clone(),
                owner_id: "alice".to_string(),
                space_id: DEFAULT_SPACE_ID.to_string(),
                visibility: Visibility::Private,
                license: License::Private,
                node_id: "node-1".to_string(),
                modality: Modality::Image,
                timestamp_ms: None,
                view_angle: None,
            },
            embedding: vec![1.0, 0.0, 0.0, 0.0],
        },
    ];
    vec_store.upsert_vectors(&records).await.unwrap();
    assert_eq!(
        vec_store
            .count_vectors(DEFAULT_EMBEDDING_MODEL_ID)
            .await
            .unwrap(),
        3
    );
    assert_eq!(
        vec_store.count_vectors("alt-test-model-4d").await.unwrap(),
        1
    );

    // 3. Single multimodal query returns image > video_shot > 3d model in exact cosine rank
    let query_vec = basis_vec(DEFAULT_EMBEDDING_DIM, 0, 1.0, 1, 0.0);
    let hits = vec_store
        .search_vectors(
            &query_vec,
            &VectorSearchFilter::for_model(DEFAULT_EMBEDDING_MODEL_ID),
            10,
        )
        .await
        .unwrap();

    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].id, "vec-img");
    assert!((hits[0].score - 1.0).abs() < 1e-4);
    assert_eq!(hits[1].id, "vec-vid-shot");
    assert_eq!(hits[1].payload.timestamp_ms, Some(12_400));
    assert_eq!(hits[2].id, "vec-3d-iso");
    assert_eq!(hits[2].payload.view_angle, Some(ModelViewAngle::Iso));

    // 4. ACL visibility filter prevents private asset from appearing in public pool search
    let mut pub_filter = VectorSearchFilter::for_model(DEFAULT_EMBEDDING_MODEL_ID);
    pub_filter.visibilities = vec![Visibility::Public];
    let pub_hits = vec_store
        .search_vectors(&query_vec, &pub_filter, 10)
        .await
        .unwrap();
    assert_eq!(pub_hits.len(), 2);
    assert!(pub_hits.iter().all(|h| h.payload.asset_id != img.id));

    // 5. Hybrid RRF fusion smoke check
    let fused = rrf_fuse(
        &[m3d.id.clone(), vid.id.clone()],
        &pub_hits
            .iter()
            .map(|h| h.payload.asset_id.clone())
            .collect::<Vec<_>>(),
        60.0,
        5,
    );
    assert_eq!(fused.len(), 2);

    // 6. Cascade deletion of asset cleans up vectors automatically via FK
    db.delete_asset(&vid.id).await.unwrap();
    assert_eq!(
        vec_store
            .count_vectors(DEFAULT_EMBEDDING_MODEL_ID)
            .await
            .unwrap(),
        2
    );
}

#[tokio::test]
async fn persistent_job_queue_priority_retries_and_crash_recovery() {
    let db = SqliteDatabase::connect_in_memory().await.unwrap();
    db.upsert_node(&sample_node("node-1", "local", NodeStatus::Online))
        .await
        .unwrap();
    let asset = sample_asset("node-1", "vid/a.mp4", Modality::Video, "hash_job");
    db.create_asset(&asset).await.unwrap();

    let low = db
        .enqueue_job(&NewJob {
            asset_id: Some(asset.id.clone()),
            job_type: JobType::VlmCaption,
            priority: 1,
            max_attempts: 2,
            payload: Some(json!({ "lang": "zh" })),
        })
        .await
        .unwrap();

    let high = db
        .enqueue_job(&NewJob {
            asset_id: Some(asset.id.clone()),
            job_type: JobType::VideoShots,
            priority: 10,
            max_attempts: 2,
            payload: None,
        })
        .await
        .unwrap();

    // Highest priority claimed first
    let first = db.claim_next_job(None).await.unwrap().unwrap();
    assert_eq!(first.id, high.id);
    assert_eq!(first.status, JobStatus::Running);
    assert_eq!(first.attempts, 1);

    // Retryable failure with attempts (1) < max_attempts (2) returns job to pending
    let retried = db
        .fail_job(&first.id, "ffmpeg transient error", true)
        .await
        .unwrap();
    assert_eq!(retried.status, JobStatus::Pending);
    assert_eq!(
        retried.error_msg.as_deref(),
        Some("ffmpeg transient error")
    );

    // Filter claim by specific job type skips higher-priority VideoShots and grabs VlmCaption
    let filtered = db
        .claim_next_job(Some(&[JobType::VlmCaption]))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(filtered.id, low.id);
    assert!(db.complete_job(&filtered.id).await.unwrap());
    assert_eq!(
        db.get_job(&filtered.id).await.unwrap().unwrap().status,
        JobStatus::Succeeded
    );

    // Claim high job second time and fail -> hits max_attempts (2) -> permanently failed
    let second = db.claim_next_job(None).await.unwrap().unwrap();
    assert_eq!(second.id, high.id);
    assert_eq!(second.attempts, 2);
    let dead = db.fail_job(&second.id, "corrupt container", true).await.unwrap();
    assert_eq!(dead.status, JobStatus::Failed);

    // Crash recovery test: enqueue and claim a job, then requeue stale running jobs (0ms window)
    let crash_job = db
        .enqueue_job(&NewJob {
            asset_id: Some(asset.id.clone()),
            job_type: JobType::EmbedSiglip,
            priority: 5,
            max_attempts: 3,
            payload: None,
        })
        .await
        .unwrap();
    let claimed = db.claim_next_job(None).await.unwrap().unwrap();
    assert_eq!(claimed.id, crash_job.id);

    let recovered = db.requeue_stale_running_jobs(0).await.unwrap();
    assert_eq!(recovered, 1);
    assert_eq!(
        db.get_job(&crash_job.id).await.unwrap().unwrap().status,
        JobStatus::Pending
    );
}
