use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use std::time::Duration;

use atujii_core::{AssetListFilter, FtsSearchQuery, JobQueue, MetadataStore, SqliteDatabase};
use atujii_indexer::{
    ChromaKeyKind, FfmpegVideoPipeline, IncrementalScanner, VideoPipeline,
    analyze_video_shots_chroma, discover_tools, resolve_asset_local_path, root_namespace_prefix,
    run_root_watcher,
};
use atujii_proto::{
    DEFAULT_OWNER_ID, DEFAULT_SPACE_ID, JobStatus, License, Modality, Node, NodeCapabilities,
    NodeKind, NodeStatus, RootPathRule, ToolsConfig, Visibility, now_unix_ms,
};
use tempfile::TempDir;
use tokio_util::sync::CancellationToken;

fn write_comfy_png(path: &Path) {
    let file = File::create(path).unwrap();
    let mut encoder = png::Encoder::new(BufWriter::new(file), 64, 32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .add_itxt_chunk(
            "prompt".to_string(),
            r#"{"3":{"class_type":"CLIPTextEncode","inputs":{"text":"赛博朋克雨夜机甲概念图 cyberpunk mech"}}}"#.to_string(),
        )
        .unwrap();
    let mut writer = encoder.write_header().unwrap();
    let mut data = Vec::with_capacity(64 * 32 * 3);
    for y in 0..32 {
        for x in 0..64 {
            data.extend_from_slice(&[(x * 3) as u8, (y * 6) as u8, 200]);
        }
    }
    writer.write_image_data(&data).unwrap();
}

fn write_sample_obj(path: &Path) {
    let mut f = File::create(path).unwrap();
    writeln!(f, "o HeroDrone").unwrap();
    writeln!(f, "v 0 0 0").unwrap();
    writeln!(f, "v 1 0 0").unwrap();
    writeln!(f, "v 0 1 0").unwrap();
    writeln!(f, "v 0 0 1").unwrap();
    writeln!(f, "f 1 2 3").unwrap();
    writeln!(f, "f 1 2 4").unwrap();
}

fn generate_two_scene_mp4(ffmpeg: &Path, output: &Path) {
    // 1.5s solid red + 1.5s high-contrast smptebars test pattern -> guaranteed sharp scene cut at ~1.5s
    let status = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x180:d=1.5:r=24",
            "-f",
            "lavfi",
            "-i",
            "smptebars=s=320x180:d=1.5:r=24",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            output.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke ffmpeg");
    assert!(status.success(), "ffmpeg synthetic test video creation failed");
}

#[tokio::test]
async fn incremental_scanner_and_real_ffmpeg_pipelines_work_end_to_end() {
    let tools = discover_tools(&ToolsConfig::default());
    let root_dir = TempDir::new().unwrap();
    let cache_dir = TempDir::new().unwrap();

    // Populate media root with image + 3D OBJ + ignored files + optional real MP4
    let sub_img = root_dir.path().join("concepts");
    let sub_3d = root_dir.path().join("models");
    let sub_vid = root_dir.path().join("footage");
    std::fs::create_dir_all(&sub_img).unwrap();
    std::fs::create_dir_all(&sub_3d).unwrap();
    std::fs::create_dir_all(&sub_vid).unwrap();

    write_comfy_png(&sub_img.join("mech_concept.png"));
    write_sample_obj(&sub_3d.join("drone.obj"));
    std::fs::write(root_dir.path().join("notes.txt"), "ignored").unwrap();
    std::fs::write(root_dir.path().join(".hidden.png"), "ignored").unwrap();

    let has_ffmpeg = tools.ffmpeg.is_some() && tools.ffprobe.is_some();
    let video_path = sub_vid.join("scene_cut.mp4");
    if let Some(ref ff) = tools.ffmpeg {
        generate_two_scene_mp4(ff, &video_path);
    }

    let db = Arc::new(SqliteDatabase::connect_in_memory().await.unwrap());
    let rule = RootPathRule {
        path: root_dir.path().to_string_lossy().into_owned(),
        default_space_id: DEFAULT_SPACE_ID.to_string(),
        default_visibility: Visibility::Private,
        default_license: License::Private,
    };

    db.upsert_node(&Node {
        id: "node-scan-test".to_string(),
        owner_id: DEFAULT_OWNER_ID.to_string(),
        name: "Scanner Test Node".to_string(),
        kind: NodeKind::Local,
        base_url: None,
        root_paths: vec![rule.clone()],
        path_mappings: Vec::new(),
        capabilities: NodeCapabilities::default(),
        status: NodeStatus::Online,
        last_seen_at: Some(now_unix_ms()),
    })
    .await
    .unwrap();

    let video_pipeline = Arc::new(FfmpegVideoPipeline::from_tools(&tools));
    let scanner = IncrementalScanner::new(
        "node-scan-test",
        DEFAULT_OWNER_ID,
        db.clone(),
        db.clone(),
        has_ffmpeg.then(|| video_pipeline.clone() as Arc<dyn VideoPipeline>),
    );

    let expected_assets = if has_ffmpeg { 3 } else { 2 };

    // 1. First scan ingests all assets and queues jobs
    let report1 = scanner.scan_root(&rule).await.unwrap();
    assert!(report1.errors.is_empty(), "scan errors: {:?}", report1.errors);
    assert_eq!(report1.scanned_files, expected_assets);
    assert_eq!(report1.added, expected_assets);
    assert_eq!(report1.updated, 0);
    assert_eq!(report1.skipped_unchanged, 0);
    assert_eq!(report1.queued_jobs, expected_assets);

    // ComfyUI PNG prompt is immediately searchable via FTS5!
    let fts_hits = db
        .search_fts(&FtsSearchQuery::new("赛博朋克 机甲", 10))
        .await
        .unwrap();
    assert_eq!(fts_hits.len(), 1);
    assert_eq!(fts_hits[0].asset.rel_path, "concepts/mech_concept.png");
    assert_eq!(fts_hits[0].asset.width, Some(64));
    assert_eq!(fts_hits[0].asset.height, Some(32));

    // OBJ 3D asset has triangle_count & bbox in extra_meta
    let obj_asset = db
        .get_asset_by_path("node-scan-test", "models/drone.obj")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(obj_asset.modality, Modality::Model3d);
    assert_eq!(
        obj_asset.extra_meta.as_ref().unwrap()["triangle_count"].as_u64(),
        Some(2)
    );

    // 2. Second scan skips all unchanged files (BLAKE3 + size incremental)
    let report2 = scanner.scan_root(&rule).await.unwrap();
    assert_eq!(report2.added, 0);
    assert_eq!(report2.updated, 0);
    assert_eq!(report2.skipped_unchanged, expected_assets);
    assert_eq!(report2.queued_jobs, 0);

    // Jobs exist in persistent queue
    let pending = db
        .list_jobs(Some(JobStatus::Pending), None, 20)
        .await
        .unwrap();
    assert_eq!(pending.len(), expected_assets);

    // 3. Real FFmpeg end-to-end verification (when ffmpeg/ffprobe are present on host)
    if has_ffmpeg {
        let vid_asset = db
            .get_asset_by_path("node-scan-test", "footage/scene_cut.mp4")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(vid_asset.width, Some(320));
        assert_eq!(vid_asset.height, Some(180));
        assert!(vid_asset.duration_ms.unwrap_or(0) >= 2500);

        // Scene split -> should detect 2 distinct shots (red vs smptebars)
        let shots = video_pipeline
            .detect_shots(&video_path, &vid_asset.id, &cache_dir.path().join("shots"))
            .await
            .unwrap();
        assert!(
            shots.len() >= 2,
            "expected >= 2 scenes across red -> smptebars cut, got {}",
            shots.len()
        );
        for s in &shots {
            let proxy = Path::new(s.keyframe_proxy_path.as_deref().unwrap());
            assert!(proxy.is_file(), "shot keyframe proxy missing: {}", proxy.display());
        }
        db.replace_video_shots(&vid_asset.id, &shots).await.unwrap();

        // Contact sheet (3x2 = 6 labeled frames)
        let sheet_path = cache_dir.path().join("contact_sheet.png");
        let ts = video_pipeline
            .render_contact_sheet(&video_path, 0, 2800, "3x2", &sheet_path)
            .await
            .unwrap();
        assert_eq!(ts.len(), 6);
        assert_eq!(ts[0], 0);
        assert_eq!(ts[5], 2800);
        let sheet_img = image::open(&sheet_path).unwrap();
        assert!(sheet_img.width() >= 900);

        // Lossless frame extract
        let frame_path = cache_dir.path().join("frame_2000ms.png");
        video_pipeline
            .extract_frame(&video_path, 2000, &frame_path)
            .await
            .unwrap();
        let frame_img = image::open(&frame_path).unwrap();
        assert_eq!((frame_img.width(), frame_img.height()), (320, 180));

        // Reference clip extract (transcode = true)
        let clip_path = cache_dir.path().join("clip.mp4");
        video_pipeline
            .extract_clip(&video_path, 500, 2000, true, &clip_path)
            .await
            .unwrap();
        let clip_probe = video_pipeline.probe(&clip_path).await.unwrap();
        assert!(clip_probe.duration_ms.unwrap_or(0) >= 1000);
    }
}

#[tokio::test]
async fn fs_watcher_auto_ingests_and_deletes_assets_in_real_time() {
    let root_dir = TempDir::new().unwrap();
    let db = Arc::new(SqliteDatabase::connect_in_memory().await.unwrap());
    let rule = RootPathRule {
        path: root_dir.path().to_string_lossy().into_owned(),
        default_space_id: DEFAULT_SPACE_ID.to_string(),
        default_visibility: Visibility::Private,
        default_license: License::Private,
    };

    db.upsert_node(&Node {
        id: "node-watch-test".to_string(),
        owner_id: DEFAULT_OWNER_ID.to_string(),
        name: "Watch Test Node".to_string(),
        kind: NodeKind::Local,
        base_url: None,
        root_paths: vec![rule.clone()],
        path_mappings: Vec::new(),
        capabilities: NodeCapabilities::default(),
        status: NodeStatus::Online,
        last_seen_at: Some(now_unix_ms()),
    })
    .await
    .unwrap();

    let scanner = Arc::new(IncrementalScanner::new(
        "node-watch-test",
        DEFAULT_OWNER_ID,
        db.clone(),
        db.clone(),
        None,
    ));

    let shutdown = CancellationToken::new();
    let handle = tokio::spawn(run_root_watcher(
        vec![rule],
        scanner,
        150,
        shutdown.clone(),
    ));

    // Give OS watcher a short moment to register
    tokio::time::sleep(Duration::from_millis(250)).await;

    // 1. Drop a brand-new ComfyUI PNG into the watched directory -> expect auto-ingest
    let dropped = root_dir.path().join("auto_dropped.png");
    write_comfy_png(&dropped);

    let mut ingested = false;
    for _ in 0..30 {
        if db
            .get_asset_by_path("node-watch-test", "auto_dropped.png")
            .await
            .unwrap()
            .is_some()
        {
            ingested = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
    }
    assert!(ingested, "watcher did not auto-ingest dropped PNG in time");

    // 2. Delete the file -> expect auto-removal from SQLite + FTS5
    std::fs::remove_file(&dropped).unwrap();

    let mut deleted = false;
    for _ in 0..30 {
        if db
            .get_asset_by_path("node-watch-test", "auto_dropped.png")
            .await
            .unwrap()
            .is_none()
        {
            deleted = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
    }
    assert!(deleted, "watcher did not remove deleted asset in time");

    shutdown.cancel();
    let _ = handle.await;
}

#[tokio::test]
async fn multi_root_prefix_isolates_identical_filenames_and_preserves_legacy_primary() {
    let parent_a = TempDir::new().unwrap();
    let parent_b = TempDir::new().unwrap();
    // Intentionally give BOTH watch roots the exact same folder basename ("assets")
    let root_a = parent_a.path().join("assets");
    let root_b = parent_b.path().join("assets");
    std::fs::create_dir_all(root_a.join("shared")).unwrap();
    std::fs::create_dir_all(root_b.join("shared")).unwrap();

    // Same relative path "shared/model.obj" with DIFFERENT contents in both roots
    let file_a = root_a.join("shared/model.obj");
    let file_b = root_b.join("shared/model.obj");
    std::fs::write(&file_a, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").unwrap();
    std::fs::write(
        &file_b,
        "v 0 0 0\nv 2 0 0\nv 0 2 0\nv 2 2 0\nf 1 2 3\nf 2 4 3\n",
    )
    .unwrap();

    let rule_a = RootPathRule {
        path: root_a.to_string_lossy().into_owned(),
        default_space_id: DEFAULT_SPACE_ID.to_string(),
        default_visibility: Visibility::Private,
        default_license: License::Private,
    };
    let rule_b = RootPathRule {
        path: root_b.to_string_lossy().into_owned(),
        default_space_id: DEFAULT_SPACE_ID.to_string(),
        default_visibility: Visibility::Private,
        default_license: License::Private,
    };

    assert_ne!(
        root_namespace_prefix(&rule_a.path),
        root_namespace_prefix(&rule_b.path),
        "roots with the same basename under different paths must get distinct prefixes"
    );

    let db = Arc::new(SqliteDatabase::connect_in_memory().await.unwrap());
    let mut node = Node {
        id: "node-multi-root".to_string(),
        owner_id: DEFAULT_OWNER_ID.to_string(),
        name: "Multi Root Node".to_string(),
        kind: NodeKind::Local,
        base_url: None,
        root_paths: vec![rule_a.clone()],
        path_mappings: Vec::new(),
        capabilities: NodeCapabilities::default(),
        status: NodeStatus::Online,
        last_seen_at: Some(now_unix_ms()),
    };
    db.upsert_node(&node).await.unwrap();

    let scanner = IncrementalScanner::new(
        "node-multi-root",
        DEFAULT_OWNER_ID,
        db.clone(),
        db.clone(),
        None,
    );

    // Phase 1: Single-root scan stores legacy unprefixed path for root_a
    let rep_a1 = scanner.scan_root(&rule_a).await.unwrap();
    assert_eq!(rep_a1.added, 1);
    let legacy_a = db
        .get_asset_by_path("node-multi-root", "shared/model.obj")
        .await
        .unwrap()
        .unwrap();

    // Phase 2: User adds a 2nd root (root_b) containing the exact same "shared/model.obj"
    node.root_paths.push(rule_b.clone());
    db.upsert_node(&node).await.unwrap();

    // Re-scanning root_a preserves the existing legacy record without duplicating it
    let rep_a2 = scanner.scan_root(&rule_a).await.unwrap();
    assert_eq!(rep_a2.added, 0);
    assert_eq!(rep_a2.skipped_unchanged, 1);

    // Scanning root_b isolates its file under root_b's namespace prefix (zero collision!)
    let rep_b1 = scanner.scan_root(&rule_b).await.unwrap();
    assert_eq!(rep_b1.added, 1);

    let all_assets = db.list_assets(&AssetListFilter::default()).await.unwrap();
    assert_eq!(all_assets.len(), 2, "both roots' model.obj must coexist");

    let expected_b_rel = format!("{}/shared/model.obj", root_namespace_prefix(&rule_b.path));
    let asset_b = db
        .get_asset_by_path("node-multi-root", &expected_b_rel)
        .await
        .unwrap()
        .unwrap();
    assert_ne!(legacy_a.id, asset_b.id);
    assert_ne!(legacy_a.content_hash, asset_b.content_hash);

    // Local path resolution returns the EXACT file for each root
    assert_eq!(
        resolve_asset_local_path(&node, &legacy_a.rel_path).unwrap(),
        file_a
    );
    assert_eq!(
        resolve_asset_local_path(&node, &asset_b.rel_path).unwrap(),
        file_b
    );

    // Deleting root_b's file removes ONLY root_b's asset, leaving root_a untouched
    std::fs::remove_file(&file_b).unwrap();
    assert!(scanner.remove_missing_file(&rule_b, &file_b).await.unwrap());
    assert!(
        resolve_asset_local_path(&node, &asset_b.rel_path).is_none(),
        "deleted prefixed asset must not fall back to another root's same-named file"
    );
    let remaining = db.list_assets(&AssetListFilter::default()).await.unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].id, legacy_a.id);
}

#[tokio::test]
async fn green_screen_meme_video_skips_empty_midpoint_and_captures_peak_action() {
    let tools = discover_tools(&ToolsConfig::default());
    let Some(ref ffmpeg) = tools.ffmpeg else {
        return; // skip cleanly if ffmpeg is not installed
    };
    if tools.ffprobe.is_none() {
        return;
    }

    let tmp = TempDir::new().unwrap();
    let video_path = tmp.path().join("meme_green_screen.mp4");
    let cache_dir = tmp.path().join("shots");

    // Generate a 4-second green-screen MP4:
    //   0.0s .. 2.3s: pure empty green screen (#00DD20) -> 50% midpoint (2.0s) is EMPTY!
    //   2.3s .. 4.0s: bright red foreground square appears in the center on green screen
    let status = Command::new(ffmpeg)
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#00DD20:s=320x180:d=4:r=25,drawbox=x=110:y=40:w=100:h=100:color=red@1.0:t=fill:enable='gte(t,2.3)'",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            video_path.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg failed to synthesize green-screen test mp4");

    let pipeline = FfmpegVideoPipeline::from_tools(&tools);
    let shots = pipeline
        .detect_shots(&video_path, "asset-meme-gs", &cache_dir)
        .await
        .unwrap();
    assert!(!shots.is_empty());

    // Must have captured at least one keyframe AFTER t=2.3s where the red subject is visible
    assert!(
        shots.iter().any(|s| s.keyframe_ms >= 2_300),
        "expected peak-frame sampler to capture action after 2300ms, got shots: {shots:?}"
    );

    let proxy_refs: Vec<Option<&str>> = shots
        .iter()
        .map(|s| s.keyframe_proxy_path.as_deref())
        .collect();
    let summary = analyze_video_shots_chroma(&proxy_refs).unwrap();
    assert_eq!(summary.kind, ChromaKeyKind::GreenScreen);
    assert!(
        summary.max_foreground_ratio > 0.10,
        "expected substantial foreground in peak shot, got {}",
        summary.max_foreground_ratio
    );
    assert!(
        shots[summary.best_shot_index].keyframe_ms >= 2_300,
        "best_shot_index should point to the non-empty action frame"
    );

    // Verify 4x3 Contact Sheet and extract_frame handle exact EOF / past-EOF timestamps cleanly
    let sheet_path = tmp.path().join("contact_sheet.png");
    let sheet_ts = pipeline
        .render_contact_sheet(&video_path, 0, 4_000, "4x3", &sheet_path)
        .await
        .unwrap();
    assert_eq!(sheet_ts.len(), 12);
    assert!(sheet_path.is_file());

    let eof_frame = tmp.path().join("eof_frame.png");
    pipeline
        .extract_frame(&video_path, 4_500, &eof_frame)
        .await
        .unwrap();
    assert!(eof_frame.is_file());
}
