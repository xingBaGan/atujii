use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use atujii_ai::{
    AsrProvider, DeterministicTestEmbeddingProvider, EmbeddingProvider, GeminiFallbackProvider,
    OpenAiCompatibleAsrProvider, VlmProvider,
};
use atujii_core::{MetadataStore, SqliteDatabase, VectorStore};
use atujii_indexer::{
    F3dModelPipeline, FfmpegVideoPipeline, Model3dPipeline, VideoPipeline, discover_tools,
};
use atujii_node::server::{HealthResponse, bootstrap_node_state, build_router};
use atujii_node::worker::JobWorker;
use atujii_proto::{
    AsrConfig, DEFAULT_EMBEDDING_MODEL_ID, DEFAULT_SPACE_ID, GeminiFallbackConfig, License,
    NodeConfig, PathMapping, ResolvedAssetPaths, RootPathRule, ToolsConfig, Visibility,
};
use serde_json::{Value, json};
use tempfile::TempDir;

fn write_comfy_png(path: &Path) {
    let file = File::create(path).unwrap();
    let mut encoder = png::Encoder::new(BufWriter::new(file), 32, 32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .add_itxt_chunk(
            "prompt".to_string(),
            r#"{"1":{"class_type":"CLIPTextEncode","inputs":{"text":"霓虹雨夜赛博机甲 neon cyber mech"}}}"#.to_string(),
        )
        .unwrap();
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&vec![128u8; 32 * 32 * 3]).unwrap();
}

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
            "color=c=blue:s=320x180:d=1.2:r=24",
            "-f",
            "lavfi",
            "-i",
            "smptebars=s=320x180:d=1.2:r=24",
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
        .expect("ffmpeg execution failed");
    assert!(status.success());
}

/// Parses either a direct JSON response or an SSE `data: {...}` Streamable HTTP MCP response.
fn parse_mcp_response_body(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') {
        return serde_json::from_str(trimmed).expect("valid JSON-RPC body");
    }
    for line in trimmed.lines() {
        if let Some(json_str) = line.strip_prefix("data:") {
            let candidate = json_str.trim();
            if candidate.starts_with('{') {
                return serde_json::from_str(candidate).expect("valid SSE JSON-RPC data frame");
            }
        }
    }
    panic!("could not find JSON-RPC payload in MCP response:\n{raw}");
}

#[tokio::test]
async fn live_axum_server_bearer_auth_worker_and_streamable_http_mcp_work_end_to_end() {
    let media_dir = TempDir::new().unwrap();
    let work_dir = TempDir::new().unwrap();
    let db_path = work_dir.path().join("node.db");
    let cache_dir = work_dir.path().join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let tools = discover_tools(&ToolsConfig::default());
    let has_ffmpeg = tools.ffmpeg.is_some() && tools.ffprobe.is_some();

    write_comfy_png(&media_dir.path().join("hero_ref.png"));
    if let Some(ref ff) = tools.ffmpeg {
        generate_test_mp4(ff, &media_dir.path().join("cut_clip.mp4"));
    }

    let token = "test-atujii-secret-token";
    let mut cfg = NodeConfig::default();
    cfg.node.id = "node-live-e2e".to_string();
    cfg.node.bearer_token = Some(token.to_string());
    cfg.storage.db_path = db_path.to_string_lossy().into_owned();
    cfg.storage.cache_dir = cache_dir.to_string_lossy().into_owned();
    cfg.storage.watch_roots = vec![RootPathRule {
        path: media_dir.path().to_string_lossy().into_owned(),
        default_space_id: DEFAULT_SPACE_ID.to_string(),
        default_visibility: Visibility::Private,
        default_license: License::Private,
    }];
    cfg.storage.path_mappings = vec![
        PathMapping {
            client_id: "win-gpu".to_string(),
            os: "windows".to_string(),
            mount_prefix: r"Z:\NAS_Media".to_string(),
        },
        PathMapping {
            client_id: "macbook".to_string(),
            os: "macos".to_string(),
            mount_prefix: "/Volumes/NAS_Media".to_string(),
        },
    ];
    let cfg = Arc::new(cfg);

    let db = Arc::new(SqliteDatabase::connect_file(&db_path).await.unwrap());
    let vec_ver = db.sqlite_vec_version().await.unwrap();
    bootstrap_node_state(&db, &cfg, &tools, &[]).await.unwrap();

    let video_pipeline: Arc<dyn VideoPipeline> = Arc::new(FfmpegVideoPipeline::from_tools(&tools));
    let model3d_pipeline: Arc<dyn Model3dPipeline> = Arc::new(F3dModelPipeline::from_tools(&tools));
    let embedder: Arc<dyn EmbeddingProvider> =
        Arc::new(DeterministicTestEmbeddingProvider::default());
    let vlm: Arc<dyn VlmProvider> =
        Arc::new(GeminiFallbackProvider::new(GeminiFallbackConfig::default()));
    let asr: Arc<dyn AsrProvider> = Arc::new(OpenAiCompatibleAsrProvider::new(AsrConfig::default()));

    // Bind ephemeral TCP port
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");

    let app = build_router(
        cfg.clone(),
        db.clone(),
        cache_dir.clone(),
        Some(base_url.clone()),
        video_pipeline.clone(),
        model3d_pipeline.clone(),
        embedder.clone(),
        vec_ver,
    );

    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = reqwest::Client::new();

    // 1. `/health` is public (no bearer required)
    let health: HealthResponse = client
        .get(format!("{base_url}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health.status, "ok");
    assert!(health.embedder_ready);
    assert!(!health.gemini_fallback_enabled);

    // 2. Protected routes reject missing Bearer token
    let unauth = client
        .get(format!("{base_url}/api/v1/node"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    // 3. Trigger incremental scan via authenticated POST /api/v1/scan
    let scan_resp: Vec<Value> = client
        .post(format!("{base_url}/api/v1/scan"))
        .bearer_auth(token)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let expected_assets = if has_ffmpeg { 2 } else { 1 };
    assert_eq!(scan_resp[0]["added"].as_u64(), Some(expected_assets));

    // 4. Drain persistent job queue via JobWorker (VideoShots -> EmbedSiglip)
    let worker = JobWorker {
        cache_dir: cache_dir.clone(),
        metadata: db.clone(),
        vectors: Arc::new(db.vector_store()),
        jobs: db.clone(),
        video_pipeline,
        model3d_pipeline,
        embedder,
        wd_tagger: None,
        vlm,
        asr,
        has_ffmpeg,
        has_f3d: tools.f3d.is_some(),
        has_blender: false,
    };
    let mut drained = 0usize;
    while worker.process_one_job().await.unwrap() {
        drained += 1;
    }
    assert!(drained >= expected_assets as usize);
    assert!(
        db.vector_store()
            .count_vectors(DEFAULT_EMBEDDING_MODEL_ID)
            .await
            .unwrap()
            >= expected_assets
    );

    // 5. Real Streamable HTTP MCP protocol handshake: initialize -> initialized -> tools/list -> tools/call
    let init_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(token)
        .header("Accept", "application/json, text/event-stream")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "atujii-e2e-test", "version": "0.1.0" }
            }
        }))
        .send()
        .await
        .unwrap();
    assert!(init_res.status().is_success(), "MCP init failed: {}", init_res.status());
    let session_id = init_res
        .headers()
        .get("mcp-session-id")
        .expect("missing mcp-session-id header")
        .to_str()
        .unwrap()
        .to_string();
    let init_body = parse_mcp_response_body(&init_res.text().await.unwrap());
    assert!(init_body["result"]["capabilities"]["tools"].is_object());

    // Send initialized notification
    let notif_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(token)
        .header("Accept", "application/json, text/event-stream")
        .header("mcp-session-id", &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .send()
        .await
        .unwrap();
    assert!(notif_res.status().is_success());

    // Call tools/list and verify all 9 Phase-1 + Phase-2 tools are registered over HTTP MCP
    let list_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(token)
        .header("Accept", "application/json, text/event-stream")
        .header("mcp-session-id", &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }))
        .send()
        .await
        .unwrap();
    let list_json = parse_mcp_response_body(&list_res.text().await.unwrap());
    let tool_list = list_json["result"]["tools"].as_array().unwrap();
    assert_eq!(tool_list.len(), 9);

    // Call `search_assets` over Streamable HTTP MCP for our ComfyUI PNG
    let search_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(token)
        .header("Accept", "application/json, text/event-stream")
        .header("mcp-session-id", &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "search_assets",
                "arguments": {
                    "query": "赛博机甲",
                    "limit": 5
                }
            }
        }))
        .send()
        .await
        .unwrap();
    let search_json = parse_mcp_response_body(&search_res.text().await.unwrap());
    let structured = &search_json["result"]["structuredContent"];
    assert!(structured["total"].as_u64().unwrap() >= 1);

    // If ffmpeg is present, call `extract_frame` over MCP and download the resulting PNG via `/files/cache/...`!
    if has_ffmpeg {
        let vid_asset = db
            .get_asset_by_path("node-live-e2e", "cut_clip.mp4")
            .await
            .unwrap()
            .unwrap();

        let extract_res = client
            .post(format!("{base_url}/mcp"))
            .bearer_auth(token)
            .header("Accept", "application/json, text/event-stream")
            .header("mcp-session-id", &session_id)
            .json(&json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "extract_frame",
                    "arguments": {
                        "asset_id": vid_asset.id,
                        "timestamp_ms": 1500,
                        "format": "png"
                    }
                }
            }))
            .send()
            .await
            .unwrap();
        let extract_json = parse_mcp_response_body(&extract_res.text().await.unwrap());
        let dl_url = extract_json["result"]["structuredContent"]["download_url"]
            .as_str()
            .expect("extract_frame must return download_url");

        let png_resp = client
            .get(dl_url)
            .bearer_auth(token)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        assert_eq!(
            png_resp.headers().get("content-type").unwrap().to_str().unwrap(),
            "image/png"
        );
        let png_bytes = png_resp.bytes().await.unwrap();
        assert!(png_bytes.starts_with(b"\x89PNG"));
    }

    // 6. Phase 2: Multi-device zero-copy SMB path resolution + HTTP 206 Partial Content streaming
    let hero_asset = db
        .get_asset_by_path("node-live-e2e", "hero_ref.png")
        .await
        .unwrap()
        .unwrap();
    let resolved: ResolvedAssetPaths = client
        .get(format!(
            "{base_url}/api/v1/assets/{}/paths?client_id=win-gpu",
            hero_asset.id
        ))
        .bearer_auth(token)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        resolved.mapped_local_path.as_deref(),
        Some(r"Z:\NAS_Media\hero_ref.png")
    );
    let stream_url = resolved.stream_url.as_deref().expect("stream_url present");

    // HTTP 206 Partial Content byte range request
    let range_resp = client
        .get(stream_url)
        .bearer_auth(token)
        .header("Range", "bytes=0-15")
        .send()
        .await
        .unwrap();
    assert_eq!(range_resp.status(), reqwest::StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        range_resp.headers().get("accept-ranges").unwrap().to_str().unwrap(),
        "bytes"
    );
    assert!(
        range_resp
            .headers()
            .get("content-range")
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("bytes 0-15/")
    );
    let slice = range_resp.bytes().await.unwrap();
    assert_eq!(slice.len(), 16);
    assert!(slice.starts_with(b"\x89PNG"));

    // Out-of-bounds range returns 416 Range Not Satisfiable
    let bad_range = client
        .get(stream_url)
        .bearer_auth(token)
        .header("Range", "bytes=99999999-")
        .send()
        .await
        .unwrap();
    assert_eq!(bad_range.status(), reqwest::StatusCode::RANGE_NOT_SATISFIABLE);

    // 7. Phase 2: Closed-loop `ingest_generated` MCP tool records asset_lineage
    let external_gen_path = work_dir.path().join("i2v_generated.png");
    write_comfy_png(&external_gen_path);
    let ingest_res = client
        .post(format!("{base_url}/mcp"))
        .bearer_auth(token)
        .header("Accept", "application/json, text/event-stream")
        .header("mcp-session-id", &session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "ingest_generated",
                "arguments": {
                    "file_path": external_gen_path.to_string_lossy(),
                    "source_asset_id": hero_asset.id,
                    "role": "first_frame",
                    "prompt": "cyberpunk rain turnaround"
                }
            }
        }))
        .send()
        .await
        .unwrap();
    let ingest_json = parse_mcp_response_body(&ingest_res.text().await.unwrap());
    let output_asset_id = ingest_json["result"]["structuredContent"]["output_asset_id"]
        .as_str()
        .expect("output_asset_id returned");
    let detail = db.get_asset_detail(output_asset_id).await.unwrap().unwrap();
    assert_eq!(detail.upstream_lineage.len(), 1);
    assert_eq!(detail.upstream_lineage[0].source_asset_id, hero_asset.id);

    // 8. Phase 3 REST endpoints: Spaces, Patch Asset, List Assets, Lineage, ?token= thumb, Legacy Migrate
    let space_resp: Value = client
        .post(format!("{base_url}/api/v1/spaces"))
        .bearer_auth(token)
        .json(&json!({ "id": "team_vfx", "name": "VFX Team", "access_mode": "invite_only" }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(space_resp["id"].as_str(), Some("team_vfx"));

    let patched: Value = client
        .patch(format!("{base_url}/api/v1/assets/{}", hero_asset.id))
        .bearer_auth(token)
        .json(&json!({
            "visibility": "space",
            "license": "cc0",
            "space_id": "team_vfx",
            "rating": 5,
            "tags": ["cyberpunk", "hero_shot"]
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(patched["visibility"].as_str(), Some("space"));
    assert_eq!(patched["rating"].as_i64(), Some(5));

    // `?token=` query auth allows HTML <img> / <video> tags to load thumbnails without custom headers
    let thumb_resp = client
        .get(format!("{base_url}/api/v1/assets/{}/thumb?token={token}", hero_asset.id))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    assert!(thumb_resp.bytes().await.unwrap().starts_with(b"\x89PNG"));

    let lineage_list: Vec<Value> = client
        .get(format!("{base_url}/api/v1/lineage"))
        .bearer_auth(token)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(lineage_list.len(), 1);

    let mig_report: Value = client
        .post(format!("{base_url}/api/v1/migrate/legacy-json"))
        .bearer_auth(token)
        .json(&json!({
            "raw_json": r##"{"images":[{"id":"old-1","name":"legacy_mech.png","path":"D:\\Old\\legacy_mech.png","size":1024,"type":"image","extension":"png","favorite":true,"tags":["mecha"],"tagTranslations":{"zh":["机甲"]},"colors":["#00FFAA"]}]}"##,
            "media_root": "D:/Old"
        }))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mig_report["imported"].as_u64(), Some(1));

    let filtered_assets: Vec<Value> = client
        .get(format!("{base_url}/api/v1/assets?tag=hero_shot&min_rating=5"))
        .bearer_auth(token)
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(filtered_assets.len(), 1);
    assert_eq!(filtered_assets[0]["id"].as_str(), Some(hero_asset.id.as_str()));

    // 9. Path traversal against `/files/cache` must be rejected
    let traversal = client
        .get(format!("{base_url}/files/cache/../../etc/passwd"))
        .bearer_auth(token)
        .send()
        .await
        .unwrap();
    assert!(
        traversal.status() == reqwest::StatusCode::BAD_REQUEST
            || traversal.status() == reqwest::StatusCode::NOT_FOUND
    );

    server_task.abort();
}
