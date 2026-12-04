-- Atujii Phase 1 Initial Schema (Day 1 Multi-Tenant & Federated Registry Ready)
-- Engine: SQLite (WAL + FTS5 + sqlite-vec)
-- Path invariant: all `rel_path` values MUST be POSIX `/` normalized relative paths.

-- 1. Storage / Compute Nodes (local workstation / personal NAS / remote edge peer)
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL DEFAULT 'local',
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('local', 'nas', 'edge_peer')),
    base_url TEXT,
    root_paths_json TEXT NOT NULL DEFAULT '[]',
    path_mappings_json TEXT NOT NULL DEFAULT '[]',
    capabilities_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'online' CHECK (status IN ('online', 'offline', 'degraded')),
    last_seen_at INTEGER
);

CREATE INDEX IF NOT EXISTS idx_nodes_owner_status ON nodes(owner_id, status);

-- 2. Collaboration Spaces (personal / invite-only studio team / public pool)
CREATE TABLE IF NOT EXISTS spaces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    access_mode TEXT NOT NULL CHECK (access_mode IN ('private', 'invite_only', 'public')),
    created_at INTEGER NOT NULL
);

-- Seed default local personal space on Day 1
INSERT OR IGNORE INTO spaces (id, name, access_mode, created_at)
VALUES ('personal', 'Personal', 'private', 0);

-- 3. Unified Multimodal Assets (image | video | model_3d | audio)
CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,                              -- UUIDv7 (globally unique across federated nodes)
    owner_id TEXT NOT NULL DEFAULT 'local',
    node_id TEXT NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    space_id TEXT NOT NULL DEFAULT 'personal' REFERENCES spaces(id),
    visibility TEXT NOT NULL DEFAULT 'private' CHECK (visibility IN ('private', 'space', 'public')),
    license TEXT NOT NULL DEFAULT 'private' CHECK (license IN ('private', 'cc0', 'cc_by', 'commercial_ok')),
    rel_path TEXT NOT NULL,                           -- POSIX '/' normalized relative path
    content_hash TEXT NOT NULL,                       -- BLAKE3 hex digest
    modality TEXT NOT NULL CHECK (modality IN ('image', 'video', 'model_3d', 'audio')),
    ext TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    width INTEGER,
    height INTEGER,
    aspect_ratio REAL,
    duration_ms INTEGER,
    fps REAL,
    dominant_colors_json TEXT NOT NULL DEFAULT '[]',
    extra_meta_json TEXT,
    ai_summary TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    rating INTEGER NOT NULL DEFAULT 0,
    sync_rev INTEGER NOT NULL DEFAULT 0,              -- Monotonic incremental sync revision
    created_at INTEGER NOT NULL,
    indexed_at INTEGER,
    UNIQUE(node_id, rel_path)
);

CREATE INDEX IF NOT EXISTS idx_assets_owner_space_vis ON assets(owner_id, space_id, visibility);
CREATE INDEX IF NOT EXISTS idx_assets_content_hash ON assets(content_hash);
CREATE INDEX IF NOT EXISTS idx_assets_modality ON assets(modality);
CREATE INDEX IF NOT EXISTS idx_assets_license ON assets(license);
CREATE INDEX IF NOT EXISTS idx_assets_sync_rev ON assets(sync_rev);

-- 4. Scene-Segmented Video Shots
CREATE TABLE IF NOT EXISTS video_shots (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    shot_index INTEGER NOT NULL,
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    keyframe_ms INTEGER NOT NULL,
    keyframe_proxy_path TEXT,
    caption TEXT,
    camera_motion TEXT,
    shot_type TEXT,
    transcript TEXT,
    UNIQUE(asset_id, shot_index)
);

CREATE INDEX IF NOT EXISTS idx_video_shots_asset ON video_shots(asset_id, start_ms);

-- 5. 3D Model Rendered Multi-Angle Proxy Views
CREATE TABLE IF NOT EXISTS model_views (
    id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    view_angle TEXT NOT NULL CHECK (view_angle IN ('front', 'side', 'back', 'iso', 'wireframe')),
    proxy_path TEXT NOT NULL,
    UNIQUE(asset_id, view_angle)
);

CREATE INDEX IF NOT EXISTS idx_model_views_asset ON model_views(asset_id);

-- 6. Generative Provenance / Asset Lineage
CREATE TABLE IF NOT EXISTS asset_lineage (
    id TEXT PRIMARY KEY,
    output_asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    source_asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    source_timestamp_ms INTEGER,
    role TEXT NOT NULL CHECK (role IN ('first_frame', 'end_frame', 'style_ref', 'motion_ref', '3d_depth_ref')),
    prompt TEXT,
    workflow_json TEXT,
    created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_lineage_output ON asset_lineage(output_asset_id);
CREATE INDEX IF NOT EXISTS idx_lineage_source ON asset_lineage(source_asset_id);

-- 7. Persistent Asynchronous Job Queue (crash-resilient, priority-scheduled)
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    asset_id TEXT REFERENCES assets(id) ON DELETE CASCADE,
    job_type TEXT NOT NULL CHECK (job_type IN ('ingest', 'video_shots', '3d_views', 'embed_siglip', 'vlm_caption', 'asr', 'sync_push')),
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'succeeded', 'failed', 'cancelled')),
    priority INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    payload_json TEXT,
    error_msg TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_claim ON jobs(status, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_asset ON jobs(asset_id);

-- 8. Local Vector Index Store (queried via sqlite-vec SIMD vec_distance_cosine)
-- Every vector strictly records `embedding_model_id` for cross-node federation safety.
CREATE TABLE IF NOT EXISTS vector_embeddings (
    id TEXT PRIMARY KEY,
    embedding_model_id TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    entity_type TEXT NOT NULL CHECK (entity_type IN ('image', 'video_shot', 'model_view', 'asset_summary')),
    entity_id TEXT NOT NULL,
    asset_id TEXT NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
    owner_id TEXT NOT NULL DEFAULT 'local',
    space_id TEXT NOT NULL DEFAULT 'personal',
    visibility TEXT NOT NULL DEFAULT 'private' CHECK (visibility IN ('private', 'space', 'public')),
    license TEXT NOT NULL DEFAULT 'private' CHECK (license IN ('private', 'cc0', 'cc_by', 'commercial_ok')),
    node_id TEXT NOT NULL,
    modality TEXT NOT NULL CHECK (modality IN ('image', 'video', 'model_3d', 'audio')),
    timestamp_ms INTEGER,
    view_angle TEXT,
    embedding BLOB NOT NULL,                          -- Packed little-endian f32 bytes for sqlite-vec
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_vec_model_acl
    ON vector_embeddings(embedding_model_id, space_id, visibility, modality);
CREATE INDEX IF NOT EXISTS idx_vec_asset ON vector_embeddings(asset_id);
CREATE INDEX IF NOT EXISTS idx_vec_entity ON vector_embeddings(embedding_model_id, entity_type, entity_id);

-- 9. FTS5 Full-Text Search Index over assets + aggregated shot captions/transcripts
CREATE VIRTUAL TABLE IF NOT EXISTS fts_assets USING fts5(
    asset_id UNINDEXED,
    rel_path,
    ai_summary,
    tags_text,
    extra_meta_text,
    shots_caption_text,
    shots_transcript_text,
    tokenize = 'unicode61 remove_diacritics 2'
);

-- Keep fts_assets clean whenever an asset row is deleted (including via direct DELETE)
CREATE TRIGGER IF NOT EXISTS trg_assets_after_delete_fts
AFTER DELETE ON assets
BEGIN
    DELETE FROM fts_assets WHERE asset_id = OLD.id;
END;
