use std::str::FromStr;

use async_trait::async_trait;
use atujii_proto::{
    Asset, AssetDetail, AssetLineage, License, LineageRole, Modality, ModelView, ModelViewAngle,
    Node, NodeCapabilities, NodeKind, NodeStatus, PathMapping, RootPathRule, Space,
    SpaceAccessMode, VideoShot, Visibility, normalize_rel_path,
};
use sqlx::{QueryBuilder, Row, Sqlite, SqliteConnection, sqlite::SqliteRow};

use crate::error::{CoreError, CoreResult};
use crate::fts::{build_fts_match_query, prepare_fts_document};
use crate::sqlite::SqliteDatabase;
use crate::traits::{AssetListFilter, FtsSearchHit, FtsSearchQuery, MetadataStore};

fn parse_enum<T>(field: &'static str, raw: String) -> CoreResult<T>
where
    T: FromStr<Err = String>,
{
    raw.parse::<T>()
        .map_err(|detail| CoreError::DecodeError { field, detail })
}

fn parse_json_or_default<T>(field: &'static str, raw: Option<String>) -> CoreResult<T>
where
    T: serde::de::DeserializeOwned + Default,
{
    match raw {
        Some(s) if !s.trim().is_empty() => {
            serde_json::from_str(&s).map_err(|e| CoreError::DecodeError {
                field,
                detail: e.to_string(),
            })
        }
        _ => Ok(T::default()),
    }
}

fn decode_node(row: &SqliteRow) -> CoreResult<Node> {
    let kind_raw: String = row.try_get("kind")?;
    let status_raw: String = row.try_get("status")?;
    let root_paths_raw: Option<String> = row.try_get("root_paths_json")?;
    let path_mappings_raw: Option<String> = row.try_get("path_mappings_json")?;
    let capabilities_raw: Option<String> = row.try_get("capabilities_json")?;

    Ok(Node {
        id: row.try_get("id")?,
        owner_id: row.try_get("owner_id")?,
        name: row.try_get("name")?,
        kind: parse_enum::<NodeKind>("nodes.kind", kind_raw)?,
        base_url: row.try_get("base_url")?,
        root_paths: parse_json_or_default::<Vec<RootPathRule>>(
            "nodes.root_paths_json",
            root_paths_raw,
        )?,
        path_mappings: parse_json_or_default::<Vec<PathMapping>>(
            "nodes.path_mappings_json",
            path_mappings_raw,
        )?,
        capabilities: parse_json_or_default::<NodeCapabilities>(
            "nodes.capabilities_json",
            capabilities_raw,
        )?,
        status: parse_enum::<NodeStatus>("nodes.status", status_raw)?,
        last_seen_at: row.try_get("last_seen_at")?,
    })
}

fn decode_space(row: &SqliteRow) -> CoreResult<Space> {
    let mode_raw: String = row.try_get("access_mode")?;
    Ok(Space {
        id: row.try_get("id")?,
        name: row.try_get("name")?,
        access_mode: parse_enum::<SpaceAccessMode>("spaces.access_mode", mode_raw)?,
        created_at: row.try_get("created_at")?,
    })
}

fn decode_asset(row: &SqliteRow) -> CoreResult<Asset> {
    let visibility_raw: String = row.try_get("visibility")?;
    let license_raw: String = row.try_get("license")?;
    let modality_raw: String = row.try_get("modality")?;
    let colors_raw: Option<String> = row.try_get("dominant_colors_json")?;
    let extra_raw: Option<String> = row.try_get("extra_meta_json")?;
    let tags_raw: Option<String> = row.try_get("tags_json")?;

    let extra_meta = match extra_raw {
        Some(s) if !s.trim().is_empty() => {
            Some(serde_json::from_str(&s).map_err(|e| CoreError::DecodeError {
                field: "assets.extra_meta_json",
                detail: e.to_string(),
            })?)
        }
        _ => None,
    };

    Ok(Asset {
        id: row.try_get("id")?,
        owner_id: row.try_get("owner_id")?,
        node_id: row.try_get("node_id")?,
        space_id: row.try_get("space_id")?,
        visibility: parse_enum::<Visibility>("assets.visibility", visibility_raw)?,
        license: parse_enum::<License>("assets.license", license_raw)?,
        rel_path: row.try_get("rel_path")?,
        content_hash: row.try_get("content_hash")?,
        modality: parse_enum::<Modality>("assets.modality", modality_raw)?,
        ext: row.try_get("ext")?,
        file_size: row.try_get("file_size")?,
        width: row.try_get("width")?,
        height: row.try_get("height")?,
        aspect_ratio: row.try_get("aspect_ratio")?,
        duration_ms: row.try_get("duration_ms")?,
        fps: row.try_get("fps")?,
        dominant_colors: parse_json_or_default::<Vec<String>>(
            "assets.dominant_colors_json",
            colors_raw,
        )?,
        extra_meta,
        ai_summary: row.try_get("ai_summary")?,
        tags: parse_json_or_default::<Vec<String>>("assets.tags_json", tags_raw)?,
        rating: row.try_get("rating")?,
        sync_rev: row.try_get("sync_rev")?,
        created_at: row.try_get("created_at")?,
        indexed_at: row.try_get("indexed_at")?,
    })
}

fn decode_video_shot(row: &SqliteRow) -> CoreResult<VideoShot> {
    Ok(VideoShot {
        id: row.try_get("id")?,
        asset_id: row.try_get("asset_id")?,
        shot_index: row.try_get("shot_index")?,
        start_ms: row.try_get("start_ms")?,
        end_ms: row.try_get("end_ms")?,
        keyframe_ms: row.try_get("keyframe_ms")?,
        keyframe_proxy_path: row.try_get("keyframe_proxy_path")?,
        caption: row.try_get("caption")?,
        camera_motion: row.try_get("camera_motion")?,
        shot_type: row.try_get("shot_type")?,
        transcript: row.try_get("transcript")?,
    })
}

fn decode_model_view(row: &SqliteRow) -> CoreResult<ModelView> {
    let angle_raw: String = row.try_get("view_angle")?;
    Ok(ModelView {
        id: row.try_get("id")?,
        asset_id: row.try_get("asset_id")?,
        view_angle: parse_enum::<ModelViewAngle>("model_views.view_angle", angle_raw)?,
        proxy_path: row.try_get("proxy_path")?,
    })
}

fn decode_lineage(row: &SqliteRow) -> CoreResult<AssetLineage> {
    let role_raw: String = row.try_get("role")?;
    let workflow_raw: Option<String> = row.try_get("workflow_json")?;
    let workflow_json = match workflow_raw {
        Some(s) if !s.trim().is_empty() => {
            Some(serde_json::from_str(&s).map_err(|e| CoreError::DecodeError {
                field: "asset_lineage.workflow_json",
                detail: e.to_string(),
            })?)
        }
        _ => None,
    };

    Ok(AssetLineage {
        id: row.try_get("id")?,
        output_asset_id: row.try_get("output_asset_id")?,
        source_asset_id: row.try_get("source_asset_id")?,
        source_timestamp_ms: row.try_get("source_timestamp_ms")?,
        role: parse_enum::<LineageRole>("asset_lineage.role", role_raw)?,
        prompt: row.try_get("prompt")?,
        workflow_json,
        created_at: row.try_get("created_at")?,
    })
}

fn flatten_json_text(val: &serde_json::Value, out: &mut Vec<String>) {
    match val {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
        serde_json::Value::Array(arr) => {
            for item in arr {
                flatten_json_text(item, out);
            }
        }
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                out.push(k.clone());
                flatten_json_text(v, out);
            }
        }
        serde_json::Value::Number(n) => out.push(n.to_string()),
        serde_json::Value::Bool(_) | serde_json::Value::Null => {}
    }
}

/// Rebuilds the `fts_assets` document row for a single asset inside an existing connection/tx.
async fn sync_asset_fts_on_conn(conn: &mut SqliteConnection, asset_id: &str) -> CoreResult<()> {
    sqlx::query("DELETE FROM fts_assets WHERE asset_id = ?")
        .bind(asset_id)
        .execute(&mut *conn)
        .await?;

    let asset_row = sqlx::query(
        "SELECT rel_path, ai_summary, tags_json, extra_meta_json FROM assets WHERE id = ?",
    )
    .bind(asset_id)
    .fetch_optional(&mut *conn)
    .await?;

    let Some(asset_row) = asset_row else {
        return Ok(());
    };

    let rel_path: String = asset_row.try_get("rel_path")?;
    let ai_summary: Option<String> = asset_row.try_get("ai_summary")?;
    let tags_raw: Option<String> = asset_row.try_get("tags_json")?;
    let extra_raw: Option<String> = asset_row.try_get("extra_meta_json")?;

    let tags: Vec<String> = parse_json_or_default("assets.tags_json", tags_raw)?;
    let tags_joined = tags.join(" ");

    let extra_text = match extra_raw {
        Some(raw) if !raw.trim().is_empty() => {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                let mut parts = Vec::new();
                flatten_json_text(&val, &mut parts);
                parts.join(" ")
            } else {
                raw
            }
        }
        _ => String::new(),
    };

    let shot_rows = sqlx::query(
        "SELECT caption, camera_motion, shot_type, transcript
         FROM video_shots
         WHERE asset_id = ?
         ORDER BY shot_index ASC",
    )
    .bind(asset_id)
    .fetch_all(&mut *conn)
    .await?;

    let mut captions = Vec::new();
    let mut transcripts = Vec::new();
    for srow in shot_rows {
        if let Some(c) = srow.try_get::<Option<String>, _>("caption")? {
            captions.push(c);
        }
        if let Some(m) = srow.try_get::<Option<String>, _>("camera_motion")? {
            captions.push(m);
        }
        if let Some(st) = srow.try_get::<Option<String>, _>("shot_type")? {
            captions.push(st);
        }
        if let Some(t) = srow.try_get::<Option<String>, _>("transcript")? {
            transcripts.push(t);
        }
    }

    sqlx::query(
        "INSERT INTO fts_assets (
            asset_id, rel_path, ai_summary, tags_text, extra_meta_text,
            shots_caption_text, shots_transcript_text
         ) VALUES (?, ?, ?, ?, ?, ?, ?)",
    )
    .bind(asset_id)
    .bind(prepare_fts_document(&rel_path))
    .bind(prepare_fts_document(ai_summary.as_deref().unwrap_or("")))
    .bind(prepare_fts_document(&tags_joined))
    .bind(prepare_fts_document(&extra_text))
    .bind(prepare_fts_document(&captions.join(" ")))
    .bind(prepare_fts_document(&transcripts.join(" ")))
    .execute(&mut *conn)
    .await?;

    Ok(())
}

fn validate_asset_for_write(asset: &Asset) -> CoreResult<String> {
    if asset.id.trim().is_empty() {
        return Err(CoreError::InvalidInput("asset.id must not be empty".into()));
    }
    if asset.content_hash.trim().is_empty() {
        return Err(CoreError::InvalidInput(
            "asset.content_hash (BLAKE3) must not be empty".into(),
        ));
    }
    Ok(normalize_rel_path(&asset.rel_path)?)
}

#[async_trait]
impl MetadataStore for SqliteDatabase {
    async fn upsert_node(&self, node: &Node) -> CoreResult<()> {
        let root_paths_json = serde_json::to_string(&node.root_paths)?;
        let path_mappings_json = serde_json::to_string(&node.path_mappings)?;
        let capabilities_json = serde_json::to_string(&node.capabilities)?;

        sqlx::query(
            "INSERT INTO nodes (
                id, owner_id, name, kind, base_url, root_paths_json,
                path_mappings_json, capabilities_json, status, last_seen_at
             ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(id) DO UPDATE SET
                owner_id = excluded.owner_id,
                name = excluded.name,
                kind = excluded.kind,
                base_url = excluded.base_url,
                root_paths_json = excluded.root_paths_json,
                path_mappings_json = excluded.path_mappings_json,
                capabilities_json = excluded.capabilities_json,
                status = excluded.status,
                last_seen_at = excluded.last_seen_at",
        )
        .bind(&node.id)
        .bind(&node.owner_id)
        .bind(&node.name)
        .bind(node.kind.as_str())
        .bind(&node.base_url)
        .bind(&root_paths_json)
        .bind(&path_mappings_json)
        .bind(&capabilities_json)
        .bind(node.status.as_str())
        .bind(node.last_seen_at)
        .execute(self.pool())
        .await?;

        Ok(())
    }

    async fn get_node(&self, id: &str) -> CoreResult<Option<Node>> {
        let row = sqlx::query("SELECT * FROM nodes WHERE id = ?")
            .bind(id)
            .fetch_optional(self.pool())
            .await?;

        row.as_ref().map(decode_node).transpose()
    }

    async fn list_nodes(&self, owner_id: Option<&str>) -> CoreResult<Vec<Node>> {
        let rows = if let Some(owner) = owner_id {
            sqlx::query("SELECT * FROM nodes WHERE owner_id = ? ORDER BY name ASC, id ASC")
                .bind(owner)
                .fetch_all(self.pool())
                .await?
        } else {
            sqlx::query("SELECT * FROM nodes ORDER BY name ASC, id ASC")
                .fetch_all(self.pool())
                .await?
        };

        rows.iter().map(decode_node).collect()
    }

    async fn update_node_status(
        &self,
        id: &str,
        status: NodeStatus,
        last_seen_at: i64,
    ) -> CoreResult<bool> {
        let res = sqlx::query("UPDATE nodes SET status = ?, last_seen_at = ? WHERE id = ?")
            .bind(status.as_str())
            .bind(last_seen_at)
            .bind(id)
            .execute(self.pool())
            .await?;

        Ok(res.rows_affected() > 0)
    }

    async fn delete_node(&self, id: &str) -> CoreResult<bool> {
        let mut tx = self.pool().begin().await?;
        let res = sqlx::query("DELETE FROM nodes WHERE id = ?")
            .bind(id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(res.rows_affected() > 0)
    }

    async fn upsert_space(&self, space: &Space) -> CoreResult<()> {
        sqlx::query(
            "INSERT INTO spaces (id, name, access_mode, created_at)
             VALUES (?, ?, ?, ?)
             ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                access_mode = excluded.access_mode",
        )
        .bind(&space.id)
        .bind(&space.name)
        .bind(space.access_mode.as_str())
        .bind(space.created_at)
        .execute(self.pool())
        .await?;

        Ok(())
    }

    async fn get_space(&self, id: &str) -> CoreResult<Option<Space>> {
        let row = sqlx::query("SELECT * FROM spaces WHERE id = ?")
            .bind(id)
            .fetch_optional(self.pool())
            .await?;

        row.as_ref().map(decode_space).transpose()
    }

    async fn list_spaces(&self) -> CoreResult<Vec<Space>> {
        let rows = sqlx::query("SELECT * FROM spaces ORDER BY created_at ASC, id ASC")
            .fetch_all(self.pool())
            .await?;

        rows.iter().map(decode_space).collect()
    }

    async fn delete_space(&self, id: &str) -> CoreResult<bool> {
        let res = sqlx::query("DELETE FROM spaces WHERE id = ?")
            .bind(id)
            .execute(self.pool())
            .await?;
        Ok(res.rows_affected() > 0)
    }

    async fn create_asset(&self, asset: &Asset) -> CoreResult<()> {
        let normalized_path = validate_asset_for_write(asset)?;
        let colors_json = serde_json::to_string(&asset.dominant_colors)?;
        let extra_json = asset
            .extra_meta
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        let tags_json = serde_json::to_string(&asset.tags)?;

        let mut tx = self.pool().begin().await?;
        sqlx::query(
            "INSERT INTO assets (
                id, owner_id, node_id, space_id, visibility, license, rel_path, content_hash,
                modality, ext, file_size, width, height, aspect_ratio, duration_ms, fps,
                dominant_colors_json, extra_meta_json, ai_summary, tags_json, rating,
                sync_rev, created_at, indexed_at
             ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?
             )",
        )
        .bind(&asset.id)
        .bind(&asset.owner_id)
        .bind(&asset.node_id)
        .bind(&asset.space_id)
        .bind(asset.visibility.as_str())
        .bind(asset.license.as_str())
        .bind(&normalized_path)
        .bind(&asset.content_hash)
        .bind(asset.modality.as_str())
        .bind(&asset.ext)
        .bind(asset.file_size)
        .bind(asset.width)
        .bind(asset.height)
        .bind(asset.aspect_ratio)
        .bind(asset.duration_ms)
        .bind(asset.fps)
        .bind(&colors_json)
        .bind(&extra_json)
        .bind(&asset.ai_summary)
        .bind(&tags_json)
        .bind(asset.rating)
        .bind(asset.sync_rev)
        .bind(asset.created_at)
        .bind(asset.indexed_at)
        .execute(&mut *tx)
        .await?;

        sync_asset_fts_on_conn(&mut tx, &asset.id).await?;
        tx.commit().await?;
        Ok(())
    }

    async fn upsert_asset(&self, asset: &Asset) -> CoreResult<()> {
        let normalized_path = validate_asset_for_write(asset)?;
        let colors_json = serde_json::to_string(&asset.dominant_colors)?;
        let extra_json = asset
            .extra_meta
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        let tags_json = serde_json::to_string(&asset.tags)?;

        let mut tx = self.pool().begin().await?;
        sqlx::query(
            "INSERT INTO assets (
                id, owner_id, node_id, space_id, visibility, license, rel_path, content_hash,
                modality, ext, file_size, width, height, aspect_ratio, duration_ms, fps,
                dominant_colors_json, extra_meta_json, ai_summary, tags_json, rating,
                sync_rev, created_at, indexed_at
             ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?
             )
             ON CONFLICT(id) DO UPDATE SET
                owner_id = excluded.owner_id,
                node_id = excluded.node_id,
                space_id = excluded.space_id,
                visibility = excluded.visibility,
                license = excluded.license,
                rel_path = excluded.rel_path,
                content_hash = excluded.content_hash,
                modality = excluded.modality,
                ext = excluded.ext,
                file_size = excluded.file_size,
                width = excluded.width,
                height = excluded.height,
                aspect_ratio = excluded.aspect_ratio,
                duration_ms = excluded.duration_ms,
                fps = excluded.fps,
                dominant_colors_json = excluded.dominant_colors_json,
                extra_meta_json = excluded.extra_meta_json,
                ai_summary = excluded.ai_summary,
                tags_json = excluded.tags_json,
                rating = excluded.rating,
                sync_rev = excluded.sync_rev,
                indexed_at = excluded.indexed_at",
        )
        .bind(&asset.id)
        .bind(&asset.owner_id)
        .bind(&asset.node_id)
        .bind(&asset.space_id)
        .bind(asset.visibility.as_str())
        .bind(asset.license.as_str())
        .bind(&normalized_path)
        .bind(&asset.content_hash)
        .bind(asset.modality.as_str())
        .bind(&asset.ext)
        .bind(asset.file_size)
        .bind(asset.width)
        .bind(asset.height)
        .bind(asset.aspect_ratio)
        .bind(asset.duration_ms)
        .bind(asset.fps)
        .bind(&colors_json)
        .bind(&extra_json)
        .bind(&asset.ai_summary)
        .bind(&tags_json)
        .bind(asset.rating)
        .bind(asset.sync_rev)
        .bind(asset.created_at)
        .bind(asset.indexed_at)
        .execute(&mut *tx)
        .await?;

        sync_asset_fts_on_conn(&mut tx, &asset.id).await?;
        tx.commit().await?;
        Ok(())
    }

    async fn get_asset(&self, id: &str) -> CoreResult<Option<Asset>> {
        let row = sqlx::query("SELECT * FROM assets WHERE id = ?")
            .bind(id)
            .fetch_optional(self.pool())
            .await?;

        row.as_ref().map(decode_asset).transpose()
    }

    async fn get_asset_by_path(&self, node_id: &str, rel_path: &str) -> CoreResult<Option<Asset>> {
        let normalized = normalize_rel_path(rel_path)?;
        let row = sqlx::query("SELECT * FROM assets WHERE node_id = ? AND rel_path = ?")
            .bind(node_id)
            .bind(&normalized)
            .fetch_optional(self.pool())
            .await?;

        row.as_ref().map(decode_asset).transpose()
    }

    async fn find_assets_by_hash(&self, content_hash: &str) -> CoreResult<Vec<Asset>> {
        let rows = sqlx::query(
            "SELECT * FROM assets WHERE content_hash = ? ORDER BY created_at ASC, id ASC",
        )
        .bind(content_hash)
        .fetch_all(self.pool())
        .await?;

        rows.iter().map(decode_asset).collect()
    }

    async fn update_asset(&self, asset: &Asset) -> CoreResult<bool> {
        let normalized_path = validate_asset_for_write(asset)?;
        let colors_json = serde_json::to_string(&asset.dominant_colors)?;
        let extra_json = asset
            .extra_meta
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;
        let tags_json = serde_json::to_string(&asset.tags)?;

        let mut tx = self.pool().begin().await?;
        let res = sqlx::query(
            "UPDATE assets SET
                owner_id = ?,
                node_id = ?,
                space_id = ?,
                visibility = ?,
                license = ?,
                rel_path = ?,
                content_hash = ?,
                modality = ?,
                ext = ?,
                file_size = ?,
                width = ?,
                height = ?,
                aspect_ratio = ?,
                duration_ms = ?,
                fps = ?,
                dominant_colors_json = ?,
                extra_meta_json = ?,
                ai_summary = ?,
                tags_json = ?,
                rating = ?,
                sync_rev = ?,
                indexed_at = ?
             WHERE id = ?",
        )
        .bind(&asset.owner_id)
        .bind(&asset.node_id)
        .bind(&asset.space_id)
        .bind(asset.visibility.as_str())
        .bind(asset.license.as_str())
        .bind(&normalized_path)
        .bind(&asset.content_hash)
        .bind(asset.modality.as_str())
        .bind(&asset.ext)
        .bind(asset.file_size)
        .bind(asset.width)
        .bind(asset.height)
        .bind(asset.aspect_ratio)
        .bind(asset.duration_ms)
        .bind(asset.fps)
        .bind(&colors_json)
        .bind(&extra_json)
        .bind(&asset.ai_summary)
        .bind(&tags_json)
        .bind(asset.rating)
        .bind(asset.sync_rev)
        .bind(asset.indexed_at)
        .bind(&asset.id)
        .execute(&mut *tx)
        .await?;

        if res.rows_affected() > 0 {
            sync_asset_fts_on_conn(&mut tx, &asset.id).await?;
        }
        tx.commit().await?;
        Ok(res.rows_affected() > 0)
    }

    async fn delete_asset(&self, id: &str) -> CoreResult<bool> {
        let mut tx = self.pool().begin().await?;
        let res = sqlx::query("DELETE FROM assets WHERE id = ?")
            .bind(id)
            .execute(&mut *tx)
            .await?;
        // Trigger already cleans `fts_assets`, but keep explicit cleanup in tx as defense-in-depth.
        sqlx::query("DELETE FROM fts_assets WHERE asset_id = ?")
            .bind(id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(res.rows_affected() > 0)
    }

    async fn list_assets(&self, filter: &AssetListFilter) -> CoreResult<Vec<Asset>> {
        let mut qb: QueryBuilder<Sqlite> = QueryBuilder::new("SELECT * FROM assets WHERE 1=1");

        if let Some(ref owner_id) = filter.owner_id {
            qb.push(" AND owner_id = ").push_bind(owner_id);
        }
        if let Some(ref node_id) = filter.node_id {
            qb.push(" AND node_id = ").push_bind(node_id);
        }
        if !filter.space_ids.is_empty() {
            qb.push(" AND space_id IN (");
            let mut sep = qb.separated(", ");
            for s in &filter.space_ids {
                sep.push_bind(s);
            }
            qb.push(")");
        }
        if !filter.visibilities.is_empty() {
            qb.push(" AND visibility IN (");
            let mut sep = qb.separated(", ");
            for v in &filter.visibilities {
                sep.push_bind(v.as_str());
            }
            qb.push(")");
        }
        if !filter.licenses.is_empty() {
            qb.push(" AND license IN (");
            let mut sep = qb.separated(", ");
            for l in &filter.licenses {
                sep.push_bind(l.as_str());
            }
            qb.push(")");
        }
        if !filter.modalities.is_empty() {
            qb.push(" AND modality IN (");
            let mut sep = qb.separated(", ");
            for m in &filter.modalities {
                sep.push_bind(m.as_str());
            }
            qb.push(")");
        }
        if let Some(min_rev) = filter.min_sync_rev {
            qb.push(" AND sync_rev >= ").push_bind(min_rev);
        }

        qb.push(" ORDER BY created_at DESC, id DESC");
        let limit = if filter.limit == 0 { 100 } else { filter.limit };
        qb.push(" LIMIT ").push_bind(limit as i64);
        if filter.offset > 0 {
            qb.push(" OFFSET ").push_bind(filter.offset as i64);
        }

        let rows = qb.build().fetch_all(self.pool()).await?;
        rows.iter().map(decode_asset).collect()
    }

    async fn get_asset_detail(&self, id: &str) -> CoreResult<Option<AssetDetail>> {
        let Some(asset) = self.get_asset(id).await? else {
            return Ok(None);
        };
        let video_shots = self.list_video_shots(id).await?;
        let model_views = self.list_model_views(id).await?;
        let upstream_lineage = self.list_lineage_for_output(id).await?;
        let downstream_lineage = self.list_lineage_for_source(id).await?;

        Ok(Some(AssetDetail {
            asset,
            video_shots,
            model_views,
            upstream_lineage,
            downstream_lineage,
        }))
    }

    async fn replace_video_shots(&self, asset_id: &str, shots: &[VideoShot]) -> CoreResult<()> {
        let mut tx = self.pool().begin().await?;
        sqlx::query("DELETE FROM video_shots WHERE asset_id = ?")
            .bind(asset_id)
            .execute(&mut *tx)
            .await?;

        for shot in shots {
            if shot.asset_id != asset_id {
                return Err(CoreError::InvalidInput(format!(
                    "video shot '{}' asset_id '{}' does not match '{}'",
                    shot.id, shot.asset_id, asset_id
                )));
            }
            if shot.end_ms < shot.start_ms {
                return Err(CoreError::InvalidInput(format!(
                    "video shot '{}' has end_ms ({}) < start_ms ({})",
                    shot.id, shot.end_ms, shot.start_ms
                )));
            }
            sqlx::query(
                "INSERT INTO video_shots (
                    id, asset_id, shot_index, start_ms, end_ms, keyframe_ms,
                    keyframe_proxy_path, caption, camera_motion, shot_type, transcript
                 ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            )
            .bind(&shot.id)
            .bind(&shot.asset_id)
            .bind(shot.shot_index)
            .bind(shot.start_ms)
            .bind(shot.end_ms)
            .bind(shot.keyframe_ms)
            .bind(&shot.keyframe_proxy_path)
            .bind(&shot.caption)
            .bind(&shot.camera_motion)
            .bind(&shot.shot_type)
            .bind(&shot.transcript)
            .execute(&mut *tx)
            .await?;
        }

        sync_asset_fts_on_conn(&mut tx, asset_id).await?;
        tx.commit().await?;
        Ok(())
    }

    async fn upsert_video_shot(&self, shot: &VideoShot) -> CoreResult<()> {
        if shot.end_ms < shot.start_ms {
            return Err(CoreError::InvalidInput(format!(
                "video shot '{}' has end_ms ({}) < start_ms ({})",
                shot.id, shot.end_ms, shot.start_ms
            )));
        }

        let mut tx = self.pool().begin().await?;
        sqlx::query(
            "INSERT INTO video_shots (
                id, asset_id, shot_index, start_ms, end_ms, keyframe_ms,
                keyframe_proxy_path, caption, camera_motion, shot_type, transcript
             ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(id) DO UPDATE SET
                shot_index = excluded.shot_index,
                start_ms = excluded.start_ms,
                end_ms = excluded.end_ms,
                keyframe_ms = excluded.keyframe_ms,
                keyframe_proxy_path = excluded.keyframe_proxy_path,
                caption = excluded.caption,
                camera_motion = excluded.camera_motion,
                shot_type = excluded.shot_type,
                transcript = excluded.transcript",
        )
        .bind(&shot.id)
        .bind(&shot.asset_id)
        .bind(shot.shot_index)
        .bind(shot.start_ms)
        .bind(shot.end_ms)
        .bind(shot.keyframe_ms)
        .bind(&shot.keyframe_proxy_path)
        .bind(&shot.caption)
        .bind(&shot.camera_motion)
        .bind(&shot.shot_type)
        .bind(&shot.transcript)
        .execute(&mut *tx)
        .await?;

        sync_asset_fts_on_conn(&mut tx, &shot.asset_id).await?;
        tx.commit().await?;
        Ok(())
    }

    async fn list_video_shots(&self, asset_id: &str) -> CoreResult<Vec<VideoShot>> {
        let rows = sqlx::query(
            "SELECT * FROM video_shots WHERE asset_id = ? ORDER BY shot_index ASC, start_ms ASC",
        )
        .bind(asset_id)
        .fetch_all(self.pool())
        .await?;

        rows.iter().map(decode_video_shot).collect()
    }

    async fn delete_video_shots(&self, asset_id: &str) -> CoreResult<u64> {
        let mut tx = self.pool().begin().await?;
        let res = sqlx::query("DELETE FROM video_shots WHERE asset_id = ?")
            .bind(asset_id)
            .execute(&mut *tx)
            .await?;
        sync_asset_fts_on_conn(&mut tx, asset_id).await?;
        tx.commit().await?;
        Ok(res.rows_affected())
    }

    async fn replace_model_views(&self, asset_id: &str, views: &[ModelView]) -> CoreResult<()> {
        let mut tx = self.pool().begin().await?;
        sqlx::query("DELETE FROM model_views WHERE asset_id = ?")
            .bind(asset_id)
            .execute(&mut *tx)
            .await?;

        for view in views {
            if view.asset_id != asset_id {
                return Err(CoreError::InvalidInput(format!(
                    "model view '{}' asset_id '{}' does not match '{}'",
                    view.id, view.asset_id, asset_id
                )));
            }
            let proxy_path = normalize_rel_path(&view.proxy_path)?;
            sqlx::query(
                "INSERT INTO model_views (id, asset_id, view_angle, proxy_path)
                 VALUES (?, ?, ?, ?)",
            )
            .bind(&view.id)
            .bind(&view.asset_id)
            .bind(view.view_angle.as_str())
            .bind(&proxy_path)
            .execute(&mut *tx)
            .await?;
        }

        tx.commit().await?;
        Ok(())
    }

    async fn upsert_model_view(&self, view: &ModelView) -> CoreResult<()> {
        let proxy_path = normalize_rel_path(&view.proxy_path)?;
        sqlx::query(
            "INSERT INTO model_views (id, asset_id, view_angle, proxy_path)
             VALUES (?, ?, ?, ?)
             ON CONFLICT(asset_id, view_angle) DO UPDATE SET
                id = excluded.id,
                proxy_path = excluded.proxy_path",
        )
        .bind(&view.id)
        .bind(&view.asset_id)
        .bind(view.view_angle.as_str())
        .bind(&proxy_path)
        .execute(self.pool())
        .await?;

        Ok(())
    }

    async fn list_model_views(&self, asset_id: &str) -> CoreResult<Vec<ModelView>> {
        let rows =
            sqlx::query("SELECT * FROM model_views WHERE asset_id = ? ORDER BY view_angle ASC")
                .bind(asset_id)
                .fetch_all(self.pool())
                .await?;

        rows.iter().map(decode_model_view).collect()
    }

    async fn add_lineage(&self, edge: &AssetLineage) -> CoreResult<()> {
        let workflow_str = edge
            .workflow_json
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;

        sqlx::query(
            "INSERT INTO asset_lineage (
                id, output_asset_id, source_asset_id, source_timestamp_ms,
                role, prompt, workflow_json, created_at
             ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(&edge.id)
        .bind(&edge.output_asset_id)
        .bind(&edge.source_asset_id)
        .bind(edge.source_timestamp_ms)
        .bind(edge.role.as_str())
        .bind(&edge.prompt)
        .bind(&workflow_str)
        .bind(edge.created_at)
        .execute(self.pool())
        .await?;

        Ok(())
    }

    async fn list_lineage_for_output(
        &self,
        output_asset_id: &str,
    ) -> CoreResult<Vec<AssetLineage>> {
        let rows = sqlx::query(
            "SELECT * FROM asset_lineage WHERE output_asset_id = ? ORDER BY created_at ASC",
        )
        .bind(output_asset_id)
        .fetch_all(self.pool())
        .await?;

        rows.iter().map(decode_lineage).collect()
    }

    async fn list_lineage_for_source(
        &self,
        source_asset_id: &str,
    ) -> CoreResult<Vec<AssetLineage>> {
        let rows = sqlx::query(
            "SELECT * FROM asset_lineage WHERE source_asset_id = ? ORDER BY created_at ASC",
        )
        .bind(source_asset_id)
        .fetch_all(self.pool())
        .await?;

        rows.iter().map(decode_lineage).collect()
    }

    async fn list_recent_lineage(&self, limit: usize) -> CoreResult<Vec<AssetLineage>> {
        let cap = if limit == 0 { 50 } else { limit.min(500) };
        let rows = sqlx::query(
            "SELECT * FROM asset_lineage ORDER BY created_at DESC, id DESC LIMIT ?",
        )
        .bind(cap as i64)
        .fetch_all(self.pool())
        .await?;

        rows.iter().map(decode_lineage).collect()
    }

    async fn search_fts(&self, query: &FtsSearchQuery) -> CoreResult<Vec<FtsSearchHit>> {
        let Some(match_expr) = build_fts_match_query(&query.query) else {
            return Ok(Vec::new());
        };

        let mut qb: QueryBuilder<Sqlite> = QueryBuilder::new(
            "SELECT a.*, n.status AS node_status, \
             -bm25(fts_assets, 0.0, 2.0, 3.0, 2.5, 1.0, 2.5, 2.0) AS fts_score, \
             snippet(fts_assets, -1, '[', ']', '...', 18) AS fts_snippet \
             FROM fts_assets \
             JOIN assets a ON a.id = fts_assets.asset_id \
             JOIN nodes n ON n.id = a.node_id \
             WHERE fts_assets MATCH ",
        );
        qb.push_bind(match_expr);

        if let Some(ref owner_id) = query.owner_id {
            qb.push(" AND a.owner_id = ").push_bind(owner_id);
        }
        if !query.node_ids.is_empty() {
            qb.push(" AND a.node_id IN (");
            let mut sep = qb.separated(", ");
            for nid in &query.node_ids {
                sep.push_bind(nid);
            }
            qb.push(")");
        }
        if !query.space_ids.is_empty() {
            qb.push(" AND a.space_id IN (");
            let mut sep = qb.separated(", ");
            for sid in &query.space_ids {
                sep.push_bind(sid);
            }
            qb.push(")");
        }
        if !query.visibilities.is_empty() {
            qb.push(" AND a.visibility IN (");
            let mut sep = qb.separated(", ");
            for v in &query.visibilities {
                sep.push_bind(v.as_str());
            }
            qb.push(")");
        }
        if !query.licenses.is_empty() {
            qb.push(" AND a.license IN (");
            let mut sep = qb.separated(", ");
            for l in &query.licenses {
                sep.push_bind(l.as_str());
            }
            qb.push(")");
        }
        if !query.modalities.is_empty() {
            qb.push(" AND a.modality IN (");
            let mut sep = qb.separated(", ");
            for m in &query.modalities {
                sep.push_bind(m.as_str());
            }
            qb.push(")");
        }
        if query.online_only {
            qb.push(" AND n.status = 'online'");
        }

        let limit = if query.limit == 0 { 20 } else { query.limit };
        qb.push(" ORDER BY fts_score DESC, a.created_at DESC LIMIT ")
            .push_bind(limit as i64);

        let rows = qb.build().fetch_all(self.pool()).await?;
        let mut hits = Vec::with_capacity(rows.len());
        for row in rows {
            let asset = decode_asset(&row)?;
            let node_status_raw: String = row.try_get("node_status")?;
            let node_status = parse_enum::<NodeStatus>("nodes.status", node_status_raw)?;
            let score: f64 = row.try_get("fts_score")?;
            let snippet: Option<String> = row.try_get("fts_snippet")?;
            hits.push(FtsSearchHit {
                asset,
                node_status,
                score,
                snippet,
            });
        }
        Ok(hits)
    }

    async fn reindex_asset_fts(&self, asset_id: &str) -> CoreResult<()> {
        let mut tx = self.pool().begin().await?;
        sync_asset_fts_on_conn(&mut tx, asset_id).await?;
        tx.commit().await?;
        Ok(())
    }
}
