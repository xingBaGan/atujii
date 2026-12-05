use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::Result;
use atujii_core::MetadataStore;
use atujii_indexer::{classify_modality, hash_file_blake3};
use atujii_proto::{
    Asset, DEFAULT_SPACE_ID, License, Modality, Visibility, new_uuid_v7, normalize_rel_path,
    now_unix_ms,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Result summary returned by the legacy Electron `images.json` importer.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LegacyMigrationReport {
    pub total: usize,
    pub imported: usize,
    pub updated: usize,
    pub skipped: usize,
    pub errors: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum LegacyColorEntry {
    Hex(String),
    Obj { color: String },
}

#[derive(Debug, Default, Deserialize)]
struct LegacyTagTranslations {
    #[serde(default)]
    zh: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct LegacyCategory {
    id: String,
    name: String,
    #[serde(default)]
    images: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct LegacyMediaItem {
    #[serde(default)]
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    size: i64,
    #[serde(rename = "type", default)]
    media_type: String,
    width: Option<i32>,
    height: Option<i32>,
    #[serde(default)]
    extension: String,
    rating: Option<i32>,
    favorite: Option<bool>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(rename = "tagTranslations")]
    tag_translations: Option<LegacyTagTranslations>,
    #[serde(default)]
    categories: Vec<String>,
    #[serde(default)]
    colors: Vec<LegacyColorEntry>,
    duration: Option<f64>,
    metadata: Option<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum LegacyPayload {
    Envelope {
        #[serde(default)]
        images: Vec<LegacyMediaItem>,
        #[serde(default)]
        categories: Vec<LegacyCategory>,
    },
    Array(Vec<LegacyMediaItem>),
}

fn derive_posix_rel_path(raw_path: &str, name: &str, media_root: Option<&Path>) -> Option<String> {
    let normalized_raw = raw_path.trim().replace('\\', "/");
    if let Some(root) = media_root {
        let root_norm = root
            .to_string_lossy()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_string();
        if !root_norm.is_empty() {
            let lower_raw = normalized_raw.to_ascii_lowercase();
            let lower_root = root_norm.to_ascii_lowercase();
            if lower_raw.starts_with(&format!("{lower_root}/")) {
                let tail = &normalized_raw[root_norm.len() + 1..];
                if let Ok(rel) = normalize_rel_path(tail) {
                    return Some(rel);
                }
            }
        }
    }

    if let Ok(rel) = normalize_rel_path(&normalized_raw) {
        return Some(rel);
    }

    // Fallback: keep `legacy/<basename>` when migrating paths from another machine before sync
    let basename = normalized_raw
        .rsplit('/')
        .next()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| (!name.trim().is_empty()).then_some(name.trim()))?;
    normalize_rel_path(&format!("legacy/{basename}")).ok()
}

/// Imports assets, tags (including Chinese `tagTranslations.zh`), categories, colors, and ratings
/// from a legacy Electron/PouchDB `images.json` dump into `MetadataStore` + FTS5.
pub async fn migrate_legacy_images_json(
    db: &dyn MetadataStore,
    node_id: &str,
    owner_id: &str,
    raw_json: &str,
    media_root: Option<&Path>,
) -> Result<LegacyMigrationReport> {
    let payload: LegacyPayload = serde_json::from_str(raw_json)?;
    let (items, categories) = match payload {
        LegacyPayload::Envelope { images, categories } => (images, categories),
        LegacyPayload::Array(images) => (images, Vec::new()),
    };

    let mut cat_name_by_id: HashMap<String, String> = HashMap::new();
    let mut cats_by_image_id: HashMap<String, Vec<String>> = HashMap::new();
    for cat in categories {
        cat_name_by_id.insert(cat.id.clone(), cat.name.clone());
        for img_id in cat.images {
            cats_by_image_id
                .entry(img_id)
                .or_default()
                .push(cat.name.clone());
        }
    }

    let mut report = LegacyMigrationReport {
        total: items.len(),
        ..Default::default()
    };

    let now = now_unix_ms();

    for (idx, item) in items.into_iter().enumerate() {
        let Some(rel_path) = derive_posix_rel_path(&item.path, &item.name, media_root) else {
            report.skipped += 1;
            continue;
        };

        let ext = if !item.extension.trim().is_empty() {
            item.extension.trim().trim_start_matches('.').to_ascii_lowercase()
        } else {
            rel_path
                .rsplit('.')
                .next()
                .unwrap_or("png")
                .to_ascii_lowercase()
        };

        let modality = classify_modality(&ext).unwrap_or_else(|| {
            if item.media_type.eq_ignore_ascii_case("video") {
                Modality::Video
            } else {
                Modality::Image
            }
        });

        let mut tag_set: HashSet<String> = HashSet::new();
        let mut tags = Vec::new();
        let mut push_tag = |t: &str| {
            let clean = t.trim();
            if !clean.is_empty() && tag_set.insert(clean.to_string()) {
                tags.push(clean.to_string());
            }
        };

        for t in &item.tags {
            push_tag(t);
        }
        if let Some(ref tr) = item.tag_translations {
            for t in &tr.zh {
                push_tag(t);
            }
        }
        for cid in &item.categories {
            if let Some(cname) = cat_name_by_id.get(cid) {
                push_tag(cname);
            } else {
                push_tag(cid);
            }
        }
        if let Some(cnames) = cats_by_image_id.get(&item.id) {
            for cname in cnames {
                push_tag(cname);
            }
        }

        let dominant_colors: Vec<String> = item
            .colors
            .into_iter()
            .map(|c| match c {
                LegacyColorEntry::Hex(h) => h,
                LegacyColorEntry::Obj { color } => color,
            })
            .filter(|c| !c.trim().is_empty())
            .collect();

        let physical_path = Path::new(&item.path);
        let content_hash = if physical_path.is_file() {
            hash_file_blake3(physical_path)
                .unwrap_or_else(|_| format!("legacy:{}", if item.id.is_empty() { idx.to_string() } else { item.id.clone() }))
        } else {
            format!(
                "legacy:{}",
                if item.id.is_empty() {
                    format!("{idx}:{rel_path}")
                } else {
                    item.id.clone()
                }
            )
        };

        let mut rating = item.rating.unwrap_or(0).clamp(0, 5);
        if rating == 0 && item.favorite.unwrap_or(false) {
            rating = 5;
        }

        let aspect_ratio = match (item.width, item.height) {
            (Some(w), Some(h)) if w > 0 && h > 0 => Some(w as f64 / h as f64),
            _ => None,
        };
        let duration_ms = item.duration.filter(|d| d.is_finite() && *d > 0.0).map(|d| (d * 1000.0).round() as i64);

        let existing = match db.get_asset_by_path(node_id, &rel_path).await {
            Ok(v) => v,
            Err(err) => {
                report.errors.push(format!("{rel_path}: {err}"));
                continue;
            }
        };

        let (asset, is_update) = match existing {
            Some(mut ex) => {
                // Merge tags & preserve existing fields when re-migrating
                for t in tags {
                    if !ex.tags.contains(&t) {
                        ex.tags.push(t);
                    }
                }
                if ex.dominant_colors.is_empty() {
                    ex.dominant_colors = dominant_colors;
                }
                if ex.rating == 0 {
                    ex.rating = rating;
                }
                ex.sync_rev += 1;
                (ex, true)
            }
            None => (
                Asset {
                    id: new_uuid_v7(),
                    owner_id: owner_id.to_string(),
                    node_id: node_id.to_string(),
                    space_id: DEFAULT_SPACE_ID.to_string(),
                    visibility: Visibility::Private,
                    license: License::Private,
                    rel_path: rel_path.clone(),
                    content_hash,
                    modality,
                    ext,
                    file_size: item.size.max(0),
                    width: item.width,
                    height: item.height,
                    aspect_ratio,
                    duration_ms,
                    fps: None,
                    dominant_colors,
                    extra_meta: item.metadata,
                    ai_summary: (!item.name.trim().is_empty()).then_some(item.name),
                    tags,
                    rating,
                    sync_rev: 1,
                    created_at: now,
                    indexed_at: Some(now),
                },
                false,
            ),
        };

        match db.upsert_asset(&asset).await {
            Ok(()) => {
                if is_update {
                    report.updated += 1;
                } else {
                    report.imported += 1;
                }
            }
            Err(err) => report.errors.push(format!("{rel_path}: {err}")),
        }
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use atujii_core::{FtsSearchQuery, SqliteDatabase};
    use atujii_proto::{Node, NodeCapabilities, NodeKind, NodeStatus};

    #[tokio::test]
    async fn migrates_legacy_images_json_preserving_tags_zh_categories_colors_and_ratings() {
        let db = SqliteDatabase::connect_in_memory().await.unwrap();
        db.upsert_node(&Node {
            id: "node-mig".into(),
            owner_id: "local".into(),
            name: "Mig".into(),
            kind: NodeKind::Local,
            base_url: None,
            root_paths: Vec::new(),
            path_mappings: Vec::new(),
            capabilities: NodeCapabilities::default(),
            status: NodeStatus::Online,
            last_seen_at: Some(now_unix_ms()),
        })
        .await
        .unwrap();

        let sample = r##"{
          "images": [
            {
              "id": "legacy-1",
              "name": "cyber_rain.png",
              "path": "D:\\Media\\concepts\\cyber_rain.png",
              "size": 204800,
              "type": "image",
              "width": 1920,
              "height": 1080,
              "extension": "png",
              "favorite": true,
              "tags": ["cyberpunk", "neon"],
              "tagTranslations": { "zh": ["赛博朋克", "霓虹"] },
              "categories": ["cat-1"],
              "colors": [{"color": "#0A1128", "percentage": 0.55}, "#FF2A85"]
            },
            {
              "id": "legacy-2",
              "name": "chase.mp4",
              "path": "D:\\Media\\clips\\chase.mp4",
              "size": 5242880,
              "type": "video",
              "extension": "mp4",
              "duration": 14.5,
              "rating": 4,
              "tags": ["chase"],
              "colors": []
            }
          ],
          "categories": [
            { "id": "cat-1", "name": "电影概念图", "images": ["legacy-1"] }
          ]
        }"##;

        let report = migrate_legacy_images_json(
            &db,
            "node-mig",
            "local",
            sample,
            Some(Path::new("D:/Media")),
        )
        .await
        .unwrap();
        assert_eq!(report.total, 2);
        assert_eq!(report.imported, 2);
        assert!(report.errors.is_empty());

        let img = db
            .get_asset_by_path("node-mig", "concepts/cyber_rain.png")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(img.rating, 5);
        assert!(img.tags.contains(&"赛博朋克".to_string()));
        assert!(img.tags.contains(&"电影概念图".to_string()));
        assert_eq!(img.dominant_colors, vec!["#0A1128", "#FF2A85"]);

        let vid = db
            .get_asset_by_path("node-mig", "clips/chase.mp4")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(vid.modality, Modality::Video);
        assert_eq!(vid.duration_ms, Some(14_500));

        // Chinese migrated category/tag is immediately FTS5 searchable!
        let hits = db
            .search_fts(&FtsSearchQuery::new("电影概念图", 10))
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].asset.id, img.id);
    }
}
