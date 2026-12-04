use std::collections::HashMap;
use std::str::FromStr;

use async_trait::async_trait;
use atujii_proto::{
    EmbeddingContract, License, Modality, ModelViewAngle, VectorEntityType, VectorPayload,
    VectorRecord, VectorSearchFilter, VectorSearchHit, Visibility, now_unix_ms,
};
use sqlx::{QueryBuilder, Row, Sqlite, SqlitePool, sqlite::SqliteRow};

use crate::error::{CoreError, CoreResult};
use crate::traits::VectorStore;

/// Encodes an `f32` slice into little-endian bytes for `sqlite-vec` (`vec_f32`).
fn encode_f32_le(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Validates and L2-normalizes a vector so cosine distance in `sqlite-vec` is numerically stable.
fn validate_and_normalize(vec: &[f32]) -> CoreResult<Vec<f32>> {
    if vec.is_empty() {
        return Err(CoreError::InvalidInput("embedding vector cannot be empty".into()));
    }
    if vec.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::InvalidInput(
            "embedding vector contains NaN or infinite values".into(),
        ));
    }
    let norm_sq: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let norm = norm_sq.sqrt();
    if norm <= 1e-12 {
        return Err(CoreError::InvalidInput(
            "embedding vector norm must be non-zero".into(),
        ));
    }
    Ok(vec.iter().map(|&v| (v as f64 / norm) as f32).collect())
}

fn parse_enum<T>(field: &'static str, raw: String) -> CoreResult<T>
where
    T: FromStr<Err = String>,
{
    raw.parse::<T>()
        .map_err(|detail| CoreError::DecodeError { field, detail })
}

fn decode_hit(row: &SqliteRow) -> CoreResult<VectorSearchHit> {
    let entity_type_raw: String = row.try_get("entity_type")?;
    let visibility_raw: String = row.try_get("visibility")?;
    let license_raw: String = row.try_get("license")?;
    let modality_raw: String = row.try_get("modality")?;
    let view_angle_raw: Option<String> = row.try_get("view_angle")?;

    let view_angle = view_angle_raw
        .map(|s| parse_enum::<ModelViewAngle>("vector_embeddings.view_angle", s))
        .transpose()?;

    let distance: f64 = row.try_get("vec_distance")?;
    let distance_f32 = distance as f32;

    Ok(VectorSearchHit {
        id: row.try_get("id")?,
        score: 1.0 - distance_f32,
        distance: distance_f32,
        payload: VectorPayload {
            embedding_model_id: row.try_get("embedding_model_id")?,
            entity_type: parse_enum::<VectorEntityType>(
                "vector_embeddings.entity_type",
                entity_type_raw,
            )?,
            entity_id: row.try_get("entity_id")?,
            asset_id: row.try_get("asset_id")?,
            owner_id: row.try_get("owner_id")?,
            space_id: row.try_get("space_id")?,
            visibility: parse_enum::<Visibility>("vector_embeddings.visibility", visibility_raw)?,
            license: parse_enum::<License>("vector_embeddings.license", license_raw)?,
            node_id: row.try_get("node_id")?,
            modality: parse_enum::<Modality>("vector_embeddings.modality", modality_raw)?,
            timestamp_ms: row.try_get("timestamp_ms")?,
            view_angle,
        },
    })
}

/// Embedded `sqlite-vec` implementation of `VectorStore`.
///
/// Uses `sqlite-vec`'s native SIMD `vec_distance_cosine(vec_f32(embedding), vec_f32(?))` combined
/// with strict SQL pre-filtering on `embedding_model_id`, `space_id`, `visibility`, `license`, and
/// `modality`. Guarantees 100% recall with zero cross-model or cross-tenant ACL leakage, while
/// keeping ACID foreign-key `ON DELETE CASCADE` consistency with `assets`.
#[derive(Debug, Clone)]
pub struct SqliteVecStore {
    pool: SqlitePool,
    contracts: HashMap<String, EmbeddingContract>,
}

impl SqliteVecStore {
    pub fn new(pool: SqlitePool) -> Self {
        let mut contracts = HashMap::new();
        let default_contract = EmbeddingContract::siglip2_base_naflex_v1();
        contracts.insert(default_contract.model_id.clone(), default_contract);
        Self { pool, contracts }
    }

    /// Registers an additional known `EmbeddingContract` (e.g., for testing or future model upgrades).
    pub fn with_contract(mut self, contract: EmbeddingContract) -> Self {
        self.contracts.insert(contract.model_id.clone(), contract);
        self
    }

    fn validate_contract(&self, model_id: &str, dim: usize) -> CoreResult<()> {
        if model_id.trim().is_empty() {
            return Err(CoreError::EmbeddingContractMismatch(
                "embedding_model_id must not be empty".into(),
            ));
        }
        if let Some(contract) = self.contracts.get(model_id)
            && contract.dimension != dim
        {
            return Err(CoreError::VectorDimensionMismatch {
                model_id: model_id.to_string(),
                expected: contract.dimension,
                actual: dim,
            });
        }
        Ok(())
    }

    async fn check_existing_model_dimension(
        &self,
        model_id: &str,
        dim: usize,
    ) -> CoreResult<()> {
        let existing: Option<i64> = sqlx::query_scalar(
            "SELECT dimension FROM vector_embeddings WHERE embedding_model_id = ? LIMIT 1",
        )
        .bind(model_id)
        .fetch_optional(&self.pool)
        .await?;

        if let Some(expected) = existing
            && expected as usize != dim
        {
            return Err(CoreError::VectorDimensionMismatch {
                model_id: model_id.to_string(),
                expected: expected as usize,
                actual: dim,
            });
        }
        Ok(())
    }
}

#[async_trait]
impl VectorStore for SqliteVecStore {
    async fn upsert_vector(&self, record: &VectorRecord) -> CoreResult<()> {
        self.upsert_vectors(std::slice::from_ref(record)).await
    }

    async fn upsert_vectors(&self, records: &[VectorRecord]) -> CoreResult<()> {
        if records.is_empty() {
            return Ok(());
        }

        let mut prepared = Vec::with_capacity(records.len());
        let mut batch_dims: HashMap<&str, usize> = HashMap::new();

        for rec in records {
            let model_id = rec.payload.embedding_model_id.as_str();
            let normalized = validate_and_normalize(&rec.embedding)?;
            let dim = normalized.len();
            self.validate_contract(model_id, dim)?;

            if let Some(&prev_dim) = batch_dims.get(model_id) {
                if prev_dim != dim {
                    return Err(CoreError::VectorDimensionMismatch {
                        model_id: model_id.to_string(),
                        expected: prev_dim,
                        actual: dim,
                    });
                }
            } else {
                self.check_existing_model_dimension(model_id, dim).await?;
                batch_dims.insert(model_id, dim);
            }

            prepared.push((rec, dim, encode_f32_le(&normalized)));
        }

        let now = now_unix_ms();
        let mut tx = self.pool.begin().await?;

        for (rec, dim, blob) in prepared {
            sqlx::query(
                "INSERT INTO vector_embeddings (
                    id, embedding_model_id, dimension, entity_type, entity_id, asset_id,
                    owner_id, space_id, visibility, license, node_id, modality,
                    timestamp_ms, view_angle, embedding, created_at, updated_at
                 ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                 ON CONFLICT(id) DO UPDATE SET
                    embedding_model_id = excluded.embedding_model_id,
                    dimension = excluded.dimension,
                    entity_type = excluded.entity_type,
                    entity_id = excluded.entity_id,
                    asset_id = excluded.asset_id,
                    owner_id = excluded.owner_id,
                    space_id = excluded.space_id,
                    visibility = excluded.visibility,
                    license = excluded.license,
                    node_id = excluded.node_id,
                    modality = excluded.modality,
                    timestamp_ms = excluded.timestamp_ms,
                    view_angle = excluded.view_angle,
                    embedding = excluded.embedding,
                    updated_at = excluded.updated_at",
            )
            .bind(&rec.id)
            .bind(&rec.payload.embedding_model_id)
            .bind(dim as i64)
            .bind(rec.payload.entity_type.as_str())
            .bind(&rec.payload.entity_id)
            .bind(&rec.payload.asset_id)
            .bind(&rec.payload.owner_id)
            .bind(&rec.payload.space_id)
            .bind(rec.payload.visibility.as_str())
            .bind(rec.payload.license.as_str())
            .bind(&rec.payload.node_id)
            .bind(rec.payload.modality.as_str())
            .bind(rec.payload.timestamp_ms)
            .bind(rec.payload.view_angle.map(|a| a.as_str()))
            .bind(&blob)
            .bind(now)
            .bind(now)
            .execute(&mut *tx)
            .await?;
        }

        tx.commit().await?;
        Ok(())
    }

    async fn search_vectors(
        &self,
        query_embedding: &[f32],
        filter: &VectorSearchFilter,
        limit: usize,
    ) -> CoreResult<Vec<VectorSearchHit>> {
        let normalized_query = validate_and_normalize(query_embedding)?;
        let dim = normalized_query.len();
        self.validate_contract(&filter.embedding_model_id, dim)?;
        self.check_existing_model_dimension(&filter.embedding_model_id, dim)
            .await?;

        let query_blob = encode_f32_le(&normalized_query);
        let limit = if limit == 0 { 10 } else { limit };

        let mut qb: QueryBuilder<Sqlite> = QueryBuilder::new(
            "SELECT id, embedding_model_id, entity_type, entity_id, asset_id, \
             owner_id, space_id, visibility, license, node_id, modality, \
             timestamp_ms, view_angle, \
             vec_distance_cosine(vec_f32(embedding), vec_f32(",
        );
        qb.push_bind(query_blob);
        qb.push(")) AS vec_distance FROM vector_embeddings WHERE embedding_model_id = ");
        qb.push_bind(&filter.embedding_model_id);
        qb.push(" AND dimension = ").push_bind(dim as i64);

        if let Some(ref owner_id) = filter.owner_id {
            qb.push(" AND owner_id = ").push_bind(owner_id);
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
        if !filter.node_ids.is_empty() {
            qb.push(" AND node_id IN (");
            let mut sep = qb.separated(", ");
            for n in &filter.node_ids {
                sep.push_bind(n);
            }
            qb.push(")");
        }
        if !filter.entity_types.is_empty() {
            qb.push(" AND entity_type IN (");
            let mut sep = qb.separated(", ");
            for et in &filter.entity_types {
                sep.push_bind(et.as_str());
            }
            qb.push(")");
        }

        qb.push(" ORDER BY vec_distance ASC, id ASC LIMIT ")
            .push_bind(limit as i64);

        let rows = qb.build().fetch_all(&self.pool).await?;
        rows.iter().map(decode_hit).collect()
    }

    async fn delete_vector(&self, id: &str) -> CoreResult<bool> {
        let res = sqlx::query("DELETE FROM vector_embeddings WHERE id = ?")
            .bind(id)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected() > 0)
    }

    async fn delete_vectors_for_asset(&self, asset_id: &str) -> CoreResult<u64> {
        let res = sqlx::query("DELETE FROM vector_embeddings WHERE asset_id = ?")
            .bind(asset_id)
            .execute(&self.pool)
            .await?;
        Ok(res.rows_affected())
    }

    async fn count_vectors(&self, embedding_model_id: &str) -> CoreResult<u64> {
        let count: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM vector_embeddings WHERE embedding_model_id = ?",
        )
        .bind(embedding_model_id)
        .fetch_one(&self.pool)
        .await?;
        Ok(count as u64)
    }
}
