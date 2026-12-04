use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Protocol version shared between `atujii-node`, `atujii-mcp`, and future `atujii-registry`.
pub const ATUJII_PROTOCOL_VERSION: &str = "0.1.0";

/// Default local owner ID used before attaching a node to `atujii-registry`.
pub const DEFAULT_OWNER_ID: &str = "local";

/// Default personal space ID present on every node from Day 1.
pub const DEFAULT_SPACE_ID: &str = "personal";

/// Mandatory cross-node vector contract identifier for Phase 1–4 federation.
/// All federated nodes producing embeddings in the shared semantic space MUST tag
/// their vectors with this exact model contract ID.
pub const DEFAULT_EMBEDDING_MODEL_ID: &str = "siglip2-base-patch16-naflex-v1";

/// Embedding vector dimensionality for `siglip2-base-patch16-naflex-v1`.
pub const DEFAULT_EMBEDDING_DIM: usize = 768;

/// Distance metric used for comparing normalized embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum DistanceMetric {
    #[default]
    Cosine,
    DotProduct,
    L2,
}

/// Formal contract describing an embedding space so heterogeneous nodes never mix incompatible vectors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EmbeddingContract {
    pub model_id: String,
    pub dimension: usize,
    pub normalized: bool,
    pub metric: DistanceMetric,
}

impl EmbeddingContract {
    /// Default SigLIP 2 NaFlex contract (`siglip2-base-patch16-naflex-v1`, 768-d L2-normalized cosine).
    pub fn siglip2_base_naflex_v1() -> Self {
        Self {
            model_id: DEFAULT_EMBEDDING_MODEL_ID.to_string(),
            dimension: DEFAULT_EMBEDDING_DIM,
            normalized: true,
            metric: DistanceMetric::Cosine,
        }
    }

    pub fn validate_vector(&self, model_id: &str, vec: &[f32]) -> Result<(), String> {
        if model_id != self.model_id {
            return Err(format!(
                "embedding_model_id mismatch: expected '{}', got '{}'",
                self.model_id, model_id
            ));
        }
        if vec.len() != self.dimension {
            return Err(format!(
                "vector dimension mismatch for '{}': expected {}, got {}",
                self.model_id,
                self.dimension,
                vec.len()
            ));
        }
        if vec.iter().any(|v| !v.is_finite()) {
            return Err("vector contains non-finite (NaN/Inf) elements".to_string());
        }
        Ok(())
    }
}

impl Default for EmbeddingContract {
    fn default() -> Self {
        Self::siglip2_base_naflex_v1()
    }
}
