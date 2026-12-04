use atujii_proto::PathNormError;
use thiserror::Error;

pub type CoreResult<T> = Result<T, CoreError>;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("database error: {0}")]
    Database(#[from] sqlx::Error),

    #[error("migration error: {0}")]
    Migration(#[from] sqlx::migrate::MigrateError),

    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("invalid relative path: {0}")]
    InvalidPath(#[from] PathNormError),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("entity not found: {0}")]
    NotFound(String),

    #[error("embedding model contract violation: {0}")]
    EmbeddingContractMismatch(String),

    #[error("vector dimension mismatch for model '{model_id}': expected {expected}, got {actual}")]
    VectorDimensionMismatch {
        model_id: String,
        expected: usize,
        actual: usize,
    },

    #[error("data corruption while decoding '{field}': {detail}")]
    DecodeError { field: &'static str, detail: String },
}
