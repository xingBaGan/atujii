pub mod embedding;
pub mod vlm;

pub use embedding::{
    AiError, EmbeddingProvider, ResolvedBackend, Siglip2OnnxProvider,
    resolve_execution_provider,
};
pub use vlm::{GeminiFallbackProvider, ShotDescription, VlmProvider};
