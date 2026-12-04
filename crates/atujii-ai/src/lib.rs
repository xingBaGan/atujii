pub mod embedding;
pub mod preprocess;
pub mod vlm;

pub use embedding::{
    AiError, DeterministicTestEmbeddingProvider, EmbeddingProvider, ResolvedBackend,
    Siglip2OnnxProvider, resolve_execution_provider,
};
pub use preprocess::{
    NaFlexImageBatch, l2_normalize, preprocess_image_naflex, preprocess_image_nchw,
};
pub use vlm::{GeminiFallbackProvider, ShotDescription, VlmProvider};
