pub mod asr;
pub mod embedding;
pub mod preprocess;
pub mod vlm;

pub use asr::{
    AsrProvider, OpenAiCompatibleAsrProvider, TranscriptSegment, align_transcript_to_shots,
};
pub use embedding::{
    AiError, DeterministicTestEmbeddingProvider, EmbeddingProvider, ResolvedBackend,
    Siglip2OnnxProvider, resolve_execution_provider,
};
pub use preprocess::{
    NaFlexImageBatch, l2_normalize, preprocess_image_naflex, preprocess_image_nchw,
};
pub use vlm::{
    DisabledVlmProvider, GeminiFallbackProvider, OllamaVlmProvider, OpenAiCompatibleVlmProvider,
    ShotDescription, VlmProvider, build_vlm_provider,
};
