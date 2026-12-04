use async_trait::async_trait;
use atujii_proto::{AiConfig, EmbeddingContract, ExecutionProviderPreference};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AiError {
    #[error("embedding provider not initialized: {0}")]
    NotInitialized(String),
    #[error("optional cloud VLM fallback is disabled by configuration")]
    FallbackDisabled,
    #[error("AI pipeline step not yet implemented: {0}")]
    NotImplemented(&'static str),
}

/// Concrete ONNX Runtime execution provider order selected for the current OS & hardware.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedBackend {
    pub preference: ExecutionProviderPreference,
    /// Ordered fallback chain attempted by ONNX Runtime (`ort`), always ending in `cpu`.
    pub fallback_chain: Vec<&'static str>,
}

/// Resolves the local-first ONNX Runtime execution provider chain without any PyTorch dependency.
///
/// On Windows: `Auto` prefers CUDA -> DirectML -> CPU.
/// On macOS: `Auto` prefers CoreML -> CPU.
/// On Linux: `Auto` prefers CUDA -> CPU.
pub fn resolve_execution_provider(pref: ExecutionProviderPreference) -> ResolvedBackend {
    let fallback_chain = match pref {
        ExecutionProviderPreference::Auto => {
            if cfg!(target_os = "windows") {
                vec!["cuda", "directml", "cpu"]
            } else if cfg!(target_os = "macos") {
                vec!["coreml", "cpu"]
            } else {
                vec!["cuda", "cpu"]
            }
        }
        ExecutionProviderPreference::Cuda => vec!["cuda", "cpu"],
        ExecutionProviderPreference::Directml => vec!["directml", "cpu"],
        ExecutionProviderPreference::Coreml => vec!["coreml", "cpu"],
        ExecutionProviderPreference::Cpu => vec!["cpu"],
    };

    ResolvedBackend {
        preference: pref,
        fallback_chain,
    }
}

/// Unified multimodal embedding provider contract (text + visual queries into one vector space).
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    fn contract(&self) -> &EmbeddingContract;
    async fn embed_text(&self, text: &str) -> Result<Vec<f32>, AiError>;
    async fn embed_image_bytes(&self, image_bytes: &[u8]) -> Result<Vec<f32>, AiError>;
}

/// Local zero-cost SigLIP 2 ONNX provider skeleton (`ort` integration lands in Phase 1 Step 2).
#[derive(Debug, Clone)]
pub struct Siglip2OnnxProvider {
    contract: EmbeddingContract,
    model_dir: String,
    backend: ResolvedBackend,
}

impl Siglip2OnnxProvider {
    pub fn from_config(cfg: &AiConfig) -> Self {
        let mut contract = EmbeddingContract::siglip2_base_naflex_v1();
        contract.model_id = cfg.embedding_model_id.clone();
        Self {
            contract,
            model_dir: cfg.onnx_model_dir.clone(),
            backend: resolve_execution_provider(cfg.execution_provider),
        }
    }

    pub fn model_dir(&self) -> &str {
        &self.model_dir
    }

    pub fn backend(&self) -> &ResolvedBackend {
        &self.backend
    }
}

#[async_trait]
impl EmbeddingProvider for Siglip2OnnxProvider {
    fn contract(&self) -> &EmbeddingContract {
        &self.contract
    }

    async fn embed_text(&self, _text: &str) -> Result<Vec<f32>, AiError> {
        Err(AiError::NotImplemented(
            "SigLIP 2 ONNX text encoder integration (Phase 1 Step 2)",
        ))
    }

    async fn embed_image_bytes(&self, _image_bytes: &[u8]) -> Result<Vec<f32>, AiError> {
        Err(AiError::NotImplemented(
            "SigLIP 2 ONNX NaFlex image encoder integration (Phase 1 Step 2)",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_fallback_is_always_present() {
        for pref in [
            ExecutionProviderPreference::Auto,
            ExecutionProviderPreference::Cuda,
            ExecutionProviderPreference::Directml,
            ExecutionProviderPreference::Coreml,
            ExecutionProviderPreference::Cpu,
        ] {
            let resolved = resolve_execution_provider(pref);
            assert_eq!(resolved.fallback_chain.last().copied(), Some("cpu"));
        }
    }
}
