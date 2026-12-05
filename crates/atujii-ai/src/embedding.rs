use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use async_trait::async_trait;
use atujii_proto::{AiConfig, EmbeddingContract, ExecutionProviderPreference};
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use thiserror::Error;
use tokenizers::Tokenizer;
use tracing::{info, warn};

use crate::preprocess::{l2_normalize, preprocess_image_naflex, preprocess_image_nchw};

#[derive(Debug, Error)]
pub enum AiError {
    #[error("embedding provider not ready: {0}")]
    NotReady(String),
    #[error("optional cloud VLM fallback is disabled by configuration")]
    FallbackDisabled,
    #[error("missing required environment variable '{0}'")]
    MissingEnvVar(String),
    #[error("preprocessing error: {0}")]
    Preprocess(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("ONNX Runtime error: {0}")]
    Inference(String),
    #[error("HTTP/API error: {0}")]
    Http(String),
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
/// - Windows: `Auto` prefers CUDA -> DirectML -> CPU
/// - macOS: `Auto` prefers CoreML -> CPU
/// - Linux: `Auto` prefers CUDA -> CPU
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
    fn is_ready(&self) -> bool;
    async fn embed_text(&self, text: &str) -> Result<Vec<f32>, AiError>;
    async fn embed_image_bytes(&self, image_bytes: &[u8]) -> Result<Vec<f32>, AiError>;
}

static ORT_ENV_INIT: OnceLock<Result<(), String>> = OnceLock::new();

pub(crate) fn ensure_ort_initialized(dylib_override: Option<&str>) -> Result<(), AiError> {
    let res = ORT_ENV_INIT.get_or_init(|| {
        let explicit = dylib_override
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from));

        if let Some(path) = explicit {
            ort::init_from(&path)
                .map_err(|e| format!("failed to load ONNX Runtime from '{}': {e}", path.display()))?
                .commit();
            return Ok(());
        }

        // Probe default OS shared library filename in current dir / system search path
        let default_lib = if cfg!(target_os = "windows") {
            "onnxruntime.dll"
        } else if cfg!(target_os = "macos") {
            "libonnxruntime.dylib"
        } else {
            "libonnxruntime.so"
        };

        ort::init_from(default_lib)
            .map_err(|e| {
                format!(
                    "ONNX Runtime shared library '{default_lib}' not found ({e}); \
                     install ONNX Runtime and set ORT_DYLIB_PATH or ai.onnx_runtime_dylib_path"
                )
            })?
            .commit();
        Ok(())
    });

    res.clone().map_err(AiError::NotReady)
}

fn build_ep_dispatches(chain: &[&'static str]) -> Vec<ep::ExecutionProviderDispatch> {
    let mut eps = Vec::new();
    for &name in chain {
        match name {
            "cuda" => eps.push(ep::CUDA::default().build()),
            "directml" => eps.push(ep::DirectML::default().build()),
            "coreml" => eps.push(ep::CoreML::default().build()),
            "cpu" => eps.push(ep::CPU::default().build()),
            _ => {}
        }
    }
    if eps.is_empty() {
        eps.push(ep::CPU::default().build());
    }
    eps
}

pub(crate) fn build_session(model_path: &Path, chain: &[&'static str]) -> Result<Session, AiError> {
    let eps = build_ep_dispatches(chain);
    let mut builder = Session::builder()
        .map_err(|e| AiError::Inference(format!("ort Session::builder failed: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .unwrap_or_else(|e| e.recover())
        .with_execution_providers(eps)
        .unwrap_or_else(|e| e.recover());

    builder
        .commit_from_file(model_path)
        .map_err(|e| AiError::Inference(format!("failed to load ONNX model '{}': {e}", model_path.display())))
}

fn find_first_existing(dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    candidates.iter().map(|c| dir.join(c)).find(|p| p.is_file())
}

struct LoadedSiglip2Runtime {
    tokenizer: Tokenizer,
    text_session: Mutex<Session>,
    vision_session: Mutex<Session>,
    max_text_len: usize,
    vision_is_naflex: bool,
    vision_fixed_hw: (u32, u32),
}

/// Local zero-cost SigLIP 2 ONNX inference engine (`ort` dynamic loading, GPU-first with CPU fallback).
///
/// Expected files inside `ai.onnx_model_dir`:
/// - `tokenizer.json`
/// - `text_model.onnx` (or `siglip2_text.onnx`)
/// - `vision_model.onnx` (or `siglip2_vision.onnx`)
#[derive(Clone)]
pub struct Siglip2OnnxProvider {
    contract: EmbeddingContract,
    model_dir: PathBuf,
    backend: ResolvedBackend,
    runtime: Option<Arc<LoadedSiglip2Runtime>>,
    unavailable_reason: Option<String>,
}

impl Siglip2OnnxProvider {
    /// Creates a provider from `AiConfig`, eagerly loading ONNX Runtime & SigLIP 2 weights when present.
    /// If weights or ONNX Runtime dylib are not yet installed, returns a non-ready provider cleanly
    /// so `atujii-node` still boots and serves FTS5 search + media extraction without crashing.
    pub fn from_config(cfg: &AiConfig) -> Self {
        let mut contract = EmbeddingContract::siglip2_base_naflex_v1();
        contract.model_id = cfg.embedding_model_id.clone();
        let model_dir = PathBuf::from(&cfg.onnx_model_dir);
        let backend = resolve_execution_provider(cfg.execution_provider);

        match Self::try_load_runtime(&model_dir, cfg.onnx_runtime_dylib_path.as_deref(), &backend) {
            Ok(rt) => {
                info!(
                    model_id = %contract.model_id,
                    model_dir = %model_dir.display(),
                    ep_chain = ?backend.fallback_chain,
                    naflex = rt.vision_is_naflex,
                    "SigLIP 2 ONNX provider loaded and ready"
                );
                Self {
                    contract,
                    model_dir,
                    backend,
                    runtime: Some(Arc::new(rt)),
                    unavailable_reason: None,
                }
            }
            Err(err) => {
                let reason = err.to_string();
                warn!(
                    model_dir = %model_dir.display(),
                    reason = %reason,
                    "SigLIP 2 ONNX provider not active yet (lexical FTS5 search remains available)"
                );
                Self {
                    contract,
                    model_dir,
                    backend,
                    runtime: None,
                    unavailable_reason: Some(reason),
                }
            }
        }
    }

    fn try_load_runtime(
        model_dir: &Path,
        dylib_override: Option<&str>,
        backend: &ResolvedBackend,
    ) -> Result<LoadedSiglip2Runtime, AiError> {
        let tok_path = find_first_existing(model_dir, &["tokenizer.json"]).ok_or_else(|| {
            AiError::NotReady(format!(
                "missing tokenizer.json in '{}'",
                model_dir.display()
            ))
        })?;
        let text_onnx = find_first_existing(
            model_dir,
            &[
                "text_model.onnx",
                "text_model_fp16.onnx",
                "text_model_int8.onnx",
                "onnx/text_model.onnx",
                "onnx/text_model_fp16.onnx",
                "onnx/text_model_int8.onnx",
                "siglip2_text.onnx",
                "text.onnx",
            ],
        )
        .ok_or_else(|| {
            AiError::NotReady(format!(
                "missing text_model*.onnx in '{}' (or '{}/onnx')",
                model_dir.display(),
                model_dir.display()
            ))
        })?;
        let vision_onnx = find_first_existing(
            model_dir,
            &[
                "vision_model.onnx",
                "vision_model_fp16.onnx",
                "vision_model_q4f16.onnx",
                "vision_model_q4.onnx",
                "vision_model_int8.onnx",
                "onnx/vision_model.onnx",
                "onnx/vision_model_fp16.onnx",
                "onnx/vision_model_q4f16.onnx",
                "onnx/vision_model_q4.onnx",
                "onnx/vision_model_int8.onnx",
                "siglip2_vision.onnx",
                "vision.onnx",
            ],
        )
        .ok_or_else(|| {
            AiError::NotReady(format!(
                "missing vision_model*.onnx in '{}' (or '{}/onnx')",
                model_dir.display(),
                model_dir.display()
            ))
        })?;

        ensure_ort_initialized(dylib_override)?;

        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| AiError::Tokenizer(format!("failed to load tokenizer.json: {e}")))?;

        let text_session = build_session(&text_onnx, &backend.fallback_chain)?;
        let vision_session = build_session(&vision_onnx, &backend.fallback_chain)?;

        // Inspect vision session input signature to auto-detect NaFlex vs fixed-resolution export
        let input_names: Vec<&str> = vision_session.inputs().iter().map(|i| i.name()).collect();
        let vision_is_naflex = input_names.contains(&"spatial_shapes")
            || input_names.contains(&"pixel_attention_mask");

        Ok(LoadedSiglip2Runtime {
            tokenizer,
            text_session: Mutex::new(text_session),
            vision_session: Mutex::new(vision_session),
            max_text_len: 64,
            vision_is_naflex,
            vision_fixed_hw: (384, 384),
        })
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn backend(&self) -> &ResolvedBackend {
        &self.backend
    }

    pub fn unavailable_reason(&self) -> Option<&str> {
        self.unavailable_reason.as_deref()
    }
}

fn extract_embedding_from_outputs(
    outputs: &ort::session::SessionOutputs<'_>,
    preferred_names: &[&str],
    expected_dim: usize,
) -> Result<Vec<f32>, AiError> {
    let mut chosen_name: Option<String> = None;
    for &name in preferred_names {
        if outputs.contains_key(name) {
            chosen_name = Some(name.to_string());
            break;
        }
    }
    let val = if let Some(ref name) = chosen_name {
        outputs.get(name.as_str())
    } else {
        outputs.keys().next().and_then(|k| outputs.get(k))
    }
    .ok_or_else(|| AiError::Inference("ONNX session returned no output tensors".into()))?;

    let (shape, data) = val
        .try_extract_tensor::<f32>()
        .map_err(|e| AiError::Inference(format!("failed to extract f32 output tensor: {e}")))?;

    let dims: Vec<i64> = shape.iter().copied().collect();
    let mut vec = match dims.as_slice() {
        [1, d] if *d as usize == expected_dim => data.to_vec(),
        [d] if *d as usize == expected_dim => data.to_vec(),
        [1, seq, d] if *d as usize == expected_dim && *seq > 0 => {
            // Mean-pool sequence dimension when exported without pooler head
            let seq_len = *seq as usize;
            let mut pooled = vec![0.0_f32; expected_dim];
            for s in 0..seq_len {
                for j in 0..expected_dim {
                    pooled[j] += data[s * expected_dim + j] / seq_len as f32;
                }
            }
            pooled
        }
        other => {
            return Err(AiError::Inference(format!(
                "unexpected ONNX output tensor shape {other:?} (expected last dim {expected_dim})"
            )));
        }
    };

    l2_normalize(&mut vec)?;
    Ok(vec)
}

#[async_trait]
impl EmbeddingProvider for Siglip2OnnxProvider {
    fn contract(&self) -> &EmbeddingContract {
        &self.contract
    }

    fn is_ready(&self) -> bool {
        self.runtime.is_some()
    }

    async fn embed_text(&self, text: &str) -> Result<Vec<f32>, AiError> {
        let Some(rt) = self.runtime.clone() else {
            return Err(AiError::NotReady(
                self.unavailable_reason
                    .clone()
                    .unwrap_or_else(|| "SigLIP 2 ONNX runtime not loaded".into()),
            ));
        };
        let expected_dim = self.contract.dimension;
        let query = text.to_string();

        tokio::task::spawn_blocking(move || {
            let encoding = rt
                .tokenizer
                .encode(query, true)
                .map_err(|e| AiError::Tokenizer(e.to_string()))?;

            let mut ids: Vec<i64> = encoding
                .get_ids()
                .iter()
                .take(rt.max_text_len)
                .map(|&id| id as i64)
                .collect();
            let mut mask: Vec<i64> = encoding
                .get_attention_mask()
                .iter()
                .take(rt.max_text_len)
                .map(|&m| m as i64)
                .collect();

            // Pad to fixed SigLIP 2 sequence length (64)
            while ids.len() < rt.max_text_len {
                ids.push(0);
                mask.push(0);
            }

            let mut session = rt
                .text_session
                .lock()
                .map_err(|_| AiError::Inference("text session mutex poisoned".into()))?;
            let needs_mask = session.inputs().iter().any(|i| i.name() == "attention_mask");

            let ids_tensor = Tensor::from_array(([1usize, rt.max_text_len], ids))
                .map_err(|e| AiError::Inference(e.to_string()))?;

            let outputs = if needs_mask {
                let mask_tensor = Tensor::from_array(([1usize, rt.max_text_len], mask))
                    .map_err(|e| AiError::Inference(e.to_string()))?;
                session
                    .run(ort::inputs![
                        "input_ids" => ids_tensor,
                        "attention_mask" => mask_tensor,
                    ])
                    .map_err(|e| AiError::Inference(e.to_string()))?
            } else {
                session
                    .run(ort::inputs!["input_ids" => ids_tensor])
                    .map_err(|e| AiError::Inference(e.to_string()))?
            };

            extract_embedding_from_outputs(
                &outputs,
                &["text_embeds", "pooler_output", "last_hidden_state"],
                expected_dim,
            )
        })
        .await
        .map_err(|e| AiError::Inference(format!("embedding task join error: {e}")))?
    }

    async fn embed_image_bytes(&self, image_bytes: &[u8]) -> Result<Vec<f32>, AiError> {
        let Some(rt) = self.runtime.clone() else {
            return Err(AiError::NotReady(
                self.unavailable_reason
                    .clone()
                    .unwrap_or_else(|| "SigLIP 2 ONNX runtime not loaded".into()),
            ));
        };
        let expected_dim = self.contract.dimension;
        let bytes = image_bytes.to_vec();

        tokio::task::spawn_blocking(move || {
            let mut session = rt
                .vision_session
                .lock()
                .map_err(|_| AiError::Inference("vision session mutex poisoned".into()))?;

            let outputs = if rt.vision_is_naflex {
                let batch = preprocess_image_naflex(&bytes, 16, 256)?;
                let px_tensor = Tensor::from_array((
                    [1usize, batch.max_num_patches, batch.patch_dim],
                    batch.pixel_values,
                ))
                .map_err(|e| AiError::Inference(e.to_string()))?;
                let mask_tensor =
                    Tensor::from_array(([1usize, batch.max_num_patches], batch.pixel_attention_mask))
                        .map_err(|e| AiError::Inference(e.to_string()))?;
                let shapes_tensor =
                    Tensor::from_array(([1usize, 2usize], batch.spatial_shapes.to_vec()))
                        .map_err(|e| AiError::Inference(e.to_string()))?;

                session
                    .run(ort::inputs![
                        "pixel_values" => px_tensor,
                        "pixel_attention_mask" => mask_tensor,
                        "spatial_shapes" => shapes_tensor,
                    ])
                    .map_err(|e| AiError::Inference(e.to_string()))?
            } else {
                let (h, w) = rt.vision_fixed_hw;
                let data = preprocess_image_nchw(&bytes, h, w)?;
                let px_tensor =
                    Tensor::from_array(([1usize, 3usize, h as usize, w as usize], data))
                        .map_err(|e| AiError::Inference(e.to_string()))?;
                session
                    .run(ort::inputs!["pixel_values" => px_tensor])
                    .map_err(|e| AiError::Inference(e.to_string()))?
            };

            extract_embedding_from_outputs(
                &outputs,
                &["image_embeds", "pooler_output", "last_hidden_state"],
                expected_dim,
            )
        })
        .await
        .map_err(|e| AiError::Inference(format!("vision embedding task join error: {e}")))?
    }
}

/// Deterministic lightweight test provider implementing `EmbeddingProvider` with the exact
/// `siglip2-base-patch16-naflex-v1` (768-d) contract for CI and offline end-to-end tests.
#[derive(Debug, Clone)]
pub struct DeterministicTestEmbeddingProvider {
    contract: EmbeddingContract,
}

impl Default for DeterministicTestEmbeddingProvider {
    fn default() -> Self {
        Self {
            contract: EmbeddingContract::siglip2_base_naflex_v1(),
        }
    }
}

impl DeterministicTestEmbeddingProvider {
    fn hash_project(&self, seed_bytes: &[u8]) -> Result<Vec<f32>, AiError> {
        let dim = self.contract.dimension;
        let mut vec = vec![0.0_f32; dim];
        // Project overlapping 3-byte n-grams deterministically into the 768-d space so
        // identical or overlapping inputs yield high cosine similarity.
        let window = seed_bytes.len().min(4096);
        let slice = &seed_bytes[..window];
        if slice.is_empty() {
            vec[0] = 1.0;
        } else {
            for chunk in slice.windows(3).chain(std::iter::once(slice)) {
                let mut h: u64 = 0xcbf29ce484222325;
                for &b in chunk {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                let bucket = (h as usize) % dim;
                let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
                vec[bucket] += sign;
            }
        }
        l2_normalize(&mut vec)?;
        Ok(vec)
    }
}

#[async_trait]
impl EmbeddingProvider for DeterministicTestEmbeddingProvider {
    fn contract(&self) -> &EmbeddingContract {
        &self.contract
    }

    fn is_ready(&self) -> bool {
        true
    }

    async fn embed_text(&self, text: &str) -> Result<Vec<f32>, AiError> {
        self.hash_project(text.trim().to_ascii_lowercase().as_bytes())
    }

    async fn embed_image_bytes(&self, image_bytes: &[u8]) -> Result<Vec<f32>, AiError> {
        self.hash_project(image_bytes)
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

    #[tokio::test]
    async fn missing_onnx_weights_degrades_gracefully_without_panicking() {
        let cfg = AiConfig {
            onnx_model_dir: "/nonexistent/atujii-siglip2-weights".to_string(),
            ..Default::default()
        };
        let provider = Siglip2OnnxProvider::from_config(&cfg);
        assert!(!provider.is_ready());
        assert!(provider.unavailable_reason().is_some());
        assert!(matches!(
            provider.embed_text("cyberpunk").await,
            Err(AiError::NotReady(_))
        ));
    }
}
