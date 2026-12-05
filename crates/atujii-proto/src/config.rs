use std::fs;
use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::contract::{DEFAULT_EMBEDDING_MODEL_ID, DEFAULT_OWNER_ID};
use crate::domain::{NodeKind, PathMapping, RootPathRule};

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse TOML config: {0}")]
    TomlDecode(#[from] toml::de::Error),
    #[error("failed to serialize TOML config: {0}")]
    TomlEncode(#[from] toml::ser::Error),
}

/// Root configuration loaded from `config.toml` for `atujii-node`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, Default)]
pub struct NodeConfig {
    #[serde(default)]
    pub node: NodeSection,
    #[serde(default)]
    pub storage: StorageConfig,
    #[serde(default)]
    pub tools: ToolsConfig,
    #[serde(default)]
    pub ai: AiConfig,
    #[serde(default)]
    pub registry: RegistryConfig,
}

impl NodeConfig {
    pub fn from_toml_str(content: &str) -> Result<Self, ConfigError> {
        Ok(toml::from_str(content)?)
    }

    pub fn load_from_file(path: &Path) -> Result<Self, ConfigError> {
        let content = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_toml_str(&content)
    }

    pub fn to_toml_string(&self) -> Result<String, ConfigError> {
        Ok(toml::to_string_pretty(self)?)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct NodeSection {
    #[serde(default = "default_node_id")]
    pub id: String,
    #[serde(default = "default_owner_id")]
    pub owner_id: String,
    #[serde(default = "default_node_name")]
    pub name: String,
    #[serde(default)]
    pub kind: NodeKind,
    #[serde(default = "default_bind_addr")]
    pub bind_addr: String,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub bearer_token: Option<String>,
}

impl Default for NodeSection {
    fn default() -> Self {
        Self {
            id: default_node_id(),
            owner_id: default_owner_id(),
            name: default_node_name(),
            kind: NodeKind::Local,
            bind_addr: default_bind_addr(),
            base_url: None,
            bearer_token: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct StorageConfig {
    #[serde(default = "default_db_path")]
    pub db_path: String,
    #[serde(default = "default_cache_dir")]
    pub cache_dir: String,
    /// Enable 7x24 real-time filesystem watcher (`notify`) on configured `watch_roots`.
    #[serde(default = "default_true")]
    pub watch_enabled: bool,
    /// Debounce window in milliseconds before ingesting modified files.
    #[serde(default = "default_watch_debounce_ms")]
    pub watch_debounce_ms: u64,
    #[serde(default)]
    pub watch_roots: Vec<RootPathRule>,
    #[serde(default)]
    pub path_mappings: Vec<PathMapping>,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            db_path: default_db_path(),
            cache_dir: default_cache_dir(),
            watch_enabled: true,
            watch_debounce_ms: default_watch_debounce_ms(),
            watch_roots: Vec::new(),
            path_mappings: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ToolsConfig {
    pub ffmpeg_path: Option<String>,
    pub ffprobe_path: Option<String>,
    pub f3d_path: Option<String>,
    pub blender_path: Option<String>,
    /// Optional path to `workers/blender-worker/blender_inspect_render.py` for `.blend` / normal pass rendering.
    pub blender_worker_script: Option<String>,
}

/// ONNX Runtime execution provider selection (local-first, no PyTorch required).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProviderPreference {
    /// Automatically prefer CUDA -> DirectML (Windows), CoreML (macOS), CUDA (Linux), falling back to CPU.
    #[default]
    Auto,
    Cuda,
    Directml,
    Coreml,
    Cpu,
}

/// Pluggable Vision-Language Model provider selection (disabled by default; local Ollama preferred when enabled).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum VlmProviderKind {
    #[default]
    Disabled,
    Ollama,
    OpenaiCompatible,
    Gemini,
}

/// Optional VLM shot captioning configuration (Ollama / Qwen-VL / vLLM / Gemini).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct VlmConfig {
    #[serde(default)]
    pub provider: VlmProviderKind,
    /// Base URL for Ollama (`http://127.0.0.1:11434`) or OpenAI-compatible API (`https://dashscope.aliyuncs.com/compatible-mode/v1`).
    #[serde(default = "default_vlm_endpoint")]
    pub endpoint: String,
    #[serde(default = "default_vlm_model")]
    pub model: String,
    /// Environment variable holding API key (optional for local Ollama / vLLM).
    #[serde(default)]
    pub api_key_env: Option<String>,
}

impl Default for VlmConfig {
    fn default() -> Self {
        Self {
            provider: VlmProviderKind::Disabled,
            endpoint: default_vlm_endpoint(),
            model: default_vlm_model(),
            api_key_env: None,
        }
    }
}

/// Optional ASR speech-to-text configuration (whisper.cpp server / faster-whisper / OpenAI Whisper API).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AsrConfig {
    #[serde(default)]
    pub enabled: bool,
    /// OpenAI-compatible `/v1/audio/transcriptions` base URL (e.g. local whisper.cpp or Speaches).
    #[serde(default = "default_asr_endpoint")]
    pub endpoint: String,
    #[serde(default = "default_asr_model")]
    pub model: String,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            endpoint: default_asr_endpoint(),
            model: default_asr_model(),
            api_key_env: None,
            language: None,
        }
    }
}

/// Optional local WD14 / WD-v3 ONNX anime/illustration tagger configuration.
/// Supports SmilingWolf WD v3 (`wd-eva02-large-tagger-v3`, `wd-swinv2-tagger-v3`) and WD v1.4 ONNX models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WdTaggerConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Directory containing `<model>.onnx` and `<model>.csv` (or `model.onnx` + `selected_tags.csv`).
    #[serde(default = "default_wd_tagger_dir")]
    pub model_dir: String,
    /// Optional explicit ONNX model file path (auto-discovered inside `model_dir` when omitted).
    #[serde(default)]
    pub model_path: Option<String>,
    /// Optional explicit CSV tags file path (auto-discovered inside `model_dir` when omitted).
    #[serde(default)]
    pub tags_csv_path: Option<String>,
    /// Confidence threshold for general tags (category 0). Default: 0.35.
    #[serde(default = "default_wd_general_threshold")]
    pub general_threshold: f32,
    /// Confidence threshold for character tags (category 4). Default: 0.85.
    #[serde(default = "default_wd_character_threshold")]
    pub character_threshold: f32,
    /// Whether to include the top rating tag (`rating:general`, `rating:sensitive`, etc.).
    #[serde(default = "default_true")]
    pub include_rating: bool,
    /// Replace underscores with spaces in general/character tags for FTS5 search compatibility.
    #[serde(default = "default_true")]
    pub replace_underscore: bool,
}

impl Default for WdTaggerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            model_dir: default_wd_tagger_dir(),
            model_path: None,
            tags_csv_path: None,
            general_threshold: default_wd_general_threshold(),
            character_threshold: default_wd_character_threshold(),
            include_rating: true,
            replace_underscore: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AiConfig {
    #[serde(default = "default_embedding_model_id")]
    pub embedding_model_id: String,
    #[serde(default = "default_onnx_model_dir")]
    pub onnx_model_dir: String,
    /// Optional explicit path to `onnxruntime.dll` / `libonnxruntime.dylib` / `libonnxruntime.so`.
    /// When omitted, falls back to `ORT_DYLIB_PATH` or standard OS shared library search.
    #[serde(default)]
    pub onnx_runtime_dylib_path: Option<String>,
    #[serde(default)]
    pub execution_provider: ExecutionProviderPreference,
    #[serde(default)]
    pub wd_tagger: WdTaggerConfig,
    #[serde(default)]
    pub vlm: VlmConfig,
    #[serde(default)]
    pub asr: AsrConfig,
    #[serde(default)]
    pub gemini: GeminiFallbackConfig,
}

impl Default for AiConfig {
    fn default() -> Self {
        Self {
            embedding_model_id: default_embedding_model_id(),
            onnx_model_dir: default_onnx_model_dir(),
            onnx_runtime_dylib_path: None,
            execution_provider: ExecutionProviderPreference::Auto,
            wd_tagger: WdTaggerConfig::default(),
            vlm: VlmConfig::default(),
            asr: AsrConfig::default(),
            gemini: GeminiFallbackConfig::default(),
        }
    }
}

/// Optional Gemini API fallback for deep shot captions / complex reasoning (disabled by default).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GeminiFallbackConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_gemini_key_env")]
    pub api_key_env: String,
    #[serde(default = "default_gemini_model")]
    pub model: String,
    #[serde(default = "default_true")]
    pub only_on_low_confidence: bool,
}

impl Default for GeminiFallbackConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            api_key_env: default_gemini_key_env(),
            model: default_gemini_model(),
            only_on_low_confidence: true,
        }
    }
}

/// Phase 4 federated cloud registry connection settings (disabled by default).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RegistryConfig {
    #[serde(default)]
    pub enabled: bool,
    pub url: Option<String>,
    pub token: Option<String>,
}

fn default_node_id() -> String {
    "node-local-primary".to_string()
}

fn default_owner_id() -> String {
    DEFAULT_OWNER_ID.to_string()
}

fn default_node_name() -> String {
    "Local Edge Node".to_string()
}

fn default_bind_addr() -> String {
    "127.0.0.1:8787".to_string()
}

fn default_db_path() -> String {
    "./data/atujii.db".to_string()
}

fn default_cache_dir() -> String {
    "./cache".to_string()
}

fn default_embedding_model_id() -> String {
    DEFAULT_EMBEDDING_MODEL_ID.to_string()
}

fn default_onnx_model_dir() -> String {
    "./models/siglip2-base-patch16-naflex-v1".to_string()
}

fn default_gemini_key_env() -> String {
    "GEMINI_API_KEY".to_string()
}

fn default_gemini_model() -> String {
    "gemini-2.5-flash".to_string()
}

fn default_true() -> bool {
    true
}

fn default_watch_debounce_ms() -> u64 {
    800
}

fn default_vlm_endpoint() -> String {
    "http://127.0.0.1:11434".to_string()
}

fn default_vlm_model() -> String {
    "qwen2.5vl:7b".to_string()
}

fn default_asr_endpoint() -> String {
    "http://127.0.0.1:8080/v1".to_string()
}

fn default_asr_model() -> String {
    "whisper-1".to_string()
}

fn default_wd_tagger_dir() -> String {
    "./models/wd-tagger".to_string()
}

fn default_wd_general_threshold() -> f32 {
    0.35
}

fn default_wd_character_threshold() -> f32 {
    0.85
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_disables_gemini_and_locks_siglip2() {
        let cfg = NodeConfig::default();
        assert!(!cfg.ai.gemini.enabled);
        assert_eq!(cfg.ai.embedding_model_id, DEFAULT_EMBEDDING_MODEL_ID);
        assert_eq!(cfg.ai.execution_provider, ExecutionProviderPreference::Auto);
        assert!(!cfg.registry.enabled);
    }

    #[test]
    fn roundtrips_toml_config() {
        let cfg = NodeConfig::default();
        let raw = cfg.to_toml_string().unwrap();
        let parsed = NodeConfig::from_toml_str(&raw).unwrap();
        assert_eq!(cfg, parsed);
    }
}
