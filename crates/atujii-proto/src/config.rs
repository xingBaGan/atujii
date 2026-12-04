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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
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
    pub gemini: GeminiFallbackConfig,
}

impl Default for AiConfig {
    fn default() -> Self {
        Self {
            embedding_model_id: default_embedding_model_id(),
            onnx_model_dir: default_onnx_model_dir(),
            onnx_runtime_dylib_path: None,
            execution_provider: ExecutionProviderPreference::Auto,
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
