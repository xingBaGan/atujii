use std::env;
use std::path::{Path, PathBuf};

use atujii_proto::{DEFAULT_EMBEDDING_MODEL_ID, NodeCapabilities, ToolsConfig};

/// Resolved executable paths for external media & 3D CLI tools on the current host.
#[derive(Debug, Clone, Default)]
pub struct DiscoveredTools {
    pub ffmpeg: Option<PathBuf>,
    pub ffprobe: Option<PathBuf>,
    pub f3d: Option<PathBuf>,
    pub blender: Option<PathBuf>,
}

impl DiscoveredTools {
    pub fn to_capabilities(&self, gpu: bool, gpu_backend: Option<String>) -> NodeCapabilities {
        NodeCapabilities {
            ffmpeg: self.ffmpeg.is_some(),
            ffprobe: self.ffprobe.is_some(),
            f3d: self.f3d.is_some(),
            blender: self.blender.is_some(),
            gpu,
            gpu_backend,
            embedding_models: vec![DEFAULT_EMBEDDING_MODEL_ID.to_string()],
        }
    }
}

fn find_in_path(binary_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    let candidates: Vec<String> = if cfg!(windows) && !binary_name.ends_with(".exe") {
        vec![format!("{binary_name}.exe"), binary_name.to_string()]
    } else {
        vec![binary_name.to_string()]
    };

    for dir in env::split_paths(&path_var) {
        for cand in &candidates {
            let full = dir.join(cand);
            if full.is_file() {
                return Some(full);
            }
        }
    }
    None
}

fn find_blender_well_known() -> Option<PathBuf> {
    if cfg!(windows) {
        let mut bases: Vec<PathBuf> = Vec::new();
        for env_key in ["ProgramFiles", "ProgramW6432", "LOCALAPPDATA"] {
            if let Some(val) = env::var_os(env_key) {
                bases.push(PathBuf::from(val).join("Blender Foundation"));
            }
        }
        bases.push(PathBuf::from(r"C:\Program Files\Blender Foundation"));

        let mut candidates: Vec<PathBuf> = Vec::new();
        for base in bases {
            if let Ok(entries) = std::fs::read_dir(&base) {
                for entry in entries.flatten() {
                    let exe = entry.path().join("blender.exe");
                    if exe.is_file() {
                        candidates.push(exe);
                    }
                }
            }
        }
        // Prefer the newest version folder name (e.g. "Blender 4.3" > "Blender 4.2")
        candidates.sort();
        return candidates.pop();
    }

    if cfg!(target_os = "macos") {
        let mac_app = PathBuf::from("/Applications/Blender.app/Contents/MacOS/Blender");
        if mac_app.is_file() {
            return Some(mac_app);
        }
    }

    None
}

fn resolve_tool(override_path: Option<&str>, binary_name: &str) -> Option<PathBuf> {
    if let Some(custom) = override_path
        && !custom.trim().is_empty()
    {
        let p = Path::new(custom.trim());
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        return None;
    }
    find_in_path(binary_name).or_else(|| {
        if binary_name == "blender" {
            find_blender_well_known()
        } else {
            None
        }
    })
}

/// Discovers `ffmpeg`, `ffprobe`, `f3d`, and `blender` using explicit config overrides first,
/// falling back to system `PATH` (cross-platform Windows `.exe` / Unix).
pub fn discover_tools(cfg: &ToolsConfig) -> DiscoveredTools {
    DiscoveredTools {
        ffmpeg: resolve_tool(cfg.ffmpeg_path.as_deref(), "ffmpeg"),
        ffprobe: resolve_tool(cfg.ffprobe_path.as_deref(), "ffprobe"),
        f3d: resolve_tool(cfg.f3d_path.as_deref(), "f3d"),
        blender: resolve_tool(cfg.blender_path.as_deref(), "blender"),
    }
}
