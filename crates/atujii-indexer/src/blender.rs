use std::path::{Path, PathBuf};
use std::process::Stdio;

use async_trait::async_trait;
use atujii_proto::{ModelView, ModelViewAngle, RenderPass, new_uuid_v7};
use tokio::process::Command;

use crate::model3d::{F3dModelPipeline, Model3dMetadata, compose_4view_sheet};
use crate::pipeline::{IndexerError, Model3dPipeline};
use crate::tools::DiscoveredTools;

const BLENDER_JSON_PREFIX: &str = "ATUJII_BLENDER_JSON:";

/// Optional headless Blender CLI worker for `.blend` deep rig/animation inspection and Normal/Cycles passes.
#[derive(Debug, Clone)]
pub struct BlenderWorker {
    blender_path: Option<PathBuf>,
    script_path: PathBuf,
}

impl BlenderWorker {
    pub fn from_tools(tools: &DiscoveredTools, script_override: Option<&str>) -> Self {
        let script_path = script_override
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from("workers")
                    .join("blender-worker")
                    .join("blender_inspect_render.py")
            });
        Self {
            blender_path: tools.blender.clone(),
            script_path,
        }
    }

    pub fn is_available(&self) -> bool {
        self.blender_path.is_some() && self.script_path.is_file()
    }

    fn require_blender(&self) -> Result<&Path, IndexerError> {
        let exe = self
            .blender_path
            .as_deref()
            .ok_or(IndexerError::MissingTool("blender"))?;
        if !self.script_path.is_file() {
            return Err(IndexerError::InvalidInput(format!(
                "blender worker script not found at '{}'",
                self.script_path.display()
            )));
        }
        Ok(exe)
    }

    /// Builds exact headless Blender CLI arguments for `inspect` mode.
    pub fn build_inspect_args(&self, model_path: &Path) -> Vec<String> {
        vec![
            "--background".into(),
            "--factory-startup".into(),
            "--python".into(),
            self.script_path.to_string_lossy().into_owned(),
            "--".into(),
            "inspect".into(),
            model_path.to_string_lossy().into_owned(),
        ]
    }

    /// Builds exact headless Blender CLI arguments for `render` mode.
    pub fn build_render_args(
        &self,
        model_path: &Path,
        camera_angle: &str,
        pass: RenderPass,
        width: u32,
        height: u32,
        output_path: &Path,
    ) -> Vec<String> {
        let pass_str = match pass {
            RenderPass::Rgb => "rgb",
            RenderPass::Depth => "depth",
            RenderPass::Wireframe => "wireframe",
            RenderPass::Normal => "normal",
        };
        vec![
            "--background".into(),
            "--factory-startup".into(),
            "--python".into(),
            self.script_path.to_string_lossy().into_owned(),
            "--".into(),
            "render".into(),
            model_path.to_string_lossy().into_owned(),
            camera_angle.to_string(),
            pass_str.to_string(),
            width.clamp(128, 4096).to_string(),
            height.clamp(128, 4096).to_string(),
            output_path.to_string_lossy().into_owned(),
        ]
    }

    pub async fn inspect_async(&self, model_path: &Path) -> Result<Model3dMetadata, IndexerError> {
        let exe = self.require_blender()?;
        let args = self.build_inspect_args(model_path);
        let output = Command::new(exe)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await?;

        if !output.status.success() {
            return Err(IndexerError::CommandFailed {
                tool: "blender",
                code: output.status.code(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_blender_inspect_stdout(&stdout)
    }

    pub async fn render_pass(
        &self,
        model_path: &Path,
        camera_angle: &str,
        pass: RenderPass,
        width: u32,
        height: u32,
        output_path: &Path,
    ) -> Result<(), IndexerError> {
        let exe = self.require_blender()?;
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let args = self.build_render_args(model_path, camera_angle, pass, width, height, output_path);
        let output = Command::new(exe)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await?;

        if !output.status.success() {
            return Err(IndexerError::CommandFailed {
                tool: "blender",
                code: output.status.code(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }
        Ok(())
    }
}

/// Parses the JSON line prefixed with `ATUJII_BLENDER_JSON:` from headless Blender stdout.
pub fn parse_blender_inspect_stdout(stdout: &str) -> Result<Model3dMetadata, IndexerError> {
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix(BLENDER_JSON_PREFIX))
        .ok_or_else(|| {
            IndexerError::Parse("blender worker stdout missing ATUJII_BLENDER_JSON payload".into())
        })?;
    serde_json::from_str::<Model3dMetadata>(line)
        .map_err(|e| IndexerError::Parse(format!("failed to decode blender metadata JSON: {e}")))
}

/// Composite 3D pipeline: uses fast `F3dModelPipeline` by default, seamlessly delegating `.blend`
/// files and `RenderPass::Normal` (or fallback when `f3d` is absent) to `BlenderWorker`.
#[derive(Debug, Clone)]
pub struct HybridModel3dPipeline {
    f3d: F3dModelPipeline,
    blender: BlenderWorker,
}

impl HybridModel3dPipeline {
    pub fn from_tools(tools: &DiscoveredTools, blender_script: Option<&str>) -> Self {
        Self {
            f3d: F3dModelPipeline::from_tools(tools),
            blender: BlenderWorker::from_tools(tools, blender_script),
        }
    }

    pub fn blender_worker(&self) -> &BlenderWorker {
        &self.blender
    }

    fn is_blend_file(path: &Path) -> bool {
        path.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("blend"))
    }
}

#[async_trait]
impl Model3dPipeline for HybridModel3dPipeline {
    fn inspect_metadata(&self, model_path: &Path) -> Result<Model3dMetadata, IndexerError> {
        self.f3d.inspect_metadata(model_path)
    }

    async fn render_standard_views(
        &self,
        model_path: &Path,
        asset_id: &str,
        output_dir: &Path,
    ) -> Result<Vec<ModelView>, IndexerError> {
        if Self::is_blend_file(model_path) && self.blender.is_available() {
            let asset_dir = output_dir.join(asset_id);
            std::fs::create_dir_all(&asset_dir)?;
            let angles = [
                ModelViewAngle::Front,
                ModelViewAngle::Side,
                ModelViewAngle::Back,
                ModelViewAngle::Iso,
            ];
            let mut views = Vec::with_capacity(4);
            let mut sheet_inputs = Vec::with_capacity(4);
            for angle in angles {
                let file_name = format!("{}.png", angle.as_str());
                let out_path = asset_dir.join(&file_name);
                self.blender
                    .render_pass(model_path, angle.as_str(), RenderPass::Rgb, 768, 768, &out_path)
                    .await?;
                views.push(ModelView {
                    id: new_uuid_v7(),
                    asset_id: asset_id.to_string(),
                    view_angle: angle,
                    proxy_path: format!("3d_views/{asset_id}/{file_name}"),
                });
                sheet_inputs.push((angle, out_path));
            }
            let _ = compose_4view_sheet(&sheet_inputs, &asset_dir.join("sheet_4view.png"));
            return Ok(views);
        }

        self.f3d
            .render_standard_views(model_path, asset_id, output_dir)
            .await
    }

    async fn render_pass(
        &self,
        model_path: &Path,
        camera_angle: &str,
        pass: RenderPass,
        width: u32,
        height: u32,
        output_path: &Path,
    ) -> Result<(), IndexerError> {
        if (Self::is_blend_file(model_path) || pass == RenderPass::Normal)
            && self.blender.is_available()
        {
            return self
                .blender
                .render_pass(model_path, camera_angle, pass, width, height, output_path)
                .await;
        }
        self.f3d
            .render_pass(model_path, camera_angle, pass, width, height, output_path)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_blender_worker_stdout_json() {
        let stdout = "Blender 4.3.0\nRead blend: /models/hero.blend\n\
                      ATUJII_BLENDER_JSON:{\"format\":\"blend\",\"mesh_count\":3,\"vertex_count\":12000,\"triangle_count\":21000,\"has_rig\":true,\"animations\":[\"Walk\",\"Jump\"],\"textures\":[\"Albedo.png\"],\"bbox_min\":[-1,0,-1],\"bbox_max\":[1,2,1]}\n";
        let meta = parse_blender_inspect_stdout(stdout).unwrap();
        assert_eq!(meta.format, "blend");
        assert!(meta.has_rig);
        assert_eq!(meta.animations, vec!["Walk", "Jump"]);
        assert_eq!(meta.triangle_count, 21000);
    }

    #[test]
    fn builds_headless_blender_render_args() {
        let worker = BlenderWorker::from_tools(
            &DiscoveredTools::default(),
            Some("workers/blender-worker/blender_inspect_render.py"),
        );
        let args = worker.build_render_args(
            Path::new("hero.blend"),
            "iso",
            RenderPass::Normal,
            1024,
            1024,
            Path::new("out_normal.png"),
        );
        assert!(args.contains(&"--background".to_string()));
        assert!(args.contains(&"normal".to_string()));
        assert!(args.contains(&"out_normal.png".to_string()));
    }
}
