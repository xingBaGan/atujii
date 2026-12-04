use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Stdio;

use async_trait::async_trait;
use atujii_proto::{ModelView, ModelViewAngle, RenderPass, new_uuid_v7};
use image::{GenericImage, Rgba, RgbaImage, imageops::FilterType};
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::bitmap_font::draw_label_banner;
use crate::pipeline::{IndexerError, Model3dPipeline};
use crate::tools::DiscoveredTools;

/// Structured 3D model geometry & rig report stored in `assets.extra_meta_json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Model3dMetadata {
    pub format: String,
    pub mesh_count: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub has_rig: bool,
    pub animations: Vec<String>,
    pub textures: Vec<String>,
    pub bbox_min: Option<[f32; 3]>,
    pub bbox_max: Option<[f32; 3]>,
}

/// Inspects 3D model structure in pure Rust (supports `.glb`/`.gltf` and `.obj` natively;
/// other formats like `.fbx`/`.usd`/`.stl`/`.blend` return format info until F3D/Blender worker runs).
pub fn inspect_model3d_metadata(path: &Path) -> Result<Model3dMetadata, IndexerError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("unknown")
        .to_ascii_lowercase();

    match ext.as_str() {
        "glb" | "gltf" => inspect_gltf(path, &ext),
        "obj" => inspect_obj(path),
        _ => Ok(Model3dMetadata {
            format: ext,
            ..Default::default()
        }),
    }
}

fn inspect_gltf(path: &Path, ext: &str) -> Result<Model3dMetadata, IndexerError> {
    let gltf = gltf::Gltf::open(path)
        .map_err(|e| IndexerError::Parse(format!("glTF parse failed for '{}': {e}", path.display())))?;

    let mut mesh_count = 0usize;
    let mut vertex_count = 0usize;
    let mut triangle_count = 0usize;
    let mut bbox_min: Option<[f32; 3]> = None;
    let mut bbox_max: Option<[f32; 3]> = None;

    for mesh in gltf.meshes() {
        mesh_count += 1;
        for prim in mesh.primitives() {
            if let Some(pos) = prim.get(&gltf::Semantic::Positions) {
                vertex_count += pos.count();
                let bb = prim.bounding_box();
                bbox_min = Some(match bbox_min {
                    Some(cur) => [
                        cur[0].min(bb.min[0]),
                        cur[1].min(bb.min[1]),
                        cur[2].min(bb.min[2]),
                    ],
                    None => bb.min,
                });
                bbox_max = Some(match bbox_max {
                    Some(cur) => [
                        cur[0].max(bb.max[0]),
                        cur[1].max(bb.max[1]),
                        cur[2].max(bb.max[2]),
                    ],
                    None => bb.max,
                });
            }
            if let Some(indices) = prim.indices() {
                triangle_count += indices.count() / 3;
            } else if let Some(pos) = prim.get(&gltf::Semantic::Positions) {
                triangle_count += pos.count() / 3;
            }
        }
    }

    let has_rig = gltf.skins().next().is_some();
    let animations: Vec<String> = gltf
        .animations()
        .enumerate()
        .map(|(i, a)| a.name().map(str::to_string).unwrap_or_else(|| format!("anim_{i}")))
        .collect();
    let textures: Vec<String> = gltf
        .textures()
        .enumerate()
        .map(|(i, t)| t.name().map(str::to_string).unwrap_or_else(|| format!("tex_{i}")))
        .collect();

    Ok(Model3dMetadata {
        format: ext.to_string(),
        mesh_count,
        vertex_count,
        triangle_count,
        has_rig,
        animations,
        textures,
        bbox_min,
        bbox_max,
    })
}

fn inspect_obj(path: &Path) -> Result<Model3dMetadata, IndexerError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let mut vertex_count = 0usize;
    let mut triangle_count = 0usize;
    let mut mesh_names = Vec::new();
    let mut bbox_min: Option<[f32; 3]> = None;
    let mut bbox_max: Option<[f32; 3]> = None;

    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("v ") {
            let coords: Vec<f32> = rest
                .split_whitespace()
                .take(3)
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if coords.len() == 3 {
                vertex_count += 1;
                bbox_min = Some(match bbox_min {
                    Some(cur) => [
                        cur[0].min(coords[0]),
                        cur[1].min(coords[1]),
                        cur[2].min(coords[2]),
                    ],
                    None => [coords[0], coords[1], coords[2]],
                });
                bbox_max = Some(match bbox_max {
                    Some(cur) => [
                        cur[0].max(coords[0]),
                        cur[1].max(coords[1]),
                        cur[2].max(coords[2]),
                    ],
                    None => [coords[0], coords[1], coords[2]],
                });
            }
        } else if let Some(rest) = trimmed.strip_prefix("f ") {
            let verts = rest.split_whitespace().count();
            if verts >= 3 {
                triangle_count += verts - 2;
            }
        } else if let Some(name) = trimmed.strip_prefix("o ").or_else(|| trimmed.strip_prefix("g "))
        {
            let n = name.trim();
            if !n.is_empty() && !mesh_names.iter().any(|x| x == n) {
                mesh_names.push(n.to_string());
            }
        }
    }

    Ok(Model3dMetadata {
        format: "obj".to_string(),
        mesh_count: mesh_names.len().max(usize::from(vertex_count > 0)),
        vertex_count,
        triangle_count,
        has_rig: false,
        animations: Vec::new(),
        textures: Vec::new(),
        bbox_min,
        bbox_max,
    })
}

/// Maps a semantic camera angle preset (`front`, `side`, `back`, `iso`) or custom `dx,dy,dz`
/// direction into F3D's `--camera-direction` vector.
fn camera_direction_for_angle(angle: &str) -> String {
    match angle.trim().to_ascii_lowercase().as_str() {
        "front" => "0,0,-1".to_string(),
        "back" => "0,0,1".to_string(),
        "side" | "right" => "-1,0,0".to_string(),
        "left" => "1,0,0".to_string(),
        "top" => "0,-1,0.01".to_string(),
        "iso" | "isometric" | "wireframe" => "-1,-0.65,-1".to_string(),
        custom => custom.to_string(),
    }
}

/// Builds headless F3D CLI arguments for rendering RGB, Depth (`--display-depth`), or Wireframe passes.
pub fn build_f3d_args(
    model_path: &Path,
    camera_angle: &str,
    pass: RenderPass,
    width: u32,
    height: u32,
    output_path: &Path,
) -> Vec<String> {
    let mut args = vec![
        model_path.to_string_lossy().into_owned(),
        format!("--output={}", output_path.to_string_lossy()),
        format!("--resolution={},{}", width.clamp(128, 4096), height.clamp(128, 4096)),
        format!("--camera-direction={}", camera_direction_for_angle(camera_angle)),
        "--up=+Y".into(),
        "--axis=false".into(),
        "--grid=false".into(),
        "--filename=false".into(),
        "--metadata=false".into(),
        "--no-background".into(),
    ];

    match pass {
        RenderPass::Rgb => {
            args.push("--tone-mapping".into());
        }
        RenderPass::Depth => {
            args.push("--display-depth".into());
        }
        RenderPass::Wireframe => {
            args.push("--edges".into());
        }
        RenderPass::Normal => {
            args.push("--point-sprites=false".into());
            args.push("--color-by-normal".into());
        }
    }

    args
}

/// Composites rendered 3D views into a labeled 2x2 contact sheet (`FRONT`, `SIDE`, `BACK`, `ISO`).
pub fn compose_4view_sheet(
    views: &[(ModelViewAngle, PathBuf)],
    output_path: &Path,
) -> Result<(), IndexerError> {
    if views.is_empty() {
        return Err(IndexerError::InvalidInput(
            "cannot compose 4-view sheet with zero views".into(),
        ));
    }
    let tile = 512u32;
    let gutter = 8u32;
    let mut canvas =
        RgbaImage::from_pixel(tile * 2 + gutter * 3, tile * 2 + gutter * 3, Rgba([20, 22, 26, 255]));

    for (idx, (angle, path)) in views.iter().take(4).enumerate() {
        let col = (idx as u32) % 2;
        let row = (idx as u32) / 2;
        let x = gutter + col * (tile + gutter);
        let y = gutter + row * (tile + gutter);

        let mut img = image::open(path)?
            .resize_exact(tile, tile, FilterType::Lanczos3)
            .to_rgba8();
        draw_label_banner(&mut img, 8, 8, angle.as_str(), 2);
        let _ = canvas.copy_from(&img, x, y);
    }

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    canvas.save(output_path)?;
    Ok(())
}

/// Headless `f3d` implementation of `Model3dPipeline`.
#[derive(Debug, Clone)]
pub struct F3dModelPipeline {
    f3d_path: Option<PathBuf>,
}

impl F3dModelPipeline {
    pub fn from_tools(tools: &DiscoveredTools) -> Self {
        Self {
            f3d_path: tools.f3d.clone(),
        }
    }

    fn require_f3d(&self) -> Result<&Path, IndexerError> {
        self.f3d_path
            .as_deref()
            .ok_or(IndexerError::MissingTool("f3d"))
    }
}

#[async_trait]
impl Model3dPipeline for F3dModelPipeline {
    fn inspect_metadata(&self, model_path: &Path) -> Result<Model3dMetadata, IndexerError> {
        inspect_model3d_metadata(model_path)
    }

    async fn render_standard_views(
        &self,
        model_path: &Path,
        asset_id: &str,
        output_dir: &Path,
    ) -> Result<Vec<ModelView>, IndexerError> {
        let _ = self.require_f3d()?;
        let asset_dir = output_dir.join(asset_id);
        std::fs::create_dir_all(&asset_dir)?;

        let angles = [
            ModelViewAngle::Front,
            ModelViewAngle::Side,
            ModelViewAngle::Back,
            ModelViewAngle::Iso,
        ];

        let mut views = Vec::with_capacity(angles.len());
        let mut sheet_inputs = Vec::with_capacity(angles.len());

        for angle in angles {
            let file_name = format!("{}.png", angle.as_str());
            let out_path = asset_dir.join(&file_name);
            self.render_pass(model_path, angle.as_str(), RenderPass::Rgb, 768, 768, &out_path)
                .await?;

            // Store POSIX relative path under cache (`views/<asset_id>/<angle>.png`)
            let rel_proxy = format!("3d_views/{asset_id}/{file_name}");
            views.push(ModelView {
                id: new_uuid_v7(),
                asset_id: asset_id.to_string(),
                view_angle: angle,
                proxy_path: rel_proxy,
            });
            sheet_inputs.push((angle, out_path));
        }

        let sheet_path = asset_dir.join("sheet_4view.png");
        let _ = compose_4view_sheet(&sheet_inputs, &sheet_path);

        Ok(views)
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
        let f3d = self.require_f3d()?;
        if let Some(parent) = output_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let args = build_f3d_args(model_path, camera_angle, pass, width, height, output_path);
        let output = Command::new(f3d)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await?;

        if !output.status.success() {
            return Err(IndexerError::CommandFailed {
                tool: "f3d",
                code: output.status.code(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn inspects_obj_geometry_and_bbox() {
        let dir = TempDir::new().unwrap();
        let obj_path = dir.path().join("tri.obj");
        let mut f = File::create(&obj_path).unwrap();
        writeln!(f, "o MechaTorso").unwrap();
        writeln!(f, "v 0.0 0.0 0.0").unwrap();
        writeln!(f, "v 2.0 0.0 0.0").unwrap();
        writeln!(f, "v 0.0 3.0 0.0").unwrap();
        writeln!(f, "v 0.0 0.0 4.0").unwrap();
        writeln!(f, "f 1 2 3 4").unwrap();

        let meta = inspect_model3d_metadata(&obj_path).unwrap();
        assert_eq!(meta.format, "obj");
        assert_eq!(meta.mesh_count, 1);
        assert_eq!(meta.vertex_count, 4);
        assert_eq!(meta.triangle_count, 2); // quad triangulates into 2 tris
        assert_eq!(meta.bbox_min, Some([0.0, 0.0, 0.0]));
        assert_eq!(meta.bbox_max, Some([2.0, 3.0, 4.0]));
    }

    #[test]
    fn builds_depth_and_wireframe_f3d_cli_args() {
        let depth_args = build_f3d_args(
            Path::new("mech.glb"),
            "iso",
            RenderPass::Depth,
            1024,
            1024,
            Path::new("out_depth.png"),
        );
        assert!(depth_args.iter().any(|a| a == "--display-depth"));
        assert!(depth_args.iter().any(|a| a == "--resolution=1024,1024"));
        assert!(depth_args.iter().any(|a| a == "--camera-direction=-1,-0.65,-1"));

        let wire_args = build_f3d_args(
            Path::new("mech.glb"),
            "front",
            RenderPass::Wireframe,
            512,
            512,
            Path::new("out_wire.png"),
        );
        assert!(wire_args.iter().any(|a| a == "--edges"));
    }
}
