#!/usr/bin/env python3
"""
Atujii optional headless Blender worker for `.blend` deep inspection (armatures/rigs,
actions/animations, polycount, bounding box) and EEVEE/Cycles RGB/Depth/Normal/Wireframe passes.

Usage (invoked automatically by `atujii-indexer::BlenderWorker`):
  blender --background --factory-startup --python blender_inspect_render.py -- inspect <model_path>
  blender --background --factory-startup --python blender_inspect_render.py -- render <model_path> <camera_angle> <pass> <width> <height> <output_png>
"""

import json
import math
import os
import sys

import bpy
from mathutils import Vector

RESULT_PREFIX = "ATUJII_BLENDER_JSON:"


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load_model(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=path)
    else:
        clear_scene()
        if ext in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=path)
        elif ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=path)
        elif ext == ".obj":
            bpy.ops.wm.obj_import(filepath=path)
        elif ext in (".usd", ".usda", ".usdc", ".usdz"):
            bpy.ops.wm.usd_import(filepath=path)
        elif ext == ".stl":
            bpy.ops.wm.stl_import(filepath=path)
        else:
            raise ValueError(f"Unsupported 3D format for Blender worker: {ext}")


def compute_scene_stats(path: str) -> dict:
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    mesh_count = 0
    vertex_count = 0
    triangle_count = 0
    bbox_min = [math.inf, math.inf, math.inf]
    bbox_max = [-math.inf, -math.inf, -math.inf]
    has_rig = False

    depsgraph = bpy.context.evaluated_depsgraph_get()

    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            has_rig = True
        elif obj.type == "MESH":
            mesh_count += 1
            eval_obj = obj.evaluated_get(depsgraph)
            mesh = eval_obj.to_mesh()
            try:
                vertex_count += len(mesh.vertices)
                mesh.calc_loop_triangles()
                triangle_count += len(mesh.loop_triangles)
                for corner in obj.bound_box:
                    w = obj.matrix_world @ Vector(corner)
                    bbox_min[0] = min(bbox_min[0], w.x)
                    bbox_min[1] = min(bbox_min[1], w.y)
                    bbox_min[2] = min(bbox_min[2], w.z)
                    bbox_max[0] = max(bbox_max[0], w.x)
                    bbox_max[1] = max(bbox_max[1], w.y)
                    bbox_max[2] = max(bbox_max[2], w.z)
            finally:
                eval_obj.to_mesh_clear()

    animations = [act.name for act in bpy.data.actions]
    textures = [img.name for img in bpy.data.images if img.name != "Render Result"]
    valid_bbox = all(math.isfinite(v) for v in bbox_min + bbox_max)

    return {
        "format": ext,
        "mesh_count": mesh_count,
        "vertex_count": vertex_count,
        "triangle_count": triangle_count,
        "has_rig": has_rig,
        "animations": animations,
        "textures": textures,
        "bbox_min": [round(v, 5) for v in bbox_min] if valid_bbox else None,
        "bbox_max": [round(v, 5) for v in bbox_max] if valid_bbox else None,
    }


def direction_for_angle(angle: str) -> Vector:
    preset = angle.strip().lower()
    mapping = {
        "front": Vector((0.0, -1.0, 0.0)),
        "back": Vector((0.0, 1.0, 0.0)),
        "side": Vector((1.0, 0.0, 0.0)),
        "right": Vector((1.0, 0.0, 0.0)),
        "left": Vector((-1.0, 0.0, 0.0)),
        "top": Vector((0.0, -0.01, 1.0)),
        "iso": Vector((1.0, -1.0, 0.75)),
        "wireframe": Vector((1.0, -1.0, 0.75)),
    }
    if preset in mapping:
        return mapping[preset].normalized()
    parts = [float(p.strip()) for p in preset.split(",")]
    if len(parts) == 3:
        return Vector((parts[0], parts[1], parts[2])).normalized()
    return Vector((1.0, -1.0, 0.75)).normalized()


def setup_camera_and_render(
    path: str, camera_angle: str, render_pass: str, width: int, height: int, output_png: str
):
    load_model(path)
    stats = compute_scene_stats(path)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in dir(bpy.types) else "CYCLES"
    if scene.render.engine == "CYCLES":
        scene.cycles.device = "CPU"
        scene.cycles.samples = 16
    scene.render.resolution_x = max(128, min(4096, width))
    scene.render.resolution_y = max(128, min(4096, height))
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = output_png

    # Frame bounding box
    if stats["bbox_min"] and stats["bbox_max"]:
        bmin = Vector(stats["bbox_min"])
        bmax = Vector(stats["bbox_max"])
        center = (bmin + bmax) * 0.5
        radius = max((bmax - bmin).length * 0.5, 0.5)
    else:
        center = Vector((0.0, 0.0, 0.0))
        radius = 1.5

    cam_data = bpy.data.cameras.new("AtujiiCam")
    cam_obj = bpy.data.objects.new("AtujiiCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    dir_vec = direction_for_angle(camera_angle)
    cam_obj.location = center + dir_vec * (radius * 2.8)
    look_quat = (center - cam_obj.location).to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = look_quat.to_euler()

    # Add neutral key light if scene has none
    if not any(o.type == "LIGHT" for o in bpy.data.objects):
        light_data = bpy.data.lights.new("AtujiiSun", type="SUN")
        light_data.energy = 3.0
        light_obj = bpy.data.objects.new("AtujiiSun", light_data)
        light_obj.location = center + Vector((radius * 2.0, -radius * 2.0, radius * 3.0))
        scene.collection.objects.link(light_obj)

    view_layer = bpy.context.view_layer
    pass_lower = render_pass.strip().lower()

    if pass_lower in ("depth", "normal"):
        scene.use_nodes = True
        tree = scene.node_tree
        tree.nodes.clear()
        rl = tree.nodes.new("CompositorNodeRLayers")
        comp = tree.nodes.new("CompositorNodeComposite")

        if pass_lower == "depth":
            view_layer.use_pass_z = True
            norm = tree.nodes.new("CompositorNodeNormalize")
            inv = tree.nodes.new("CompositorNodeInvert")
            tree.links.new(rl.outputs["Depth"], norm.inputs[0])
            tree.links.new(norm.outputs[0], inv.inputs["Color"])
            tree.links.new(inv.outputs["Color"], comp.inputs["Image"])
        elif pass_lower == "normal":
            view_layer.use_pass_normal = True
            # Remap normal [-1, 1] -> [0, 1] for ControlNet normal map compatibility
            mul = tree.nodes.new("CompositorNodeMixRGB")
            mul.blend_type = "MULTIPLY"
            mul.inputs[2].default_value = (0.5, 0.5, 0.5, 1.0)
            add = tree.nodes.new("CompositorNodeMixRGB")
            add.blend_type = "ADD"
            add.inputs[2].default_value = (0.5, 0.5, 0.5, 1.0)
            tree.links.new(rl.outputs["Normal"], mul.inputs[1])
            tree.links.new(mul.outputs[0], add.inputs[1])
            tree.links.new(add.outputs[0], comp.inputs["Image"])
    elif pass_lower == "wireframe":
        for obj in bpy.data.objects:
            if obj.type == "MESH":
                mod = obj.modifiers.new(name="AtujiiWire", type="WIREFRAME")
                mod.thickness = 0.01

    os.makedirs(os.path.dirname(os.path.abspath(output_png)), exist_ok=True)
    bpy.ops.render.render(write_still=True)


def main():
    if "--" not in sys.argv:
        raise SystemExit("Expected '--' separator before worker arguments")
    args = sys.argv[sys.argv.index("--") + 1 :]
    if not args:
        raise SystemExit("Missing command: inspect | render")

    cmd = args[0]
    if cmd == "inspect":
        model_path = args[1]
        load_model(model_path)
        stats = compute_scene_stats(model_path)
        print(RESULT_PREFIX + json.dumps(stats, ensure_ascii=False))
    elif cmd == "render":
        model_path, angle, render_pass, w, h, out_png = args[1:7]
        setup_camera_and_render(model_path, angle, render_pass, int(w), int(h), out_png)
        print(RESULT_PREFIX + json.dumps({"ok": True, "output": out_png}))
    else:
        raise SystemExit(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()
