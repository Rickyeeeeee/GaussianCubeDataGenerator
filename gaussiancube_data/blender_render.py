# Rendering setup adapted from NVIDIA GET3D.
# Copyright (c) 2022, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Applicable terms are preserved in docs/licenses/GET3D-LICENSE.txt.
"""Blender-only GET3D-derived scene setup; invoked with a resolved JSON config.

Rendering controls follow NVIDIA GET3D render_shapenet_data; see THIRD_PARTY_NOTICES.md.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    config = json.loads(Path(args.config).read_text())
    output = Path(config["output"])
    (output / "images").mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 32
    scene.cycles.filter_width = .01
    scene.cycles.diffuse_bounces = scene.cycles.glossy_bounces = 1
    scene.cycles.transparent_max_bounces = scene.cycles.transmission_bounces = 3
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = config["cpu_threads"]
    # Preserve the factory world and point light; remove only its default mesh.
    bpy.ops.object.select_all(action="DESELECT")
    for obj in list(scene.objects):
        if obj.type == "MESH":
            obj.select_set(True)
    bpy.ops.object.delete()
    bpy.ops.import_scene.obj(filepath=config["mesh"], use_edges=False, use_smooth_groups=False, split_mode="OFF",
                             axis_forward="-Z", axis_up="Y")
    meshes = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("OBJ has no meshes")
    for obj in meshes:
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.split_normals()
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    low = np.min(np.array([list(v) for v in corners]), axis=0)
    high = np.max(np.array([list(v) for v in corners]), axis=0)
    extent = float(max(high - low))
    if extent <= 0:
        raise ValueError("Degenerate mesh bounds")
    scale = config["mesh_extent"] / extent
    for obj in meshes:
        obj.scale *= scale
        obj.location *= scale
    bpy.context.view_layer.update()
    bpy.ops.object.light_add(type="AREA", location=(0, 0, .5))
    area = bpy.context.object
    area.data.energy = 30000
    area.scale = (100, 100, 100)
    camera = scene.objects["Camera"]
    camera.location = (0, 1.2, 0)
    camera.data.lens = 35
    camera.data.sensor_width = 32
    camera.data.sensor_fit = "HORIZONTAL"
    parent = bpy.data.objects.new("CameraOrbit", None)
    scene.collection.objects.link(parent)
    camera.parent = parent
    constraint = camera.constraints.new(type="TRACK_TO")
    constraint.target = parent
    constraint.track_axis, constraint.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    # Probe a tiny render before starting the 150-view workload.
    backend, fallback = "CPU", None
    if config["render_device"] != "CPU":
        try:
            preferences = bpy.context.preferences.addons["cycles"].preferences
            preferences.compute_device_type = "CUDA"
            preferences.get_devices()
            cuda_devices = [device for device in preferences.devices if device.type == "CUDA"]
            if not cuda_devices:
                raise RuntimeError("No CUDA device exposed to Blender")
            for device in preferences.devices:
                device.use = device.type == "CUDA"
            scene.cycles.device = "GPU"
            scene.render.resolution_x = scene.render.resolution_y = 8
            scene.cycles.samples, scene.cycles.use_denoising = 1, False
            bpy.ops.render.render(write_still=False)
            backend = "CUDA"
        except (RuntimeError, TypeError) as error:
            if config["render_device"] == "CUDA":
                raise
            fallback = str(error)
            scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "CPU"
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.cycles.samples, scene.cycles.use_denoising = 32, True
    rng = np.random.RandomState(config["seed"])
    azimuth, tilt = rng.rand(150) * 360, rng.rand(150) * 60
    focal = 512 * 35 / 32
    transforms = {"camera_angle_x": 2 * math.atan(32 / (2 * 35)), "aabb": [[-config["mesh_extent"] / 2] * 3,
                                                                                          [config["mesh_extent"] / 2] * 3],
                  "fl_x": focal, "fl_y": focal, "cx": 256, "cy": 256, "w": 512, "h": 512, "frames": []}
    hashes = {}
    for index in range(1 if config.get("validation_only", False) else 150):
        parent.rotation_euler = (math.radians(float(tilt[index])), 0, math.radians(float(azimuth[index])))
        scene.cycles.seed = int((config["seed"] + index) % (2 ** 31))
        bpy.context.view_layer.update()
        name = "images/%03d.png" % index
        scene.render.filepath = str(output / name)
        bpy.ops.render.render(write_still=True)
        transforms["frames"].append({"file_path": name, "transform_matrix": [list(row) for row in camera.matrix_world],
                                     "azimuth_degrees": float(azimuth[index]), "orbit_x_degrees": float(tilt[index]),
                                     "role": "fitting_eval" if index < 5 else "fitting"})
        hashes[name] = hashlib.sha256((output / name).read_bytes()).hexdigest()
    (output / "transforms.json").write_text(json.dumps(transforms, indent=2) + "\n")
    hashes["transforms.json"] = hashlib.sha256((output / "transforms.json").read_bytes()).hexdigest()
    metadata = {"complete": len(transforms["frames"]) == 150, "resolution": 512, "identity": config["identity"], "file_hashes": hashes,
                "config": config, "blender": bpy.app.version_string, "blender_build": bpy.app.build_hash.decode(),
                "backend": backend, "cuda_fallback": fallback, "mesh_scale": scale, "source_bounds": [low.tolist(), high.tolist()],
                "object_matrices": {obj.name: [list(row) for row in obj.matrix_world] for obj in meshes},
                "view_transform": scene.view_settings.view_transform, "look": scene.view_settings.look}
    temporary = output / "metadata.json.tmp"
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(output / "metadata.json")


if __name__ == "__main__":
    main()
