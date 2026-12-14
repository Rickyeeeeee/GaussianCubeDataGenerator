"""Launch the pinned Blender renderer and derive the paired 128px scene."""

import json
import os
import subprocess
import sys
from pathlib import Path

import gin

from gaussiancube_data.config import parse_gin
from gaussiancube_data.generation import atomic_json, downsample_scene, file_hash, identity_hash, material_dependencies, scene_lock, validate_scene


@gin.configurable("render")
def render(mesh_path, scene_id, data_root, blender, seed=42, render_device="AUTO", cpu_threads=8, dry_run=False, gpu_id=None):
    parts = scene_id.split("/")
    if len(parts) != 2 or parts[0] not in ("02958343", "03001627") or parts[1] in (".", "..", ""):
        raise ValueError("Invalid scene_id")
    if render_device not in ("AUTO", "CPU", "CUDA") or cpu_threads < 1:
        raise ValueError("Invalid render backend or CPU thread count")
    script = Path(__file__).resolve().with_name("blender_render.py")
    native = Path(data_root) / "renders/512" / scene_id
    config = {"mesh": str(Path(mesh_path).resolve()), "output": str(native.resolve()), "seed": seed,
              "mesh_extent": .9 if parts[0] == "02958343" else .7, "render_device": render_device,
              "cpu_threads": cpu_threads, "asset_hashes": material_dependencies(mesh_path),
              "script_sha256": file_hash(script), "blender_sha256": file_hash(blender)}
    scientific = {key: value for key, value in config.items() if key not in ("mesh", "output", "cpu_threads")}
    config["identity"] = identity_hash({"format_version": 2, **scientific})
    command = [str(blender), "--background", "--factory-startup", "-noaudio", "--python-exit-code", "1",
               "--python", str(script), "--", "--config", str(native / "request.json")]
    if dry_run:
        print(json.dumps({"command": command, "config": config}, indent=2))
        return config
    with scene_lock(Path(data_root) / ".locks" / (scene_id + ".render.lock")):
        native.mkdir(parents=True, exist_ok=True)
        if (native / "metadata.json").exists():
            validate_scene(native, 512, expected_identity=config["identity"])
        else:
            atomic_json(native / "request.json", config)
            environment = dict(os.environ)
            if gpu_id is not None:
                environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            print("Launching Blender:", " ".join(command), flush=True)
            # Blender needs its own Python runtime; inherit stdout/stderr for visible errors.
            process = subprocess.Popen(command, env=environment)
            try:
                returncode = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
            if returncode:
                raise subprocess.CalledProcessError(returncode, command)
            validate_scene(native, 512, expected_identity=config["identity"])
        downsample_scene(native, Path(data_root) / "renders/128" / scene_id)
    return config


if __name__ == "__main__":
    parse_gin(__doc__)
    render()
