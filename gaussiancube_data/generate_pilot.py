"""One explicitly selected GPU per worker; independent scene subprocesses."""

import concurrent.futures
import json
import os
import queue
import signal
import subprocess
import sys
import threading
from pathlib import Path

import gin

from gaussiancube_data.config import parse_gin
from gaussiancube_data.generation import atomic_json, material_dependencies, prepare_manifest, read_manifest, resolve_rows, scene_lock


ROOT = Path(__file__).resolve().parents[1]


def scene_commands(row, data_root, blender, stage, cpu_threads, render_device, stop_after, compute_lpips):
    commands = []
    if stage in ("render", "all"):
        command = [sys.executable, str(ROOT / "render_shapenet.py"), "--gin_file=" + str(ROOT / "configs/render.gin")]
        bindings = {"render.mesh_path": row["mesh_path"], "render.scene_id": row["scene_id"],
                    "render.data_root": str(data_root), "render.blender": str(blender), "render.seed": int(row["seed"]),
                    "render.cpu_threads": cpu_threads, "render.render_device": render_device}
        commands.append(command + ["--gin_param=" + key + "=" + repr(value) for key, value in bindings.items()])
    if stage in ("fit", "all"):
        for side, resolution in ((16, 128), (32, 512)):
            command = [sys.executable, str(ROOT / "fit_gaussians.py"),
                       "--gin_file=" + str(ROOT / ("configs/fit_%d.gin" % side))]
            bindings = {"fit.scene_dir": str(Path(data_root) / "renders" / str(resolution) / row["scene_id"]),
                        "fit.output_dir": str(Path(data_root) / "fits" / row["category"] / ("n%d" % side) / str(resolution) / row["scene_id"].split("/")[1]),
                        "fit.seed": int(row["seed"]), "fit.stop_after": stop_after, "fit.compute_lpips": compute_lpips}
            commands.append(command + ["--gin_param=" + key + "=" + repr(value) for key, value in bindings.items()])
    return commands


from gaussiancube_data.workers import PilotWorkers
from gaussiancube_data.pipeline import generate


if __name__ == "__main__":
    parse_gin(__doc__)
    raise SystemExit(1 if generate() else 0)
