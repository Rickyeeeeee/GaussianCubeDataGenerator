"""Portable ShapeNet generation from an immutable manifest through GaussianCubes."""

import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

import gin

from gaussiancube_data.fitting import FitConfig
from gaussiancube_data.rendering import render_gaussians
from gaussiancube_data.generation import atomic_json, prepare_manifest, scene_lock
from gaussiancube_data.structuralize import fit_directory
from gaussiancube_data.workers import PilotWorkers


CONFIGS = Path(__file__).resolve().parent / "configs"


def child_command(module, config, bindings):
    command = [sys.executable, "-m", "gaussiancube_data." + module]
    if config:
        command.append("--gin_file=" + str(CONFIGS / config))
    return command + ["--gin_param=" + key + "=" + repr(value) for key, value in bindings.items()]


def gpu_jobs(rows, data_root, blender, stage, grid_sizes, cpu_threads, render_device, stop_after, compute_lpips):
    jobs = []
    for row in rows:
        commands = []
        if stage in ("render", "all"):
            commands.append(child_command("render_shapenet", "render.gin", {
                "render.mesh_path": row["mesh_path"], "render.scene_id": row["scene_id"], "render.data_root": str(data_root),
                "render.blender": str(blender), "render.seed": int(row["seed"]), "render.cpu_threads": cpu_threads,
                "render.render_device": render_device}))
        if stage in ("fit", "all"):
            for side in grid_sizes:
                resolution = 128 if side == 16 else 512
                fitting_bindings = {"FitConfig." + key: value for key, value in gin.get_bindings(FitConfig).items()}
                if set(fitting_bindings) & {"FitConfig.grid_resolution", "FitConfig.image_resolution", "FitConfig.iterations"}:
                    raise ValueError("Select budgets with grid_sizes; image size and iteration count are derived")
                fitting_bindings.update({"render_gaussians." + key: value for key, value in gin.get_bindings(render_gaussians).items()})
                commands.append(child_command("fit_gaussians", "fit_%d.gin" % side, {**fitting_bindings,
                    "fit.scene_dir": str(Path(data_root) / "renders" / str(resolution) / row["scene_id"]),
                    "fit.output_dir": str(fit_directory(data_root, row, side)), "fit.seed": int(row["seed"]),
                    "fit.stop_after": stop_after, "fit.compute_lpips": compute_lpips}))
        if commands:
            jobs.append({"scene_id": row["scene_id"], "commands": commands, "label": stage})
    return jobs


def execute_workers(workers, ids):
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ids)) as pool:
        futures = [pool.submit(workers.run, resource) for resource in ids]
        try:
            for future in futures:
                future.result()
        except BaseException:
            workers.stop()
            raise
    return workers.failures


class AssignmentWorkers(PilotWorkers):
    resource_kind = "CPU worker"

    @staticmethod
    def environment(worker):
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        return environment


@gin.configurable("generate")
def generate(shapenet_root, data_root, blender=None, gpu_ids=(), stage="all", dry_run=False, cpu_threads=8,
             render_device="AUTO", stop_after=None, compute_lpips=True, manifest_name="pilot",
             categories=("02958343", "03001627"), limit_per_category=2, grid_sizes=(16, 32), seed=42,
             shard_index=0, num_shards=1, cpu_workers=1):
    if stage not in ("render", "fit", "structuralize", "all"):
        raise ValueError("Unknown generation stage")
    if not grid_sizes or len(set(grid_sizes)) != len(grid_sizes) or set(grid_sizes) - {16, 32}:
        raise ValueError("Select distinct grid sizes 16 and/or 32")
    if cpu_workers < 1 or cpu_threads < 1 or num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid concurrency/shard settings")
    needs_gpu = stage != "structuralize"
    if len(set(gpu_ids)) != len(gpu_ids) or any(not isinstance(gpu, int) or gpu < 0 for gpu in gpu_ids):
        raise ValueError("GPU IDs must be distinct nonnegative physical indices")
    if needs_gpu and not dry_run and not gpu_ids:
        raise ValueError("Select GPUs explicitly with --gpu-ids")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not set(map(str, gpu_ids)).issubset(set(visible.split(","))):
        raise ValueError("Requested GPUs are outside CUDA_VISIBLE_DEVICES")
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive")
    if stage in ("render", "all") and not blender:
        raise ValueError("Set the Blender executable")
    data_root = Path(data_root)
    if stage in ("fit", "structuralize") and not (data_root / "manifests" / (manifest_name + ".csv")).exists():
        raise ValueError("Stage requires an existing frozen manifest")
    if dry_run:
        rows = prepare_manifest(shapenet_root, data_root, limit_per_category, seed, True, categories, manifest_name,
                                validate_assets=stage in ("render", "all"))
    else:
        with scene_lock(data_root / ".locks/manifest.lock"):
            rows = prepare_manifest(shapenet_root, data_root, limit_per_category, seed, False, categories, manifest_name,
                                    validate_assets=stage in ("render", "all"))
    rows = rows[shard_index::num_shards]
    jobs = gpu_jobs(rows, data_root, blender, stage, grid_sizes, cpu_threads, render_device, stop_after, compute_lpips)
    cpu_jobs = [{"scene_id": row["scene_id"], "label": "structuralize", "commands": [
        [sys.executable, "-m", "gaussiancube_data.structuralize", "--data-root", str(data_root),
         "--scene-id", row["scene_id"], "--category", row["category"], "--side", str(side)] for side in grid_sizes]}
        for row in rows] if stage in ("structuralize", "all") and stop_after is None else []
    summary = {"manifest_name": manifest_name, "shard_index": shard_index, "num_shards": num_shards,
               "gpu_ids": list(gpu_ids), "gpu_jobs": jobs, "cpu_jobs": cpu_jobs}
    if dry_run:
        print(json.dumps(summary, indent=2))
        return []
    failures = []
    if jobs:
        workers = PilotWorkers(jobs, data_root)
        if stage in ("fit", "all"):
            subprocess.run([sys.executable, "-c", "from gsplat.cuda._backend import _C; print('gsplat CUDA ready')"],
                           env=workers.environment(gpu_ids[0]), check=True)
        failures.extend(execute_workers(workers, gpu_ids))
    if cpu_jobs:
        failed = {failure["scene_id"] for failure in failures}
        workers = AssignmentWorkers([job for job in cpu_jobs if job["scene_id"] not in failed], data_root)
        failures.extend(execute_workers(workers, list(range(cpu_workers))))
    atomic_json(data_root / ("failures_%s_shard%d.json" % (manifest_name, shard_index)), failures)
    atomic_json(data_root / ("generation_%s_shard%d.json" % (manifest_name, shard_index)), {
        "complete": not failures and stop_after is None, "diagnostic": stop_after is not None,
        "stage": stage, "grid_sizes": list(grid_sizes), "scene_ids": [row["scene_id"] for row in rows],
        "failures": failures, "operative_gin": gin.operative_config_str()})
    return failures
