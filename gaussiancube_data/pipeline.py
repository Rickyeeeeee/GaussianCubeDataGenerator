"""Direct, fail-fast ShapeNet generation: render, fit, then structuralize."""

import json
import os
from pathlib import Path

import gin
import torch

from gaussiancube_data.fit_gaussians import fit
from gaussiancube_data.fitting import FitConfig
from gaussiancube_data.generation import atomic_json, prepare_manifest, scene_lock
from gaussiancube_data.render_shapenet import render
from gaussiancube_data.structuralize import fit_directory, structuralize


@gin.configurable("generate")
def generate(shapenet_root, data_root, blender=None, gpu_ids=(), stage="all", dry_run=False, cpu_threads=8,
             render_device="AUTO", stop_after=None, compute_lpips=True, manifest_name="pilot",
             categories=("02958343", "03001627"), limit_per_category=2, grid_sizes=(16, 32), seed=42,
             shard_index=0, num_shards=1):
    if stage not in ("render", "fit", "structuralize", "all"):
        raise ValueError("Unknown generation stage")
    if not grid_sizes or len(set(grid_sizes)) != len(grid_sizes) or set(grid_sizes) - {16, 32}:
        raise ValueError("Select distinct grid sizes 16 and/or 32")
    if cpu_threads < 1 or num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid thread/shard settings")
    if len(gpu_ids) > 1 or any(not isinstance(gpu, int) or gpu < 0 for gpu in gpu_ids):
        raise ValueError("Run one GPU per invocation; use separate manifest shards for multiple GPUs")
    if stage != "structuralize" and not dry_run and not gpu_ids:
        raise ValueError("Select one physical GPU with --gpu-ids")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu_ids and visible is not None and str(gpu_ids[0]) not in visible.split(","):
        raise ValueError("Requested GPU is outside CUDA_VISIBLE_DEVICES")
    gpu = gpu_ids[0] if gpu_ids else None
    device = "cuda:%d" % (visible.split(",").index(str(gpu)) if visible is not None and gpu is not None else (gpu or 0))
    if stop_after is not None and stop_after < 1:
        raise ValueError("stop_after must be positive")
    if stage in ("render", "all") and not blender:
        raise ValueError("Set the Blender executable")
    if set(gin.get_bindings(FitConfig)) & {"grid_resolution", "image_resolution", "iterations"}:
        raise ValueError("Select budgets with grid_sizes; image size and iteration count are derived")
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
    if dry_run:
        print(json.dumps({"manifest_name": manifest_name, "shard_index": shard_index, "num_shards": num_shards,
                          "gpu_ids": list(gpu_ids), "stage": stage, "grid_sizes": list(grid_sizes),
                          "scene_ids": [row["scene_id"] for row in rows]}, indent=2))
        return

    # Compile in this process so failures retain their Python traceback and terminal output.
    if rows and stage in ("fit", "all"):
        torch.cuda.set_device(device)
        print("Loading gsplat CUDA extension (first use may compile)...", flush=True)
        os.environ.setdefault("VERBOSE", "1")
        from gsplat.cuda._backend import _C
        if _C is None:
            raise RuntimeError("gsplat CUDA extension failed to load")
        print("gsplat CUDA ready", flush=True)
    for index, row in enumerate(rows, 1):
        print("\n[%d/%d] %s" % (index, len(rows), row["scene_id"]), flush=True)
        with scene_lock(data_root / ".locks" / (row["scene_id"] + ".pipeline.lock")):
            if stage in ("render", "all"):
                print("Rendering 512px views and deriving 128px views", flush=True)
                render(row["mesh_path"], row["scene_id"], data_root, blender, seed=int(row["seed"]),
                       render_device=render_device, cpu_threads=cpu_threads, gpu_id=gpu)
            for side in grid_sizes:
                if stage in ("fit", "all"):
                    config = FitConfig(grid_resolution=side)
                    print("Fitting n%d / %dpx / %d iterations" % (side, config.image_resolution, config.iterations), flush=True)
                    fit(data_root / "renders" / str(config.image_resolution) / row["scene_id"],
                        fit_directory(data_root, row, side), seed=int(row["seed"]), device=device,
                        stop_after=stop_after, compute_lpips=compute_lpips, config=config)
                if stage in ("structuralize", "all") and stop_after is None:
                    print("Structuralizing n%d" % side, flush=True)
                    structuralize(data_root, row, side)
            print("Finished", row["scene_id"], flush=True)
    atomic_json(data_root / ("generation_%s_shard%d.json" % (manifest_name, shard_index)), {
        "complete": stop_after is None, "diagnostic": stop_after is not None, "stage": stage,
        "grid_sizes": list(grid_sizes), "scene_ids": [row["scene_id"] for row in rows],
        "operative_gin": gin.operative_config_str()})
