"""Fit one object with GaussianCube's constrained gsplat strategy."""

import json
import tempfile
import time
from pathlib import Path

import gin
import torch
from gsplat import export_splats
from tqdm import tqdm

from gaussiancube_data.config import parse_gin
from gaussiancube_data.fitting import CameraCycle, FitConfig, build_optimizers, fitting_loss, initialize_gaussians, position_lr, reference_ssim, cache_fitting_data, fitting_target
from gaussiancube_data.gaussian_cube import activate_raw_gaussians, validate_gaussians
from gaussiancube_data.gaussian_cube_strategy import GaussianCubeStrategy
from gaussiancube_data.generation import load_fitting_scene, scene_lock
from gaussiancube_data.rendering import render_gaussians


@torch.no_grad()
def evaluate(params, cameras, images, device, metric_model=None):
    rows = []
    for index in range(5):
        camera = {key: value[index:index + 1].to(device) if torch.is_tensor(value) else value for key, value in cameras.items()}
        rgb = render_gaussians(activate_raw_gaussians(params), camera)["rgb"].clamp(0, 1)
        target = fitting_target(images, index, device)
        mse = (rgb - target).square().mean().clamp_min(1e-20)
        row = {"frame": index, "psnr": (-10 * mse.log10()).item(),
               "ssim": reference_ssim(rgb.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2)).item()}
        if metric_model is not None:
            row["lpips"] = metric_model(rgb.permute(0, 3, 1, 2) * 2 - 1, target.permute(0, 3, 1, 2) * 2 - 1).mean().item()
        rows.append(row)
    return {"views": rows, "mean": {key: sum(row[key] for row in rows) / len(rows) for key in rows[0] if key != "frame"}}


@gin.configurable("fit")
def fit(scene_dir, output_dir, seed=42, device="cuda:0", stop_after=None, compute_lpips=True, config=None,
        cache_images_on_gpu=True, show_progress=True):
    config = FitConfig() if config is None else config
    output = Path(output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Lock outside the output directory so completed fits contain only their three artifacts.
    with scene_lock(output.parent / ".locks" / (output.name + ".lock")):
        if all((output / name).is_file() for name in ("ckpt.pt", "point_cloud.ply", "val.json")):
            print("Already complete:", output, flush=True)
            return
        device = torch.device(device)
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        cameras, images, extent, _ = load_fitting_scene(scene_dir, config.image_resolution, show_progress=show_progress)
        if cache_images_on_gpu:
            cache_bytes = images.numel() + sum(value.numel() * value.element_size() for value in cameras.values() if torch.is_tensor(value))
            print("Caching %d images and cameras on %s (%.1f MiB, uint8 RGB)" % (len(images), device, cache_bytes / 1024**2), flush=True)
            free_bytes, _ = torch.cuda.mem_get_info(device)
            if cache_bytes > free_bytes:
                raise RuntimeError("Image cache exceeds free GPU memory; set fit.cache_images_on_gpu=False")
            cameras, images = cache_fitting_data(cameras, images, device)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        params = initialize_gaussians(config.initial_count, seed, device)
        optimizers = build_optimizers(params, config, extent)
        strategy = GaussianCubeStrategy(config, extent)
        strategy.initialize_state(params)
        cycle = CameraCycle(range(5, len(images)), seed)
        last = config.iterations if stop_after is None else min(stop_after, config.iterations)
        if last < 1:
            raise ValueError("stop_after must be positive")
        metric_model = None
        if compute_lpips and any(step <= last for step in config.eval_iterations):
            import lpips
            with torch.random.fork_rng(devices=[device]):
                metric_model = lpips.LPIPS(net="vgg").eval().to(device)
        started = time.monotonic()
        metrics = None
        with tqdm(range(1, last + 1), total=last, unit="iter", dynamic_ncols=True,
                  desc="Fit n%d %s" % (config.grid_resolution, output.name), disable=not show_progress) as progress:
            for iteration in progress:
                for optimizer in optimizers.values():
                    optimizer.zero_grad(set_to_none=True)
                optimizers["means"].param_groups[0]["lr"] = position_lr(iteration, config, extent)
                camera_id = cycle.next()
                camera = {key: value[camera_id:camera_id + 1].to(device) if torch.is_tensor(value) else value for key, value in cameras.items()}
                result = render_gaussians(activate_raw_gaussians(params), camera)
                loss = fitting_loss(result["rgb"], fitting_target(images, camera_id, device))
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite fitting loss at iteration %d" % iteration)
                loss.backward()
                if iteration in config.eval_iterations:
                    metrics = evaluate(params, cameras, images, device, metric_model)
                    tqdm.write("Evaluation %d: %s" % (iteration, json.dumps(metrics["mean"])))
                event = strategy.step_post_backward(params, optimizers, result["info"], iteration,
                                                    config.image_resolution, config.image_resolution)
                if iteration < config.iterations:
                    for optimizer in optimizers.values():
                        optimizer.step()
                if event or iteration % config.log_interval == 0 or iteration in (1, last):
                    record = {"iteration": iteration, "loss": loss.item(), "count": len(params["means"]),
                              "position_lr": optimizers["means"].param_groups[0]["lr"], **event}
                    if show_progress:
                        progress.set_postfix(loss="%.5f" % record["loss"], splats=record["count"],
                                             lr="%.2e" % record["position_lr"],
                                             gpu_mib="%.0f" % (torch.cuda.max_memory_allocated(device) / 1024**2))
                    else:
                        print(json.dumps(record), flush=True)
        if last < config.iterations:
            print("Diagnostic stopped at iteration %d; no fit files saved." % last, flush=True)
            return
        validate_gaussians(params, raw=True)
        splats = {"means": params["means"].detach().cpu(), "sh0": params["features_dc"].detach().cpu().unsqueeze(1),
                  "shN": torch.empty(len(params["means"]), 0, 3), "opacities": params["opacities"].detach().cpu().flatten(),
                  "scales": params["scales"].detach().cpu(), "quats": params["quats"].detach().cpu()}
        val = {**metrics["mean"], "views": metrics["views"], "num_GS": len(params["means"]), "iteration": last,
               "elapsed_seconds": time.monotonic() - started, "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device)}
        # Stage all outputs outside the fit directory; val.json is the final completion marker.
        with tempfile.TemporaryDirectory(prefix=".fit-", dir=output.parent) as temporary:
            staging = Path(temporary)
            torch.save({"splats": splats, "iteration": last}, staging / "ckpt.pt")
            export_splats(means=splats["means"], scales=splats["scales"], quats=splats["quats"],
                          opacities=splats["opacities"], sh0=splats["sh0"], shN=splats["shN"],
                          format="ply", save_to=str(staging / "point_cloud.ply"))
            (staging / "val.json").write_text(json.dumps(val, indent=2, allow_nan=False) + "\n")
            output.mkdir(parents=True, exist_ok=True)
            # Remove a stale completion marker before replacing any partial output.
            (output / "val.json").unlink(missing_ok=True)
            for name in ("ckpt.pt", "point_cloud.ply", "val.json"):
                (staging / name).replace(output / name)
        return val


if __name__ == "__main__":
    parse_gin(__doc__)
    fit()
