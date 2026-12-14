"""Fit one rendered object using the released GaussianCube strategy."""

import json
import sys
import time
from pathlib import Path

import gin
import torch
from PIL import Image
from tqdm import tqdm

from gaussiancube_data.config import environment_provenance, parse_gin
from gaussiancube_data.fitting import CameraCycle, FitConfig, build_optimizers, fitting_loss, initialize_gaussians, position_lr, reference_ssim, cache_fitting_data, fitting_target
from gaussiancube_data.gaussian_cube import activate_raw_gaussians, validate_gaussians
from gaussiancube_data.gaussian_cube_strategy import GaussianCubeStrategy
from gaussiancube_data.generation import atomic_json, file_hash, identity_hash, load_fitting_scene, scene_lock
from gaussiancube_data.rendering import render_gaussians


def save_checkpoint(path, params, optimizers, strategy, cycle, iteration, identity, device):
    payload = {"params": {key: value.detach().cpu() for key, value in params.items()},
               "optimizers": {key: optimizer.state_dict() for key, optimizer in optimizers.items()},
               "strategy": strategy.state_dict(), "cycle": cycle.state_dict(), "iteration": iteration,
               "identity": identity, "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device)}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path, params, optimizers, strategy, cycle, identity, device):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload["identity"] != identity:
        raise ValueError("Checkpoint inputs/configuration do not match this run")
    for key in params:
        params[key] = torch.nn.Parameter(payload["params"][key])
        optimizers[key].param_groups[0]["params"] = [params[key]]
        optimizers[key].load_state_dict(payload["optimizers"][key])
    strategy.load_state_dict(payload["strategy"], device)
    cycle.load_state_dict(payload["cycle"])
    torch.set_rng_state(payload["cpu_rng"].cpu())
    torch.cuda.set_rng_state(payload["cuda_rng"].cpu(), device)
    return payload["iteration"]


@torch.no_grad()
def evaluate(params, cameras, images, directory, device, metric_model=None):
    directory.mkdir(parents=True, exist_ok=True)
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
        preview = torch.cat([target[0], rgb[0]], dim=1).cpu().numpy()
        Image.fromarray((preview * 255).round().astype("uint8")).save(directory / ("%03d.png" % index))
    return {"views": rows, "mean": {key: sum(row[key] for row in rows) / len(rows) for key in rows[0] if key != "frame"}}


@gin.configurable("fit")
def fit(scene_dir, output_dir, seed=42, device="cuda:0", stop_after=None, resume=True, compute_lpips=True, config=None, cache_images_on_gpu=True, show_progress=True):
    config = FitConfig() if config is None else config
    device = torch.device(device)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with scene_lock(output / ".fit.lock"):
        cameras, images, extent, scene_meta = load_fitting_scene(scene_dir, config.image_resolution, show_progress=show_progress)
        code_root = Path(__file__).resolve().parent
        code_files = [Path(__file__).resolve(), code_root / "fitting.py", code_root / "gaussian_cube_strategy.py",
                      code_root / "rendering.py", code_root / "gaussian_cube.py", code_root / "generation.py", code_root / "cameras.py"]
        code_hashes = {str(path.relative_to(code_root)): file_hash(path) for path in code_files}
        inputs = {"config": vars(config), "seed": seed, "scene_identity": scene_meta["identity"],
                  "file_hashes": scene_meta["file_hashes"], "extent": extent, "code_hashes": code_hashes,
                  "renderer_bindings": gin.get_bindings(render_gaussians), "compute_lpips": compute_lpips,
                  "runtime": environment_provenance()["packages"]}
        identity = identity_hash(inputs)
        metadata_path = output / "metadata.json"
        if metadata_path.exists():
            existing = json.loads(metadata_path.read_text())
            if existing["identity"] != identity:
                raise ValueError("Output directory belongs to a different input/configuration")
            if existing["complete"]:
                if existing["splats_sha256"] != file_hash(output / "splats.pt"):
                    raise ValueError("Completed checkpoint checksum mismatch")
                print("Already complete:", output, flush=True)
                return existing
        if cache_images_on_gpu:
            cache_bytes = images.numel() + sum(value.numel() * value.element_size() for value in cameras.values() if torch.is_tensor(value))
            print("Caching %d images and cameras on %s (%.1f MiB, uint8 RGB)" % (len(images), device, cache_bytes / 1024**2), flush=True)
            free_bytes, _ = torch.cuda.mem_get_info(device)
            if cache_bytes > free_bytes:
                raise RuntimeError("Image cache exceeds free GPU memory; set fit.cache_images_on_gpu=False")
            cameras, images = cache_fitting_data(cameras, images, device)
        else:
            print("Keeping images on CPU; transferring one view per fitting step", flush=True)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        params = initialize_gaussians(config.initial_count, seed, device)
        optimizers = build_optimizers(params, config, extent)
        strategy = GaussianCubeStrategy(config, extent)
        strategy.initialize_state(params)
        cycle = CameraCycle(range(5, len(images)), seed)
        iteration = 0
        if (output / "resume.pt").exists():
            if not resume:
                raise ValueError("A resumable run already exists; use another output directory")
            iteration = load_checkpoint(output / "resume.pt", params, optimizers, strategy, cycle, identity, device)
        metadata = {"identity": identity, "inputs": inputs, "complete": False, "environment": environment_provenance(),
                    "execution": {"cache_images_on_gpu": cache_images_on_gpu, "show_progress": show_progress}}
        atomic_json(metadata_path, metadata)
        (output / "config.gin").write_text(gin.operative_config_str())
        last = config.iterations if stop_after is None else min(stop_after, config.iterations)
        if last <= iteration:
            raise ValueError("stop_after must exceed the completed iteration")
        metric_model = None
        if compute_lpips and any(iteration < step <= last for step in config.eval_iterations):
            import lpips
            with torch.random.fork_rng(devices=[device]):
                metric_model = lpips.LPIPS(net="vgg").eval().to(device)
            metric_paths = [Path(torch.hub.get_dir()) / "checkpoints/vgg16-397923af.pth",
                            Path(lpips.__file__).parent / "weights/v0.1/vgg.pth"]
            metadata["metric_weights"] = {str(path): file_hash(path) for path in metric_paths}
            atomic_json(metadata_path, metadata)
        started = time.monotonic()
        first_iteration = iteration + 1
        with (output / "events.jsonl").open("a", buffering=1) as events, tqdm(
                range(first_iteration, last + 1), initial=iteration, total=last, unit="iter", dynamic_ncols=True,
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
                # Reference evaluates/saves the current fit before topology changes.
                if iteration in config.eval_iterations:
                    progress.set_description("Evaluating n%d at %d" % (config.grid_resolution, iteration))
                    metrics = evaluate(params, cameras, images, output / "eval" / str(iteration), device, metric_model)
                    atomic_json(output / ("metrics_%d.json" % iteration), metrics)
                    tqdm.write("Evaluation %d: %s" % (iteration, json.dumps(metrics["mean"])))
                    progress.set_description("Fit n%d %s" % (config.grid_resolution, output.name))
                event = strategy.step_post_backward(params, optimizers, result["info"], iteration,
                                                      config.image_resolution, config.image_resolution)
                if iteration < config.iterations:
                    for optimizer in optimizers.values():
                        optimizer.step()
                if event or iteration % config.log_interval == 0 or iteration in (first_iteration, last):
                    record = {"iteration": iteration, "camera": camera_id, "loss": loss.item(), "count": len(params["means"]),
                              "position_lr": optimizers["means"].param_groups[0]["lr"], "elapsed_seconds": time.monotonic() - started, **event}
                    events.write(json.dumps(record, allow_nan=False) + "\n")
                    if show_progress:
                        progress.set_postfix(loss="%.5f" % record["loss"], splats=record["count"],
                                             lr="%.2e" % record["position_lr"],
                                             gpu_mib="%.0f" % (torch.cuda.max_memory_allocated(device) / 1024**2))
                    else:
                        print(json.dumps(record), flush=True)
                if iteration % config.checkpoint_interval == 0 or iteration == last:
                    save_checkpoint(output / "resume.pt", params, optimizers, strategy, cycle, iteration, identity, device)
        (output / "config.gin").write_text(gin.operative_config_str())
        validate_gaussians(params, raw=True)
        splats = {"means": params["means"].detach().cpu(), "sh0": params["features_dc"].detach().cpu().unsqueeze(1),
                  "shN": torch.empty(len(params["means"]), 0, 3), "opacities": params["opacities"].detach().cpu().flatten(),
                  "scales": params["scales"].detach().cpu(), "quats": params["quats"].detach().cpu()}
        checkpoint = output / ("splats.pt" if last == config.iterations else "preview_splats.pt")
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save({"splats": splats, "iteration": last}, temporary)
        temporary.replace(checkpoint)
        metadata.update(iteration=last, count=len(params["means"]), complete=last == config.iterations,
                        elapsed_seconds=time.monotonic() - started, peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated(device))
        if metadata["complete"]:
            metadata["splats_sha256"] = file_hash(checkpoint)
            atomic_json(output / "metrics.json", json.loads((output / ("metrics_%d.json" % last)).read_text()))
        atomic_json(metadata_path, metadata)
        return metadata


if __name__ == "__main__":
    parse_gin(__doc__)
    fit()
