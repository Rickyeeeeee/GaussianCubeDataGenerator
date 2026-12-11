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


class PilotWorkers:
    def __init__(self, jobs, data_root):
        self.jobs = queue.Queue()
        for job in jobs:
            self.jobs.put(job)
        self.data_root = Path(data_root)
        self.mutex = threading.Lock()
        self.children = set()
        self.stopped = False
        self.failures = []

    def stop(self):
        with self.mutex:
            self.stopped = True
            for child in list(self.children):
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)

    @staticmethod
    def environment(gpu):
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        environment.setdefault("OMP_NUM_THREADS", "1")
        environment.setdefault("MAX_JOBS", "2")
        return environment

    def run(self, gpu):
        environment = self.environment(gpu)
        while not self.stopped:
            try:
                job = self.jobs.get_nowait()
            except queue.Empty:
                break
            try:
                with scene_lock(self.data_root / ".locks" / (job["scene_id"] + ".pipeline.lock")):
                    for index, command in enumerate(job["commands"]):
                        log_path = self.data_root / "logs" / job["scene_id"] / ("stage_%d.log" % index)
                        log_path.parent.mkdir(parents=True, exist_ok=True)
                        with log_path.open("a") as log:
                            with self.mutex:
                                if self.stopped:
                                    break
                                child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                                         stderr=subprocess.STDOUT, start_new_session=True)
                                self.children.add(child)
                            try:
                                result = child.wait()
                            finally:
                                with self.mutex:
                                    self.children.discard(child)
                            if result:
                                raise RuntimeError("Subprocess failed (%d): %s; log: %s" % (result, command, log_path))
                    if not self.stopped:
                        print("Finished", job["scene_id"], "GPU", gpu, flush=True)
            except (OSError, ValueError, RuntimeError) as error:
                with self.mutex:
                    failure = {"scene_id": job["scene_id"], "gpu": gpu, "error": str(error)}
                    self.failures.append(failure)
                    print(json.dumps(failure), flush=True)
            finally:
                self.jobs.task_done()


@gin.configurable("generate")
def generate(shapenet_root, data_root, blender, gpu_ids=(), stage="all", dry_run=False, cpu_threads=8,
             render_device="AUTO", stop_after=None, compute_lpips=True):
    if stage not in ("render", "fit", "all"):
        raise ValueError("stage must be render, fit, or all")
    if len(set(gpu_ids)) != len(gpu_ids) or any(not isinstance(gpu, int) or gpu < 0 for gpu in gpu_ids):
        raise ValueError("GPU IDs must be distinct nonnegative physical indices")
    if not dry_run and not gpu_ids:
        raise ValueError("Set generate.gpu_ids explicitly")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not set(map(str, gpu_ids)).issubset(set(visible.split(","))):
        raise ValueError("Requested GPUs are outside CUDA_VISIBLE_DEVICES")
    manifest = Path(data_root) / "manifests/pilot.csv"
    if manifest.exists():
        rows = resolve_rows(read_manifest(manifest), shapenet_root, data_root)
        for row in rows:
            if material_dependencies(row["mesh_path"]) != json.loads(row["asset_hashes"]):
                raise ValueError("Frozen asset identity changed: " + row["scene_id"])
    elif dry_run:
        rows = prepare_manifest(shapenet_root, data_root, dry_run=True)
    else:
        raise ValueError("Run prepare_pilot and inspect the frozen manifest first")
    jobs = [{"scene_id": row["scene_id"], "commands": scene_commands(row, data_root, blender, stage, cpu_threads,
                                                                    render_device, stop_after, compute_lpips)} for row in rows]
    if dry_run:
        print(json.dumps({"gpu_ids": gpu_ids, "jobs": jobs}, indent=2))
        return []
    workers = PilotWorkers(jobs, data_root)
    # Compile/load once before workers can contend for the shared extension cache.
    if stage in ("fit", "all"):
        subprocess.run([sys.executable, "-c", "from gsplat.cuda._backend import _C; print('gsplat CUDA ready')"],
                       env=workers.environment(gpu_ids[0]), cwd=ROOT, check=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
        futures = [pool.submit(workers.run, gpu) for gpu in gpu_ids]
        try:
            for future in futures:
                future.result()
        except BaseException:
            workers.stop()
            raise
    atomic_json(Path(data_root) / "failures.json", workers.failures)
    return workers.failures


if __name__ == "__main__":
    parse_gin(__doc__)
    raise SystemExit(1 if generate() else 0)
