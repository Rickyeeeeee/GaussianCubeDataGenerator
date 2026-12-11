"""Independent object subprocesses with explicit resources and cancellation."""

import json
import os
import queue
import signal
import subprocess
import threading
from pathlib import Path

from gaussiancube_data.generation import scene_lock

ROOT = Path(__file__).resolve().parents[1]


class PilotWorkers:
    resource_kind = "GPU"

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
                        log_path = self.data_root / "logs" / job["scene_id"] / ("%s_%d.log" % (job.get("label", "stage"), index))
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
                        print("Finished", job["scene_id"], self.resource_kind, gpu, flush=True)
            except (OSError, ValueError, RuntimeError) as error:
                with self.mutex:
                    failure = {"scene_id": job["scene_id"], "gpu" if self.resource_kind == "GPU" else "cpu_worker": gpu, "error": str(error)}
                    self.failures.append(failure)
                    print(json.dumps(failure), flush=True)
            finally:
                self.jobs.task_done()
