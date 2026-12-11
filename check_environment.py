"""Check the standalone runtime and optionally initialize CUDA/metric kernels."""

import argparse
import json
import subprocess
from pathlib import Path

import gin
import numpy as np
import torch

from gaussiancube_data.config import environment_provenance
from gaussiancube_data.cli import generate, preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gin_file", action="append", default=[])
    parser.add_argument("--gin_param", action="append", default=[])
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--lpips", action="store_true")
    args = parser.parse_args()
    gin.parse_config_files_and_bindings(args.gin_file, args.gin_param, skip_unknown=False)
    bindings = gin.get_bindings(generate)
    blender = bindings.get("blender")
    if blender is None:
        try:
            blender = gin.query_parameter("%BLENDER")
        except ValueError:
            pass
    report = environment_provenance()
    expected = {"torch": "2.1.2", "gsplat": "1.5.3", "numpy": "1.24.4", "POT": "0.9.3", "lapjv": "1.3.27"}
    for package, version in expected.items():
        actual = report["packages"][package]
        if actual is None or actual.split("+")[0] != version:
            raise ValueError("Runtime mismatch for %s: expected %s, got %s" % (package, version, actual))
    if report["torch_cuda"] != "11.8":
        raise ValueError("Baseline requires PyTorch's CUDA 11.8 runtime")
    # Probe the native solver in a child process: unsupported CPU instructions must fail visibly.
    subprocess.run([__import__("sys").executable, "-c",
                    "import lapjv,numpy as np; import ot; a,b,_=lapjv.lapjv(np.array([[0,1],[1,0]])); assert list(a)==[0,1]"], check=True)
    report["assignment_solver"] = "passed"
    if blender:
        report["blender"] = subprocess.run([str(blender), "--version"], check=True, capture_output=True, text=True, timeout=60).stdout.splitlines()[0]
        if "2.90" not in report["blender"]:
            raise ValueError("Baseline requires Blender 2.90; select alternatives as a separate data protocol")
    if args.warmup:
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        from gsplat.cuda._backend import _C
        if _C is None:
            raise RuntimeError("gsplat CUDA backend failed to load")
        report["gsplat_cuda"] = "ready"
    if args.lpips:
        import lpips
        lpips.LPIPS(net="vgg").eval()
        report["lpips"] = "ready"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
