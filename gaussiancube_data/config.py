"""Shared Gin CLI and validation artifact provenance."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import gin
import torch


def parse_gin(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--gin_file", action="append", required=True)
    parser.add_argument("--gin_param", action="append", default=[])
    args = parser.parse_args()
    gin.parse_config_files_and_bindings(args.gin_file, args.gin_param, skip_unknown=False)
    return args


def environment_provenance():
    packages = {}
    for name in ("torch", "gsplat", "numpy", "gin-config", "plyfile", "Pillow", "scipy", "torchvision", "lpips", "POT", "lapjv"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    source = Path(__file__).resolve().parents[1]
    revision = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True)
    return {"generator_commit": revision.stdout.strip() if revision.returncode == 0 else None,
            "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "packages": packages, "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}


def source_provenance(root, relative_paths):
    root = Path(root)
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in relative_paths}
    diff = subprocess.run(["git", "-C", str(root), "diff", "HEAD", "--", *relative_paths],
                          capture_output=True, text=True, check=True).stdout
    return {"root": str(root.resolve()), "commit": commit, "sha256": files, "diff": diff}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
