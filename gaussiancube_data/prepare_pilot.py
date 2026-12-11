"""Freeze pilot membership and stage selected archived v2 assets."""

import json
import sys
from pathlib import Path

import gin

from gaussiancube_data.config import parse_gin
from gaussiancube_data.generation import prepare_manifest, scene_lock


@gin.configurable("prepare")
def prepare(shapenet_root, data_root, count=2, seed=42, dry_run=False):
    if dry_run:
        rows = prepare_manifest(shapenet_root, data_root, count, seed, dry_run=True)
    else:
        with scene_lock(Path(data_root) / ".prepare.lock"):
            rows = prepare_manifest(shapenet_root, data_root, count, seed)
    print(json.dumps(rows, indent=2), flush=True)
    return rows


if __name__ == "__main__":
    parse_gin(__doc__)
    prepare()
