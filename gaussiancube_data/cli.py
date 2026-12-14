"""Thin command interfaces; scientific defaults live in Gin."""

import argparse
import json
from pathlib import Path

import gin

from gaussiancube_data.pipeline import generate
from gaussiancube_data.preprocess import load_dataset, preprocess


def parse(description, command):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--gin_file", action="append", default=[])
    parser.add_argument("--gin_param", action="append", default=[])
    parser.add_argument("--data-root")
    parser.add_argument("--manifest-name")
    parser.add_argument("--grid-sizes", type=int, nargs="+", choices=(16, 32))
    parser.add_argument("--dry-run", action="store_true", default=None)
    if command == "generate":
        parser.add_argument("--shapenet-root")
        parser.add_argument("--blender")
        parser.add_argument("--gpu-ids", type=int, nargs="+")
        parser.add_argument("--stage", choices=("render", "fit", "structuralize", "all"))
        parser.add_argument("--categories", nargs="+", choices=("02958343", "03001627"))
        parser.add_argument("--limit-per-category", type=int)
        parser.add_argument("--shard-index", type=int)
        parser.add_argument("--num-shards", type=int)
        parser.add_argument("--stop-after", type=int)
    else:
        parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    # Resolve CLI files before Gin tries its package-resource fallback for missing paths.
    config_files = []
    for filename in args.gin_file:
        path = Path(filename).expanduser().resolve()
        if not path.is_file():
            parser.error("Gin config file does not exist: " + filename)
        config_files.append(str(path))
    gin.parse_config_files_and_bindings(config_files, args.gin_param, skip_unknown=False)
    prefix = "generate" if command == "generate" else "preprocess"
    for key, value in vars(args).items():
        if key not in ("gin_file", "gin_param", "validate_only") and value is not None:
            with gin.unlock_config():
                gin.bind_parameter(prefix + "." + key, value)
    return args


def generate_main():
    parse("Render, fit, and construct ShapeNet GaussianCubes", "generate")
    generate()


def preprocess_main():
    args = parse("Validate GaussianCubes and compute training statistics", "preprocess")
    if args.validate_only:
        bindings = gin.get_bindings(preprocess)
        root = Path(bindings["data_root"])
        sides = bindings.get("grid_sizes", (16, 32))
        manifest = root / "manifests" / (bindings.get("manifest_name", "pilot") + ".csv")
        from gaussiancube_data.generation import read_manifest
        categories = sorted({row["category"] for row in read_manifest(manifest)})
        for category in categories:
            for side in sides:
                rows, _, _ = load_dataset(root / "cubes" / category / ("n%d" % side))
                print(json.dumps({"category": category, "grid": side, "objects": len(rows), "valid": True}))
    else:
        result = preprocess()
        raise SystemExit(0 if result["complete"] else 1)
