"""Validate frozen dataset membership and compute per-voxel population moments."""

import json
from pathlib import Path

import gin
import torch

from gaussiancube_data.generation import atomic_json, file_hash, identity_hash, read_manifest, scene_lock, write_manifest
from gaussiancube_data.structuralize import BOUNDS, REPRESENTATION, atomic_torch_save, cube_directory, validate_cube


def streaming_moments(cubes):
    mean, moment, count = None, None, 0
    for cube in cubes:
        cube = cube.double()
        count += 1
        if mean is None:
            mean, moment = torch.zeros_like(cube), torch.zeros_like(cube)
        delta = cube - mean
        mean += delta / count
        moment += delta * (cube - mean)
    if count == 0:
        raise ValueError("No training cubes")
    return mean, (moment / count).clamp_min(0), count


def load_dataset(directory):
    """Validate finalized manifest/statistics, independent of original asset roots."""
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    if not metadata.get("complete") or metadata["representation"] != REPRESENTATION:
        raise ValueError("Incomplete dataset")
    for name, key in (("manifest.csv", "manifest_sha256"), ("statistics.pt", "statistics_sha256")):
        if file_hash(directory / name) != metadata[key]:
            raise ValueError("Dataset manifest/statistics checksum mismatch")
    statistics = torch.load(directory / "statistics.pt", map_location="cpu", weights_only=True)
    if statistics["identity"] != metadata["identity"]:
        raise ValueError("Statistics belong to a different dataset")
    for key in ("category", "grid_resolution", "bound", "representation"):
        if statistics[key] != metadata[key]:
            raise ValueError("Statistics configuration mismatch")
    side = metadata["grid_resolution"]
    for key in ("mean", "variance", "std_raw", "std"):
        if tuple(statistics[key].shape) != (side, side, side, 14) or not torch.isfinite(statistics[key]).all():
            raise ValueError("Invalid statistics tensors")
    if (statistics["std"] <= 0).any():
        raise ValueError("Normalization standard deviations must be positive")
    import csv
    with (directory / "manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != statistics["count"] or len({row["scene_id"] for row in rows}) != len(rows):
        raise ValueError("Dataset membership/count mismatch")
    for row in rows:
        cube, cube_meta = validate_cube(directory / "objects", row["scene_id"].split("/")[1], metadata["category"], side)
        if row["cube_sha256"] != cube_meta["cube_sha256"] or row["cube_identity"] != cube_meta["identity"]:
            raise ValueError("Dataset cube changed after statistics were computed")
    return rows, statistics, metadata


@gin.configurable("preprocess")
def preprocess(data_root, manifest_name="pilot", grid_sizes=(16, 32), std_floor=1e-6, dry_run=False):
    if not grid_sizes or len(set(grid_sizes)) != len(grid_sizes) or set(grid_sizes) - {16, 32}:
        raise ValueError("Select distinct grid sizes 16 and/or 32")
    if not 0 < std_floor < 1:
        raise ValueError("Invalid standard deviation floor")
    data_root = Path(data_root)
    manifest = data_root / "manifests" / (manifest_name + ".csv")
    frozen = json.loads(manifest.with_suffix(".json").read_text())
    if frozen["sha256"] != file_hash(manifest):
        raise ValueError("Frozen manifest checksum changed")
    rows = read_manifest(manifest)
    groups = {}
    errors = []
    for category in sorted({row["category"] for row in rows}):
        selected = [row for row in rows if row["category"] == category]
        for side in sorted(grid_sizes):
            directory = cube_directory(data_root, category, side)
            valid = []
            for row in selected:
                try:
                    _, metadata = validate_cube(directory / "objects", row["scene_id"].split("/")[1], category, side)
                    valid.append({"scene_id": row["scene_id"], "category": category,
                                  "cube_path": "objects/" + row["scene_id"].split("/")[1] + ".pt",
                                  "cube_sha256": metadata["cube_sha256"], "cube_identity": metadata["identity"]})
                except (OSError, ValueError, KeyError, RuntimeError) as error:
                    errors.append({"scene_id": row["scene_id"], "grid": side, "error": str(error)})
            groups[(category, side)] = valid
    report = {"complete": not errors, "manifest_sha256": file_hash(manifest), "errors": errors,
              "counts": {category + "-" + str(side): len(valid) for (category, side), valid in groups.items()}}
    if dry_run:
        print(json.dumps(report, indent=2))
        return report
    with scene_lock(data_root / ".locks/preprocess.lock"):
        atomic_json(data_root / ("preprocess_" + manifest_name + ".json"), {**report, "complete": False})
        if errors:
            raise ValueError("Dataset is incomplete; inspect preprocessing report")
        for (category, side), valid in groups.items():
            directory = cube_directory(data_root, category, side)
            inputs = {"rows": valid, "source_manifest_sha256": file_hash(manifest), "category": category,
                      "grid_resolution": side, "bound": BOUNDS[category], "representation": REPRESENTATION,
                      "variance_estimator": "population-welford-float64", "std_floor": std_floor}
            identity = identity_hash(inputs)
            if (directory / "metadata.json").exists():
                _, _, metadata = load_dataset(directory)
                if metadata["identity"] != identity:
                    raise ValueError("Finalized dataset identity changed; choose a new output root")
                continue
            cubes = (torch.load(directory / row["cube_path"], map_location="cpu", weights_only=True) for row in valid)
            mean, variance, count = streaming_moments(cubes)
            statistics = {"mean": mean, "variance": variance, "std_raw": variance.sqrt(),
                          "std": variance.sqrt().clamp_min(std_floor), "count": count, "identity": identity,
                          **{key: inputs[key] for key in ("category", "grid_resolution", "bound", "representation",
                                                         "variance_estimator", "std_floor")}}
            atomic_torch_save(directory / "statistics.pt", statistics)
            write_manifest(directory / "manifest.csv", valid)
            atomic_json(directory / "metadata.json", {"complete": True, "identity": identity,
                        **{key: inputs[key] for key in ("category", "grid_resolution", "bound", "representation")},
                        "source_manifest_sha256": file_hash(manifest), "manifest_sha256": file_hash(directory / "manifest.csv"),
                        "statistics_sha256": file_hash(directory / "statistics.pt"), "count": count})
            (directory / "config.gin").write_text(gin.operative_config_str())
        atomic_json(data_root / ("preprocess_" + manifest_name + ".json"), report)
    return report
