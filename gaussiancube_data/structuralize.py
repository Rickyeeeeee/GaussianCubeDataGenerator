# Adapted from GaussianCube Construction. See docs/licenses/gaussian-splatting-LICENSE.md.
"""Reference segmented assignment and activated cube export."""

import argparse
import json
import resource
import time
from pathlib import Path

import gin
import numpy as np
import torch
import torch.nn.functional as F

from gaussiancube_data.config import environment_provenance
from gaussiancube_data.gaussian_cube import validate_gaussians
from gaussiancube_data.generation import atomic_json, file_hash, identity_hash, scene_lock
from gaussiancube_data.gs_io import load_activated_cube, load_gsplat_checkpoint


BOUNDS = {"car": .45, "chair": .35}
REPRESENTATION = "gaussiancube-activated-sh0-v1"
ASSIGNMENT = "lexsort-four-segment-rounded-lapjv-v1"


def atomic_torch_save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def fit_directory(data_root, row, side):
    resolution = 128 if side == 16 else 512
    return Path(data_root) / "fits" / row["category"] / ("n%d" % side) / str(resolution) / row["scene_id"].split("/")[1]


def cube_directory(data_root, category, side):
    return Path(data_root) / "cubes" / category / ("n%d" % side)


def pad_gaussians(raw, count, bound):
    validate_gaussians(raw, raw=True)
    size = len(raw["means"])
    if size > count:
        raise ValueError("Fit exceeds the Gaussian budget")
    if size == count:
        return {key: value.cpu().float().clone() for key, value in raw.items()}
    amount = count - size
    tiny = torch.full((amount, 1), 1e-6)
    padding = {"means": torch.full((amount, 3), bound), "features_dc": torch.zeros(amount, 3),
               "opacities": torch.log(tiny / (1 - tiny)), "scales": tiny.log().repeat(1, 3),
               "quats": F.normalize(torch.ones(amount, 4), dim=-1)}
    return {key: torch.cat([value.cpu().float(), padding[key]]) for key, value in raw.items()}


def assign_gaussians(raw, side, bound):
    """Return physical float32 cube and slot-to-padded-input permutation."""
    from lapjv import lapjv
    import ot

    if side not in (16, 32):
        raise ValueError("Grid side must be 16 or 32")
    padded = pad_gaussians(raw, side ** 3, bound)
    xyz = padded["means"].numpy()
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))
    xyz = xyz[order]
    axis = np.linspace(-bound, bound, side)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    # Preserve the reference strides too: rounding tied costs depends on reduction order.
    grid = np.vstack((x.ravel(), y.ravel(), z.ravel())).T
    size = side ** 3 // 4
    assignment = np.empty(side ** 3, dtype=np.int64)
    # Sequential segments bound peak memory without changing the assignment problem.
    for start in range(0, side ** 3, size):
        cost = ot.dist(xyz[start:start + size], grid[start:start + size], metric="sqeuclidean")
        integer_cost = np.rint(cost * 1000).astype(np.int64)
        del cost
        _, columns_to_rows, _ = lapjv(integer_cost)
        assignment[start:start + size] = columns_to_rows + start
    mapping = torch.from_numpy(order[assignment].copy())
    offsets = torch.from_numpy(xyz[assignment] - grid)
    volume = torch.cat([offsets, padded["features_dc"][mapping], padded["opacities"][mapping],
                        padded["scales"][mapping], padded["quats"][mapping]], dim=-1)
    # The released structuralizer promotes offsets/attributes to float64 before activation.
    volume[:, 6:7] = volume[:, 6:7].sigmoid()
    volume[:, 7:10] = volume[:, 7:10].exp()
    volume[:, 10:14] = F.normalize(volume[:, 10:14], dim=-1)
    return volume.reshape(side, side, side, 14).float(), mapping


def validate_cube(directory, object_id, category, side, expected_fit=None):
    directory = Path(directory)
    metadata = json.loads((directory / (object_id + ".json")).read_text())
    if metadata["identity"] != identity_hash(metadata["inputs"]):
        raise ValueError("Cube metadata identity mismatch")
    if not metadata.get("complete") or metadata["representation"] != REPRESENTATION:
        raise ValueError("Incomplete or unsupported cube")
    if (metadata["category"], metadata["grid_resolution"], metadata["bound"]) != (category, side, BOUNDS[category]):
        raise ValueError("Cube category/grid/bound mismatch")
    if metadata["scene_id"] != ("02958343" if category == "car" else "03001627") + "/" + object_id:
        raise ValueError("Cube object identity mismatch")
    if expected_fit is not None and metadata["source_fit_sha256"] != expected_fit:
        raise ValueError("Cube belongs to a different fit")
    for suffix, key in ((".pt", "cube_sha256"), (".assignment.pt", "assignment_sha256")):
        if file_hash(directory / (object_id + suffix)) != metadata[key]:
            raise ValueError("Cube artifact checksum mismatch")
    cube = load_activated_cube(directory / (object_id + ".pt"), side, BOUNDS[category])
    if (cube[..., 6] < 0).any() or (cube[..., 6] > 1).any() or (cube[..., 7:10] <= 0).any():
        raise ValueError("Invalid physical cube attributes")
    norms = cube[..., 10:14].norm(dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-6, rtol=1e-6):
        raise ValueError("Invalid cube quaternions")
    mapping = torch.load(directory / (object_id + ".assignment.pt"), map_location="cpu", weights_only=True)
    if mapping.dtype != torch.int64 or mapping.shape != (side ** 3,) or not torch.equal(mapping.sort().values, torch.arange(side ** 3)):
        raise ValueError("Assignment is not a bijection")
    return cube, metadata


@gin.configurable
def structuralize(data_root, row, side):
    if row["category"] not in BOUNDS or side not in (16, 32):
        raise ValueError("Unsupported category/grid")
    started = time.monotonic()
    fit = fit_directory(data_root, row, side)
    fit_meta = json.loads((fit / "metadata.json").read_text())
    config = fit_meta["inputs"]["config"]
    expected_iterations = 15000 if side == 16 else 30000
    if not fit_meta.get("complete") or config["grid_resolution"] != side or fit_meta["iteration"] != expected_iterations:
        raise ValueError("Only complete fits at the requested budget may be structuralized")
    digest = file_hash(fit / "splats.pt")
    if digest != fit_meta["splats_sha256"]:
        raise ValueError("Source fit checksum mismatch")
    directory = cube_directory(data_root, row["category"], side) / "objects"
    object_id = row["scene_id"].split("/")[1]
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {"source_fit_sha256": digest, "source_fit_identity": fit_meta["identity"], "side": side,
              "bound": BOUNDS[row["category"]], "assignment": ASSIGNMENT, "representation": REPRESENTATION,
              "implementation_sha256": file_hash(__file__),
              "packages": {key: value for key, value in environment_provenance()["packages"].items()
                           if key in ("torch", "numpy", "POT", "lapjv")}}
    identity = identity_hash(inputs)
    with scene_lock(directory / (object_id + ".lock")):
        metadata_path = directory / (object_id + ".json")
        if metadata_path.exists():
            _, previous = validate_cube(directory, object_id, row["category"], side, digest)
            if previous["identity"] != identity:
                raise ValueError("Structuralization implementation/configuration changed; use a new output root")
            return previous
        raw = load_gsplat_checkpoint(fit / "splats.pt")
        if fit_meta["count"] != len(raw["means"]):
            raise ValueError("Fit count mismatch")
        cube, mapping = assign_gaussians(raw, side, BOUNDS[row["category"]])
        if not torch.isfinite(cube).all():
            raise ValueError("Activated cube contains nonfinite values")
        atomic_torch_save(directory / (object_id + ".pt"), cube)
        atomic_torch_save(directory / (object_id + ".assignment.pt"), mapping)
        metadata = {"complete": True, "identity": identity, "inputs": inputs, "scene_id": row["scene_id"],
                    "category": row["category"], "grid_resolution": side, "bound": BOUNDS[row["category"]],
                    "representation": REPRESENTATION, "assignment": ASSIGNMENT, "source_fit_sha256": digest,
                    "source_count": len(raw["means"]), "padding_count": side ** 3 - len(raw["means"]),
                    "cube_sha256": file_hash(directory / (object_id + ".pt")),
                    "assignment_sha256": file_hash(directory / (object_id + ".assignment.pt")),
                    "environment": environment_provenance(), "elapsed_seconds": time.monotonic() - started,
                    "peak_cpu_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        atomic_json(metadata_path, metadata)
        return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--category", required=True, choices=list(BOUNDS))
    parser.add_argument("--side", type=int, choices=(16, 32), required=True)
    args = parser.parse_args()
    structuralize(args.data_root, {"scene_id": args.scene_id, "category": args.category}, args.side)


if __name__ == "__main__":
    main()
