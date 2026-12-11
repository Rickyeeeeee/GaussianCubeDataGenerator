"""Explicit-path CPU readers for raw fits and activated GaussianCubes."""

from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

from gaussiancube_data.gaussian_cube import validate_gaussians


def load_gsplat_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("splats"), dict):
        raise ValueError("Expected a gsplat checkpoint containing a splats dictionary")
    splats = checkpoint["splats"]
    names = {"means": "means", "features_dc": "sh0", "opacities": "opacities", "scales": "scales", "quats": "quats"}
    missing = set(names.values()) - set(splats)
    if missing:
        raise ValueError("Missing checkpoint fields: " + ", ".join(sorted(missing)))
    if any(not torch.is_tensor(splats[name]) for name in names.values()):
        raise ValueError("Gaussian checkpoint attributes must be tensors")
    if "shN" in splats and (not torch.is_tensor(splats["shN"]) or splats["shN"].numel()):
        raise ValueError("Only SH degree zero is supported")
    values = {key: splats[name].detach().float().cpu().clone() for key, name in names.items()}
    if values["features_dc"].ndim == 3 and values["features_dc"].shape[1] == 1:
        values["features_dc"] = values["features_dc"].squeeze(1)
    if values["opacities"].ndim == 1:
        values["opacities"] = values["opacities"].unsqueeze(-1)
    validate_gaussians(values, raw=True)
    return values


def load_reference_ply(path):
    vertex = PlyData.read(str(path))["vertex"]
    if any(name.startswith("f_rest_") for name in vertex.data.dtype.names):
        raise ValueError("Only SH degree zero PLY files are supported")
    fields = {"means": ["x", "y", "z"], "features_dc": ["f_dc_0", "f_dc_1", "f_dc_2"],
              "opacities": ["opacity"], "scales": ["scale_0", "scale_1", "scale_2"],
              "quats": ["rot_0", "rot_1", "rot_2", "rot_3"]}
    missing = set(sum(fields.values(), [])) - set(vertex.data.dtype.names)
    if missing:
        raise ValueError("Missing PLY fields: " + ", ".join(sorted(missing)))
    values = {key: torch.from_numpy(np.stack([vertex[name] for name in names], axis=-1).astype(np.float32))
              for key, names in fields.items()}
    validate_gaussians(values, raw=True)
    return values


def load_activated_cube(path, resolution, bound):
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("bound must be finite and positive")
    cube = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not torch.is_tensor(cube) or tuple(cube.shape) != (resolution, resolution, resolution, 14):
        raise ValueError("Expected an activated [N,N,N,14] tensor")
    cube = cube.detach().float().cpu().clone()
    if not torch.isfinite(cube).all():
        raise ValueError("Activated cube contains nonfinite values")
    return cube
