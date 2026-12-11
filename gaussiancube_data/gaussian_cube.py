"""GaussianCube's SH-degree-zero representation; no ordering or assignment."""

import math

import torch
import torch.nn.functional as F


CHANNELS = {"means": 3, "features_dc": 3, "opacities": 1, "scales": 3, "quats": 4}


def validate_gaussians(gaussians, raw=False):
    """Validate data at I/O boundaries without filtering or changing its order."""
    count = None
    for key, channels in CHANNELS.items():
        if key not in gaussians:
            raise ValueError("Missing Gaussian attribute: " + key)
        value = gaussians[key]
        if not torch.is_tensor(value) or value.ndim != 2 or value.shape[1] != channels:
            raise ValueError("Expected %s with shape [G, %d]" % (key, channels))
        if count is None:
            count = len(value)
        if count == 0 or len(value) != count or not torch.isfinite(value).all():
            raise ValueError("Empty, inconsistent, or nonfinite Gaussian attribute: " + key)
    if raw and (torch.linalg.vector_norm(gaussians["quats"], dim=-1) == 0).any():
        raise ValueError("Raw Gaussian quaternions must be nonzero")


def make_grid(resolution, bound, device="cpu", dtype=torch.float32):
    """Return [N³, 3] in ij order, with the z axis changing fastest."""
    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution < 2:
        raise ValueError("resolution must be an integer >= 2")
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("bound must be finite and positive")
    axis = torch.linspace(-bound, bound, resolution, device=device, dtype=dtype)
    return torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)


def activate_raw_gaussians(raw):
    """Activate once, preserving positions, coefficients, and quaternion signs."""
    return {"means": raw["means"].clone(), "features_dc": raw["features_dc"].clone(),
            "opacities": raw["opacities"].sigmoid(), "scales": raw["scales"].exp(),
            "quats": F.normalize(raw["quats"], dim=-1, eps=1e-12)}


def encode_assigned_gaussians(raw, resolution, bound):
    """Pack already-assigned raw Gaussians; this performs no OT or padding."""
    validate_gaussians(raw, raw=True)
    values = activate_raw_gaussians(raw)
    grid = make_grid(resolution, bound, raw["means"].device, raw["means"].dtype)
    if len(raw["means"]) != len(grid):
        raise ValueError("Encoding requires exactly resolution³ assigned Gaussians")
    values["means"] = values["means"] - grid
    return torch.cat([values[key] for key in CHANNELS], dim=-1).reshape(resolution, resolution, resolution, 14)


def decode_activated_cube(cube, resolution, bound):
    """Decode physical predictions exactly as the reference volume parser does."""
    if tuple(cube.shape) != (resolution, resolution, resolution, 14):
        raise ValueError("Expected an activated cube with shape [N, N, N, 14]")
    flat = cube.reshape(-1, 14)
    values = dict(zip(CHANNELS, torch.split(flat, list(CHANNELS.values()), dim=-1)))
    grid = make_grid(resolution, bound, cube.device, cube.dtype)
    return {"means": values["means"] + grid, "features_dc": values["features_dc"].clone(),
            "opacities": values["opacities"].clamp(0, 1), "scales": values["scales"].clamp(0, 1),
            "quats": F.normalize(values["quats"], dim=-1, eps=1e-12)}


def cube_to_model_input(cube):
    """Convert [N,N,N,14] or [B,N,N,N,14] to [B,14,N,N,N]."""
    if cube.ndim == 4:
        cube = cube.unsqueeze(0)
    if cube.ndim != 5 or cube.shape[-1] != 14 or len(set(cube.shape[1:4])) != 1:
        raise ValueError("Expected cubic channel-last data with 14 channels")
    return cube.permute(0, 4, 1, 2, 3).contiguous()


def model_input_to_cube(tensor):
    """Convert [B,14,N,N,N] to [B,N,N,N,14], retaining the batch axis."""
    if tensor.ndim != 5 or tensor.shape[1] != 14 or len(set(tensor.shape[2:])) != 1:
        raise ValueError("Expected [B,14,N,N,N]")
    return tensor.permute(0, 2, 3, 4, 1).contiguous()


def denormalize_cube(cube, mean, std):
    """Apply supplied per-voxel statistics without percentile clipping."""
    shape = cube.shape[-4:]
    if cube.ndim not in (4, 5) or shape[-1] != 14 or mean.shape != shape or std.shape != shape:
        raise ValueError("Statistics must match the channel-last cube shape")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Statistics must be finite with strictly positive standard deviations")
    return cube * std.to(cube) + mean.to(cube)
