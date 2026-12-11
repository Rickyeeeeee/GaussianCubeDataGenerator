"""Small deterministic physical scenes shared by the two validation processes."""

import torch
import torch.nn.functional as F


def look_at(position, target=(0.0, 0.0, 0.0)):
    position = torch.tensor(position, dtype=torch.float32)
    forward = F.normalize(torch.tensor(target) - position, dim=0)
    right = F.normalize(torch.linalg.cross(forward, position.new_tensor([0, 0, 1])), dim=0)
    down = torch.linalg.cross(forward, right)
    matrix = torch.eye(4)
    matrix[:3, :3] = torch.stack([right, down, forward], dim=1)
    matrix[:3, 3] = position
    return matrix


def rendering_fixtures():
    # Deliberately asymmetric geometry, scales, rotations, and SH coefficients.
    values = {"means": torch.tensor([[-0.21, 0.04, 0.12], [0.17, -0.08, 0.03], [0.03, 0.16, -0.15]]),
              "features_dc": torch.tensor([[0.8, -0.6, -0.4], [-0.5, 0.9, -0.2], [-0.3, -0.4, 0.7]]),
              "opacities": torch.tensor([[0.35], [0.45], [0.3]]),
              "scales": torch.tensor([[0.075, 0.04, 0.025], [0.035, 0.07, 0.045], [0.055, 0.03, 0.08]]),
              "quats": F.normalize(torch.tensor([[0.9, 0.2, -0.1, 0.3], [-0.8, 0.3, 0.2, -0.1],
                                                  [0.7, -0.2, 0.4, 0.1]]), dim=-1)}
    poses = torch.stack([look_at((1.2, -1.5, 0.8)), look_at((-1.3, -1.1, 0.65)), look_at((0.6, 1.5, 1.1))])
    result = []
    for name, width, height in (("smooth_square", 64, 64), ("smooth_rectangular", 96, 64), ("overlap", 64, 64)):
        gaussians = {key: value.clone() for key, value in values.items()}
        if name == "overlap":
            gaussians["means"] *= 0.12
        intrinsics = torch.tensor([[65.0, 0, width / 2], [0, 65.0, height / 2], [0, 0, 1]])
        cameras = {"camera_to_worlds": poses.clone(), "Ks": intrinsics.expand(3, -1, -1).clone(),
                   "width": width, "height": height}
        result.append({"name": name, "kind": "smooth", "gaussians": gaussians, "cameras": cameras})
    zero_quat = {key: value.clone() for key, value in values.items()}
    zero_quat["quats"].zero_()
    result.append({"name": "zero_quaternion", "kind": "smooth", "gaussians": zero_quat,
                   "cameras": result[0]["cameras"]})
    for name, depth in (("culled", 0.1), ("near_boundary", 0.2), ("visible_boundary", 0.201)):
        gaussians = {key: value[:1].clone() for key, value in values.items()}
        gaussians["means"] = torch.tensor([[0.0, 0.0, depth]])
        gaussians["scales"] *= 0.05
        cameras = {"camera_to_worlds": torch.eye(4).unsqueeze(0),
                   "Ks": torch.tensor([[[65.0, 0, 32], [0, 65.0, 32], [0, 0, 1]]]), "width": 64, "height": 64}
        result.append({"name": name, "kind": "boundary", "gaussians": gaussians, "cameras": cameras})
    return result


def weighted_image_loss(rgb):
    """An asymmetric spatial/color loss exercises all physical parameter groups."""
    height, width = rgb.shape[1:3]
    x = torch.linspace(0.2, 1.0, width, device=rgb.device, dtype=rgb.dtype)
    y = torch.linspace(0.3, 1.1, height, device=rgb.device, dtype=rgb.dtype)
    weights = y[:, None, None] * x[None, :, None] * rgb.new_tensor([0.7, 1.1, 1.4])
    return (rgb.square() * weights).mean()
