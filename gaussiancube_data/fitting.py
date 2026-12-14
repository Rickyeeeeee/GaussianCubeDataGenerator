# Adapted from GaussianCube construction / Graphdeco 3D Gaussian Splatting.
# Copyright (C) 2023 Inria. See docs/licenses/gaussian-splatting-LICENSE.md.
"""GaussianCube fitting settings, initialization, loss, and resumable view cycles."""

import math
import random
from dataclasses import dataclass

import gin
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


@gin.configurable
@dataclass
class FitConfig:
    grid_resolution: int = 16
    image_resolution: int = None
    iterations: int = None
    initial_count: int = None
    means_lr: float = 1.6e-4
    means_lr_final: float = 1.6e-6
    features_lr: float = 2.5e-3
    opacities_lr: float = 5e-2
    scales_lr: float = 5e-3
    quats_lr: float = 1e-3
    gradient_threshold: float = 2e-4
    checkpoint_interval: int = 1000
    log_interval: int = 100

    def __post_init__(self):
        if self.grid_resolution not in (16, 32):
            raise ValueError("grid_resolution must be 16 or 32")
        small = self.grid_resolution == 16
        expected_resolution, expected_iterations = (128, 15000) if small else (512, 30000)
        if self.image_resolution is None:
            self.image_resolution = expected_resolution
        if self.iterations is None:
            self.iterations = expected_iterations
        if (self.image_resolution, self.iterations) != (expected_resolution, expected_iterations):
            raise ValueError("Required pairs: 16³ / 128px / 15K or 32³ / 512px / 30K; use stop_after for smoke runs")
        self.cap = self.grid_resolution ** 3
        self.initial_count = self.cap // 2 if self.initial_count is None else self.initial_count
        if not 4 <= self.initial_count <= self.cap:
            raise ValueError("initial_count must be between 4 and the Gaussian cap")
        scale = .5 if small else 1
        self.densify_start = int(500 * scale)
        self.densify_stop = int(15000 * scale)
        self.densify_interval = int(50 * scale)
        self.reset_interval = int(3000 * scale)
        self.eval_iterations = (int(7000 * scale), self.iterations)
        if min(self.checkpoint_interval, self.log_interval) < 1:
            raise ValueError("Checkpoint/log intervals must be positive")


def cache_fitting_data(cameras, images, device):
    """Pack already-quantized reference RGB as uint8; cache cameras alongside images."""
    images = (images * 255).round().to(torch.uint8)
    cameras = {key: value.to(device) if torch.is_tensor(value) else value for key, value in cameras.items()}
    return cameras, images.to(device)


def fitting_target(images, index, device):
    """Return the same float32 target from CPU float images or a uint8 GPU cache."""
    target = images[index:index + 1].to(device)
    return target.float() / 255 if target.dtype == torch.uint8 else target


def position_lr(iteration, config, extent):
    t = min(max(iteration / config.iterations, 0), 1)
    return extent * math.exp(math.log(config.means_lr) * (1 - t) + math.log(config.means_lr_final) * t)


def nearest_neighbor_scales(points):
    """Match distCUDA2: mean squared distance to three other points, then log(sqrt)."""
    cpu = points.detach().cpu().float()
    _, indices = cKDTree(cpu.numpy()).query(cpu.numpy(), k=4)
    neighbors = torch.from_numpy(indices[:, 1:].astype(np.int64))
    distance = (cpu[:, None, :] - cpu[neighbors]).square().sum(-1).mean(-1).clamp_min(1e-7)
    return distance.sqrt().log()[:, None].repeat(1, 3).to(points.device)


def initialize_gaussians(count, seed, device):
    rng = np.random.RandomState(seed)
    points = torch.from_numpy((rng.random_sample((count, 3)) * .9 - .45).astype(np.float32)).to(device)
    # The reference writes RGB to uint8 PLY and reads it before converting to SH.
    sh = rng.random_sample((count, 3)) / 255
    rgb = ((sh * 0.28209479177387814 + .5) * 255).astype(np.uint8).astype(np.float32) / 255
    values = {"means": points, "features_dc": torch.from_numpy((rgb - .5) / 0.28209479177387814).to(device),
              "opacities": torch.full((count, 1), math.log(.1 / .9), device=device),
              "scales": nearest_neighbor_scales(points), "quats": torch.zeros(count, 4, device=device)}
    values["quats"][:, 0] = 1
    return {key: torch.nn.Parameter(value) for key, value in values.items()}


def build_optimizers(params, config, extent):
    rates = {"means": position_lr(0, config, extent), "features_dc": config.features_lr,
             "opacities": config.opacities_lr, "scales": config.scales_lr, "quats": config.quats_lr}
    return {key: torch.optim.Adam([value], lr=rates[key], betas=(.9, .999), eps=1e-15, foreach=False)
            for key, value in params.items()}


def reference_ssim(image, target):
    """Graphdeco's zero-padded 11x11 SSIM; inputs are [B,3,H,W]."""
    kernel = torch.tensor([math.exp(-(x - 5) ** 2 / (2 * 1.5 ** 2)) for x in range(11)], dtype=torch.float32)
    kernel = kernel / kernel.sum()
    window = kernel[:, None].mm(kernel[None, :])[None, None].expand(3, 1, 11, 11).contiguous().to(image)
    mu_x = F.conv2d(image, window, padding=5, groups=3)
    mu_y = F.conv2d(target, window, padding=5, groups=3)
    var_x = F.conv2d(image.square(), window, padding=5, groups=3) - mu_x.square()
    var_y = F.conv2d(target.square(), window, padding=5, groups=3) - mu_y.square()
    covariance = F.conv2d(image * target, window, padding=5, groups=3) - mu_x * mu_y
    return (((2 * mu_x * mu_y + .01 ** 2) * (2 * covariance + .03 ** 2)) /
            ((mu_x.square() + mu_y.square() + .01 ** 2) * (var_x + var_y + .03 ** 2))).mean()


def fitting_loss(rgb, target):
    image, reference = rgb.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2)
    l1 = (image - reference).abs().mean()
    ssim = reference_ssim(image, reference)
    return .8 * l1 + .2 * (1 - ssim)


class CameraCycle:
    def __init__(self, indices, seed):
        self.indices = list(indices)
        self.rng = random.Random(seed)
        self.remaining = []

    def next(self):
        if not self.remaining:
            self.remaining = self.indices.copy()
        return self.remaining.pop(self.rng.randrange(len(self.remaining)))

    def state_dict(self):
        return {"remaining": self.remaining.copy(), "rng": self.rng.getstate()}

    def load_state_dict(self, state):
        self.remaining = state["remaining"].copy()
        self.rng.setstate(state["rng"])
