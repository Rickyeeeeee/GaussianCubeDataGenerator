# Adapted from GaussianCube construction / Graphdeco 3D Gaussian Splatting.
# Copyright (C) 2023 Inria. See docs/licenses/gaussian-splatting-LICENSE.md.
"""Released GaussianCube densification, including parameter replacement semantics."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def replace_parameters(params, optimizers, values, indices):
    """Keep selected Adam moments, zero newborn moments, and drop current gradients."""
    for name, value in values.items():
        old = params[name]
        optimizer = optimizers[name]
        state = optimizer.state.pop(old, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                moments = state[key][indices.clamp_min(0)].clone()
                moments[indices < 0] = 0
                state[key] = moments
        new = torch.nn.Parameter(value)
        params[name] = new
        optimizer.param_groups[0]["params"] = [new]
        if state:
            optimizer.state[new] = state


def rotation_matrices(quats):
    w, x, y, z = F.normalize(quats, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
                        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
                        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)], dim=-1).reshape(-1, 3, 3)


class GaussianCubeStrategy:
    def __init__(self, config, extent):
        self.config = config
        self.extent = extent
        self.alternation = 0

    def initialize_state(self, params):
        count = len(params["means"])
        self.grad_sum = params["means"].new_zeros(count, 1)
        self.denom = self.grad_sum.clone()
        self.max_radii = params["means"].new_zeros(count)

    def state_dict(self):
        return {"grad_sum": self.grad_sum, "denom": self.denom, "max_radii": self.max_radii,
                "alternation": self.alternation}

    def load_state_dict(self, state, device):
        for key in ("grad_sum", "denom", "max_radii"):
            setattr(self, key, state[key].to(device))
        self.alternation = state["alternation"]

    @torch.no_grad()
    def accumulate(self, info, width, height):
        visible = info["radii"].amax(dim=-1) > 0
        if "tiles_per_gauss" in info:
            visible &= info["tiles_per_gauss"] > 0
        ids = info["gaussian_ids"][visible]
        if info["means2d"].grad is None:
            raise RuntimeError("Projected-position gradients were not retained")
        # Graphdeco returns gradients in normalized-screen units, gsplat in pixels.
        gradient = info["means2d"].grad[visible] * info["means2d"].new_tensor([width / 2, height / 2])
        self.grad_sum.index_add_(0, ids, gradient.norm(dim=-1, keepdim=True))
        self.denom.index_add_(0, ids, torch.ones_like(gradient[:, :1]))
        self.max_radii.scatter_reduce_(0, ids, info["radii"][visible].amax(dim=-1).to(self.max_radii), reduce="amax", include_self=True)

    def limit_candidates(self, gradients, mask, count):
        if count + int(mask.sum()) <= self.config.cap:
            return mask
        available = self.config.cap - count
        selected = torch.zeros_like(mask)
        selected[torch.topk(gradients.flatten().abs(), available).indices] = True
        return selected & mask

    @torch.no_grad()
    def densify(self, params, optimizers, iteration, split_samples=None):
        count, device = len(params["means"]), params["means"].device
        gradients = self.grad_sum / self.denom
        gradients[gradients.isnan()] = 0
        small = params["scales"].exp().amax(-1) <= .01 * self.extent
        mask = (gradients.flatten() >= self.config.gradient_threshold) & (small if self.alternation % 2 == 0 else ~small)
        mask = self.limit_candidates(gradients, mask, count)
        selected = mask.nonzero(as_tuple=False).flatten()
        source = torch.arange(count, device=device)
        operation = "clone" if self.alternation % 2 == 0 else "split"
        if operation == "clone":
            values = {key: torch.cat([value, value[selected]], dim=0) for key, value in params.items()}
            indices = torch.cat([source, source.new_full((len(selected),), -1)])
            replace_parameters(params, optimizers, values, indices)
        else:
            scales = params["scales"][selected].exp().repeat(2, 1)
            samples = torch.normal(torch.zeros_like(scales), scales) if split_samples is None else split_samples
            rotations = rotation_matrices(params["quats"][selected]).repeat(2, 1, 1)
            children = {key: value[selected].repeat(2, 1) for key, value in params.items()}
            children["means"] += torch.bmm(rotations, samples.unsqueeze(-1)).squeeze(-1)
            children["scales"] = (scales / 1.6).log()
            values = {key: torch.cat([value, children[key]], dim=0) for key, value in params.items()}
            indices = torch.cat([source, source.new_full((2 * len(selected),), -1)])
            replace_parameters(params, optimizers, values, indices)
            keep = torch.cat([~mask, torch.ones(2 * len(selected), device=device, dtype=torch.bool)])
            replace_parameters(params, optimizers, {key: value[keep] for key, value in params.items()}, keep.nonzero().flatten())
        # The released postfix resets radii before pruning, even for empty selections.
        self.initialize_state(params)
        prune = params["opacities"].sigmoid().flatten() < .005
        if iteration > self.config.reset_interval:
            prune |= (self.max_radii > 20) | (params["scales"].exp().amax(-1) > .1 * self.extent)
        if prune.all():
            raise RuntimeError("Densification pruned every Gaussian")
        keep = (~prune).nonzero(as_tuple=False).flatten()
        replace_parameters(params, optimizers, {key: value[keep] for key, value in params.items()}, keep)
        self.grad_sum, self.denom, self.max_radii = self.grad_sum[keep], self.denom[keep], self.max_radii[keep]
        self.alternation += 1
        if len(params["means"]) > self.config.cap:
            raise RuntimeError("Gaussian cap exceeded")
        return {"operation": operation, "selected": len(selected), "pruned": int(prune.sum()), "count": len(keep)}

    @torch.no_grad()
    def reset_opacity(self, params, optimizers):
        value = params["opacities"].sigmoid().clamp_max(.01).logit()
        indices = torch.full((len(value),), -1, dtype=torch.long, device=value.device)
        replace_parameters(params, optimizers, {"opacities": value}, indices)

    def step_post_backward(self, params, optimizers, info, iteration, width, height):
        config, event = self.config, {}
        if iteration < config.densify_stop:
            self.accumulate(info, width, height)
            if iteration > config.densify_start and iteration % config.densify_interval == 0:
                event.update(self.densify(params, optimizers, iteration))
            if iteration == config.densify_start or iteration % config.reset_interval == 0:
                self.reset_opacity(params, optimizers)
                event["opacity_reset"] = True
        return event
