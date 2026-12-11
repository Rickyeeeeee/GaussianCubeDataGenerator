"""Differentiable SH-degree-zero gsplat rendering in an explicit camera frame."""

import math

import gin
import torch
import torch.nn.functional as F


@gin.configurable
def render_gaussians(activated_gaussians, cameras, background=(1.0, 1.0, 1.0), near_plane=0.2, far_plane=1e10,
                     eps2d=0.3, packed=True, tile_size=16, reference_tile_support=True):
    from gsplat import rasterization

    values = activated_gaussians
    means = values["means"]
    if means.dtype != torch.float32 or means.device.type != "cuda":
        raise ValueError("gsplat rendering requires CUDA float32 Gaussian tensors")
    if any(value.dtype != means.dtype or value.device != means.device for value in values.values()):
        raise ValueError("Gaussian attributes must share dtype and device")
    c2w = cameras["camera_to_worlds"].to(means)
    intrinsics = cameras["Ks"].to(means)
    # Graphdeco's rotation polynomial maps q=0 to identity; gsplat divides by its norm.
    quats = F.normalize(values["quats"], dim=-1, eps=1e-12)
    identity = torch.zeros_like(quats)
    identity[:, 0] = 1
    quats = torch.where((values["quats"] == 0).all(dim=-1, keepdim=True), identity, quats)
    if reference_tile_support:
        if not packed or tile_size != 16:
            raise ValueError("Reference tile support requires packed=True and tile_size=16")
        rgb, alpha, info = _render_reference_tiles(values, quats, c2w, intrinsics, cameras["width"], cameras["height"],
                                                  near_plane, far_plane, eps2d, tile_size)
    else:
        rgb, alpha, info = rasterization(means=means, quats=quats,
                                         scales=values["scales"], opacities=values["opacities"].squeeze(-1),
                                         colors=values["features_dc"].unsqueeze(1), viewmats=torch.linalg.inv(c2w),
                                         Ks=intrinsics, width=cameras["width"], height=cameras["height"],
                                         near_plane=near_plane, far_plane=far_plane, eps2d=eps2d, sh_degree=0,
                                         packed=packed, tile_size=tile_size, render_mode="RGB", rasterize_mode="classic",
                                         radius_clip=0.0, sparse_grad=False, absgrad=False, camera_model="pinhole")
    bg = torch.as_tensor(background, device=rgb.device, dtype=rgb.dtype)
    if bg.shape != (3,):
        raise ValueError("Expected a shared RGB background with shape [3]")
    if torch.is_grad_enabled() and info["means2d"].requires_grad:
        info["means2d"].retain_grad()
    return {"rgb": rgb + bg * (1 - alpha), "alpha": alpha, "info": info}


def _render_reference_tiles(values, quats, c2w, intrinsics, width, height, near_plane, far_plane, eps2d, tile_size):
    """Use stock gsplat primitives with Graphdeco's conservative tile rectangles."""
    from gsplat import fully_fused_projection, isect_offset_encode, isect_tiles, rasterize_to_pixels

    # Graphdeco rejects z <= near; gsplat rejects z < near.
    near = torch.nextafter(torch.tensor(near_plane, dtype=torch.float32), torch.tensor(float("inf"))).item()
    batch_ids, camera_ids, gaussian_ids, projected_radii, means2d, depths, conics, _ = fully_fused_projection(
        values["means"], None, quats, values["scales"], torch.linalg.inv(c2w), intrinsics, width, height,
        eps2d=eps2d, near_plane=near, far_plane=far_plane, packed=True, camera_model="pinhole")
    # Recover blurred 2D covariance from its inverse; coverage is nondifferentiable.
    with torch.no_grad():
        a, b, c = conics.unbind(-1)
        determinant = (a * c - b.square()).reciprocal()
        mid = .5 * (a + c) * determinant
        eigenvalue = mid + (mid.square() - determinant).clamp_min(.1).sqrt()
        radius = (3 * eigenvalue.sqrt()).ceil()
        reference_center = means2d - .5
        limits = means2d.new_tensor([math.ceil(width / tile_size), math.ceil(height / tile_size)])
        tile_min = torch.minimum(((reference_center - radius[:, None]) / tile_size).trunc().clamp_min(0), limits)
        tile_max = torch.minimum(((reference_center + radius[:, None] + tile_size - 1) / tile_size).trunc().clamp_min(0), limits)
        # Virtual centers/radii encode those integer bounds for gsplat's tile sorter.
        tile_centers = (tile_min + tile_max) * (tile_size / 2)
        tile_radii = ((tile_max - tile_min) * (tile_size / 2)).to(torch.int32)
    tile_width, tile_height = math.ceil(width / tile_size), math.ceil(height / tile_size)
    tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(tile_centers, tile_radii, depths, tile_size, tile_width, tile_height,
                                                        packed=True, n_images=len(c2w), image_ids=camera_ids, gaussian_ids=gaussian_ids)
    offsets = isect_offset_encode(isect_ids, len(c2w), tile_width, tile_height)
    colors = (values["features_dc"][gaussian_ids] * 0.28209479177387814 + .5).clamp_min(0)
    opacities = values["opacities"][gaussian_ids, 0]
    rgb, alpha = rasterize_to_pixels(means2d, conics, colors, opacities, width, height, tile_size, offsets, flatten_ids, packed=True)
    info = {"means2d": means2d, "radii": radius[:, None].expand(-1, 2).to(torch.int32), "depths": depths,
            "conics": conics, "batch_ids": batch_ids, "camera_ids": camera_ids, "gaussian_ids": gaussian_ids,
            "tiles_per_gauss": tiles_per_gauss, "isect_ids": isect_ids, "flatten_ids": flatten_ids,
            "isect_offsets": offsets, "tile_width": tile_width, "tile_height": tile_height,
            "width": width, "height": height, "tile_size": tile_size, "n_batches": 1, "n_cameras": len(c2w),
            "projected_radii": projected_radii}
    return rgb, alpha, info
