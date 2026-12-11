"""OpenCV camera-to-world matrices and GaussianCube transforms.json loading."""

import json
import math
from pathlib import Path

import torch
from PIL import Image


def opengl_to_opencv(camera_to_worlds):
    converted = camera_to_worlds.clone()
    converted[..., :3, 1:3] *= -1
    return converted


def validate_cameras(cameras):
    c2w, intrinsics = cameras["camera_to_worlds"], cameras["Ks"]
    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4) or intrinsics.shape != (len(c2w), 3, 3) or not len(c2w):
        raise ValueError("Expected camera_to_worlds [C,4,4] and Ks [C,3,3]")
    if not torch.isfinite(c2w).all() or not torch.isfinite(intrinsics).all():
        raise ValueError("Cameras must be finite")
    if (intrinsics[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("Camera focal lengths must be positive")
    for key in ("width", "height"):
        if not isinstance(cameras[key], int) or cameras[key] <= 0:
            raise ValueError("Image dimensions must be positive integers")
    expected = c2w.new_tensor([0, 0, 0, 1]).expand(len(c2w), -1)
    if not torch.allclose(c2w[:, 3], expected, atol=1e-6, rtol=0):
        raise ValueError("Invalid homogeneous camera transform")


def load_transforms(path):
    """Read ordered frames, deriving intrinsics from actual image dimensions."""
    path = Path(path)
    metadata = json.loads(path.read_text())
    poses, intrinsics, paths = [], [], []
    dimensions = None
    for frame in metadata["frames"]:
        image_path = path.parent / frame["file_path"]
        if not image_path.suffix:
            image_path = image_path.with_suffix(".png")
        with Image.open(image_path) as image:
            size = image.size
        if dimensions is not None and dimensions != size:
            raise ValueError("A camera batch must have common image dimensions")
        dimensions = size
        width, height = size
        angle_x = frame.get("camera_angle_x", metadata.get("camera_angle_x"))
        fx = frame.get("fl_x", metadata.get("fl_x"))
        if fx is None:
            if angle_x is None or not 0 < angle_x < math.pi:
                raise ValueError("Expected a valid camera_angle_x or fl_x")
            fx = width / (2 * math.tan(angle_x / 2))
        angle_y = frame.get("camera_angle_y", metadata.get("camera_angle_y"))
        fy = frame.get("fl_y", metadata.get("fl_y"))
        if fy is None:
            fy = height / (2 * math.tan(angle_y / 2)) if angle_y is not None else fx
        cx = frame.get("cx", metadata.get("cx", width / 2))
        cy = frame.get("cy", metadata.get("cy", height / 2))
        poses.append(frame["transform_matrix"])
        intrinsics.append([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        paths.append(str(image_path.resolve()))
    if not poses:
        raise ValueError("No camera frames")
    cameras = {"camera_to_worlds": opengl_to_opencv(torch.tensor(poses, dtype=torch.float32)),
               "Ks": torch.tensor(intrinsics, dtype=torch.float32), "width": width, "height": height}
    validate_cameras(cameras)
    return cameras, paths
