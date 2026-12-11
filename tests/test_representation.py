"""CPU contract tests that do not require gsplat or a CUDA extension."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import gin
import numpy as np
import torch
from PIL import Image
from plyfile import PlyData, PlyElement

from gaussiancube_data.cameras import load_transforms, opengl_to_opencv, validate_cameras
from gaussiancube_data.gaussian_cube import (CHANNELS, activate_raw_gaussians, cube_to_model_input, decode_activated_cube,
                                 denormalize_cube, encode_assigned_gaussians, make_grid, model_input_to_cube)
from gaussiancube_data.gs_io import load_activated_cube, load_gsplat_checkpoint, load_reference_ply


class RepresentationTests(unittest.TestCase):
    def test_grid_axes_and_endpoints(self):
        grid = make_grid(2, 0.35)
        torch.testing.assert_close(grid, torch.tensor([[-.35, -.35, -.35], [-.35, -.35, .35],
                                                       [-.35, .35, -.35], [-.35, .35, .35],
                                                       [.35, -.35, -.35], [.35, -.35, .35],
                                                       [.35, .35, -.35], [.35, .35, .35]]))
        for resolution, bound in ((1, .35), (16, 0), (32, float("nan"))):
            with self.assertRaises(ValueError):
                make_grid(resolution, bound)

    def test_four_experiment_roundtrips_and_no_mutation(self):
        for side in (16, 32):
            for bound in (.35, .45):
                with self.subTest(side=side, bound=bound):
                    count = side ** 3
                    raw = {"means": make_grid(side, bound) + torch.tensor([.03, -.02, .01]),
                           "features_dc": torch.tensor([.2, -.3, .7]).repeat(count, 1),
                           "opacities": torch.full((count, 1), -.7), "scales": torch.full((count, 3), -3.),
                           "quats": torch.tensor([-.8, .3, .2, -.1]).repeat(count, 1)}
                    original = {key: value.clone() for key, value in raw.items()}
                    cube = encode_assigned_gaussians(raw, side, bound)
                    torch.testing.assert_close(cube[..., :3], torch.tensor([.03, -.02, .01]).expand(side, side, side, -1))
                    torch.testing.assert_close(cube[0, 0, 0, 3:6], raw["features_dc"][0])
                    decoded = decode_activated_cube(cube, side, bound)
                    activated = activate_raw_gaussians(raw)
                    for key in CHANNELS:
                        torch.testing.assert_close(decoded[key], activated[key], rtol=1e-5, atol=1e-6)
                        torch.testing.assert_close(raw[key], original[key])
                    self.assertTrue((decoded["quats"][:, 0] < 0).all())
                    model = cube_to_model_input(cube)
                    self.assertEqual(tuple(model.shape), (1, 14, side, side, side))
                    torch.testing.assert_close(model_input_to_cube(model)[0], cube)
                    batch = torch.stack([cube, cube + 1])
                    torch.testing.assert_close(model_input_to_cube(cube_to_model_input(batch)), batch)

    def test_reference_decoder_clamps_without_extra_activations(self):
        cube = torch.zeros((2, 2, 2, 14))
        cube[..., 6] = 2
        cube[..., 7:10] = torch.tensor([-1., .25, 2.])
        decoded = decode_activated_cube(cube, 2, .35)
        self.assertEqual(decoded["opacities"].min().item(), 1)
        torch.testing.assert_close(decoded["scales"], torch.tensor([0., .25, 1.]).expand(8, -1))
        self.assertEqual(decoded["quats"].count_nonzero().item(), 0)
        self.assertEqual(cube[..., 7].min().item(), -1)

    def test_denormalization_and_bad_shapes(self):
        cube = torch.ones((2, 2, 2, 14))
        torch.testing.assert_close(denormalize_cube(cube, cube * 2, cube * 3), cube * 5)
        with self.assertRaises(ValueError):
            denormalize_cube(cube, cube, cube * 0)
        with self.assertRaises(ValueError):
            decode_activated_cube(cube, 16, .35)
        with self.assertRaises(ValueError):
            cube_to_model_input(torch.zeros(2, 3, 2, 14))
        with self.assertRaises(ValueError):
            model_input_to_cube(torch.zeros(14, 2, 2, 2))

    def test_no_automatic_padding_or_zero_raw_quaternion(self):
        raw = {key: torch.ones((3, width)) for key, width in CHANNELS.items()}
        with self.assertRaisesRegex(ValueError, "exactly"):
            encode_assigned_gaussians(raw, 2, .35)
        raw["quats"].zero_()
        with self.assertRaisesRegex(ValueError, "nonzero"):
            encode_assigned_gaussians(raw, 2, .35)


class IOTests(unittest.TestCase):
    def test_ply_checkpoint_equivalence_and_failures(self):
        fields = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
                  "rot_0", "rot_1", "rot_2", "rot_3"]
        array = np.zeros(3, dtype=[(name, "f4") for name in fields])
        for index, name in enumerate(fields):
            array[name] = np.arange(3) * .1 + index * .01
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            PlyData([PlyElement.describe(array, "vertex")]).write(root / "test.ply")
            ply = load_reference_ply(root / "test.ply")
            splats = {"means": ply["means"], "sh0": ply["features_dc"].unsqueeze(1), "shN": torch.empty(3, 0, 3),
                      "opacities": ply["opacities"].squeeze(1), "scales": ply["scales"], "quats": ply["quats"]}
            torch.save({"splats": splats}, root / "test.pt")
            checkpoint = load_gsplat_checkpoint(root / "test.pt")
            for key in CHANNELS:
                torch.testing.assert_close(checkpoint[key], ply[key])
                self.assertEqual(checkpoint[key].device.type, "cpu")
                self.assertEqual(checkpoint[key].dtype, torch.float32)
            splats["shN"] = torch.ones(3, 3, 3)
            torch.save({"splats": splats}, root / "test.pt")
            with self.assertRaisesRegex(ValueError, "SH degree zero"):
                load_gsplat_checkpoint(root / "test.pt")
            torch.save({}, root / "test.pt")
            with self.assertRaises(ValueError):
                load_gsplat_checkpoint(root / "test.pt")
            torch.save(torch.full((2, 2, 2, 14), float("nan")), root / "cube.pt")
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                load_activated_cube(root / "cube.pt", 2, .35)
            cube = torch.zeros((2, 2, 2, 14), dtype=torch.float64)
            torch.save(cube, root / "cube.pt")
            torch.testing.assert_close(load_activated_cube(root / "cube.pt", 2, .35), cube.float())
            with self.assertRaises(ValueError):
                load_activated_cube(root / "cube.pt", 16, .35)

    def test_transforms_nonsquare_order_and_no_mutation(self):
        pose = torch.eye(4)
        converted = opengl_to_opencv(pose)
        torch.testing.assert_close(pose, torch.eye(4))
        torch.testing.assert_close(converted.diag(), torch.tensor([1., -1., -1., 1.]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGBA", (80, 48), (20, 40, 60, 128)).save(root / "image.png")
            shifted = pose.clone()
            shifted[0, 3] = .4
            meta = {"camera_angle_x": math.pi / 2, "frames": [{"file_path": "image", "transform_matrix": shifted.tolist()},
                                                                          {"file_path": "image.png", "transform_matrix": pose.tolist()}]}
            (root / "transforms.json").write_text(json.dumps(meta))
            cameras, paths = load_transforms(root / "transforms.json")
            self.assertEqual((cameras["width"], cameras["height"]), (80, 48))
            torch.testing.assert_close(cameras["Ks"][0], torch.tensor([[40., 0, 40], [0, 40., 24], [0, 0, 1]]))
            self.assertAlmostEqual(cameras["camera_to_worlds"][0, 0, 3].item(), .4)
            self.assertEqual(len(paths), 2)
            validate_cameras(cameras)

    def test_unknown_gin_binding_rejected(self):
        from gaussiancube_data.rendering import render_gaussians
        gin.clear_config()
        with self.assertRaises(ValueError):
            gin.parse_config("render_gaussians.unknown_setting = True")
        gin.clear_config()


if __name__ == "__main__":
    unittest.main()
