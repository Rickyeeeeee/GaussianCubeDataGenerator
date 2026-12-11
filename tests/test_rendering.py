"""CUDA integration checks; explicit skips do not establish renderer parity."""

import unittest

import torch

from gaussiancube_data.fixtures import rendering_fixtures, weighted_image_loss
from gaussiancube_data.gaussian_cube import activate_raw_gaussians, decode_activated_cube, encode_assigned_gaussians, make_grid
from gaussiancube_data.rendering import render_gaussians


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for gsplat integration checks")
class RenderingTests(unittest.TestCase):
    def setUp(self):
        self.fixture = rendering_fixtures()[0]
        self.cameras = {key: value.cuda() if torch.is_tensor(value) else value for key, value in self.fixture["cameras"].items()}
        self.values = {key: value.cuda().requires_grad_() for key, value in self.fixture["gaussians"].items()}

    def test_finite_gradients_background_and_camera_batch(self):
        result = render_gaussians(self.values, self.cameras)
        self.assertEqual(tuple(result["rgb"].shape), (3, 64, 64, 3))
        torch.testing.assert_close(result["rgb"][:, 0, 0], torch.ones(3, 3, device="cuda"))
        weighted_image_loss(result["rgb"]).backward()
        for value in self.values.values():
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(value.grad.norm().item(), 0)
        self.assertIsNotNone(result["info"]["means2d"].grad)
        for index in range(3):
            cameras = {key: value[index:index + 1] if torch.is_tensor(value) else value for key, value in self.cameras.items()}
            with torch.no_grad():
                single = render_gaussians(self.values, cameras)
            torch.testing.assert_close(single["rgb"][0], result["rgb"][index], rtol=1e-5, atol=1e-6)

    def test_raw_vs_cube_render_and_zero_decoder_values(self):
        grid = make_grid(2, .35, device="cuda")
        raw = {"means": grid * .5, "features_dc": torch.full((8, 3), .1, device="cuda"),
               "opacities": torch.full((8, 1), -.8, device="cuda"), "scales": torch.full((8, 3), -3., device="cuda"),
               "quats": torch.tensor([1., .2, -.1, .3], device="cuda").repeat(8, 1)}
        activated = activate_raw_gaussians(raw)
        cube = encode_assigned_gaussians(raw, 2, .35)
        decoded = decode_activated_cube(cube, 2, .35)
        torch.testing.assert_close(render_gaussians(activated, self.cameras)["rgb"],
                                   render_gaussians(decoded, self.cameras)["rgb"], rtol=1e-5, atol=1e-6)
        zeros = decode_activated_cube(torch.zeros_like(cube), 2, .35)
        result = render_gaussians(zeros, self.cameras)
        self.assertTrue(torch.isfinite(result["rgb"]).all())
        torch.testing.assert_close(result["rgb"], torch.ones_like(result["rgb"]))

    def test_zero_quaternion_has_reference_identity_covariance(self):
        self.values["quats"] = torch.zeros_like(self.values["quats"]).requires_grad_()
        zero = render_gaussians(self.values, self.cameras)
        weighted_image_loss(zero["rgb"]).backward()
        self.assertTrue(torch.isfinite(self.values["quats"].grad).all())
        self.values["quats"] = torch.tensor([1., 0, 0, 0], device="cuda").repeat(3, 1)
        identity = render_gaussians(self.values, self.cameras)
        torch.testing.assert_close(zero["rgb"], identity["rgb"], rtol=1e-5, atol=1e-6)

    def test_sh_dc_interpretation(self):
        # DC zero means RGB 0.5, so compositing over white has a closed form.
        self.values["features_dc"] = torch.zeros_like(self.values["features_dc"])
        result = render_gaussians(self.values, self.cameras)
        torch.testing.assert_close(result["rgb"], (1 - .5 * result["alpha"]).expand_as(result["rgb"]), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
