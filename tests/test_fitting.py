"""Schedule, topology, optimizer-state, and deterministic fitting contracts."""

import copy
import math
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np

from gaussiancube_data.fitting import CameraCycle, FitConfig, build_optimizers, initialize_gaussians, nearest_neighbor_scales, position_lr, cache_fitting_data, fitting_target, fitting_loss
from gaussiancube_data.gaussian_cube_strategy import GaussianCubeStrategy


class FittingTests(unittest.TestCase):
    def test_uint8_cache_preserves_targets_gradients_cameras_and_rng(self):
        pixels = np.arange(256, dtype=np.uint8).reshape(1, 1, 256, 1).repeat(3, axis=-1)
        images = torch.from_numpy(pixels.astype(np.float32) / 255)
        cameras = {"camera_to_worlds": torch.eye(4)[None], "Ks": torch.eye(3)[None], "width": 256, "height": 1}
        rng = torch.get_rng_state().clone()
        cached_cameras, cached = cache_fitting_data(cameras, images, "cpu")
        self.assertEqual(cached.dtype, torch.uint8)
        torch.testing.assert_close(cached, torch.from_numpy(pixels), rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        for key in ("camera_to_worlds", "Ks"):
            torch.testing.assert_close(cached_cameras[key], cameras[key], rtol=0, atol=0)
        target = fitting_target(cached, 0, "cpu")
        torch.testing.assert_close(target, images, rtol=0, atol=1e-7)
        prediction = torch.full_like(images, .3, requires_grad=True)
        a = fitting_loss(prediction, images)
        gradient_a, = torch.autograd.grad(a, prediction)
        b = fitting_loss(prediction, target)
        gradient_b, = torch.autograd.grad(b, prediction)
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(gradient_a, gradient_b, atol=1e-7, rtol=1e-6)

    def test_existing_fit_is_skipped_without_loading_inputs_or_cuda(self):
        from gaussiancube_data.fit_gaussians import fit
        with tempfile.TemporaryDirectory() as directory:
            [(Path(directory) / name).touch() for name in ("ckpt.pt", "point_cloud.ply", "val.json")]
            with patch("gaussiancube_data.fit_gaussians.load_fitting_scene", side_effect=AssertionError("loaded scene")), \
                    patch("torch.cuda.set_device", side_effect=AssertionError("used CUDA")):
                self.assertIsNone(fit("/missing/scene", directory))

    def test_paired_schedules(self):
        small, large = FitConfig(), FitConfig(grid_resolution=32)
        self.assertEqual((small.image_resolution, small.iterations, small.cap), (128, 15000, 4096))
        self.assertEqual((large.image_resolution, large.iterations, large.cap), (512, 30000, 32768))
        for config, first, last in ((small, 275, 7475), (large, 550, 14950)):
            events = [step for step in range(1, config.iterations + 1)
                      if config.densify_start < step < config.densify_stop and step % config.densify_interval == 0]
            self.assertEqual((events[0], events[-1], len(events)), (first, last, 289))
            self.assertAlmostEqual(position_lr(config.iterations, config, 2), 3.2e-6)
            self.assertAlmostEqual(position_lr(0, config, 2), 3.2e-4)
        with self.assertRaises(ValueError):
            FitConfig(grid_resolution=16, image_resolution=512)
        with self.assertRaises(ValueError):
            FitConfig(grid_resolution=16, iterations=30000)

    def test_exact_three_neighbor_initialization(self):
        points = torch.tensor([[0., 0, 0], [1., 0, 0], [0, 2., 0], [0, 0, 3.], [2., 2., 2.]])
        squared = torch.cdist(points, points).square()
        squared.fill_diagonal_(float("inf"))
        expected = squared.topk(3, largest=False).values.mean(-1).clamp_min(1e-7).sqrt().log()
        torch.testing.assert_close(nearest_neighbor_scales(points)[:, 0], expected)
        a, b = initialize_gaussians(8, 42, "cpu"), initialize_gaussians(8, 42, "cpu")
        for key in a:
            torch.testing.assert_close(a[key], b[key])
        self.assertTrue(((a["means"] >= -.45) & (a["means"] <= .45)).all())

    def test_camera_cycle_resume(self):
        cycle = CameraCycle(range(5, 150), 42)
        first = [cycle.next() for _ in range(145)]
        self.assertEqual(sorted(first), list(range(5, 150)))
        for _ in range(13):
            cycle.next()
        restored = CameraCycle(range(5, 150), 0)
        restored.load_state_dict(cycle.state_dict())
        self.assertEqual([cycle.next() for _ in range(300)], [restored.next() for _ in range(300)])

    def test_reference_global_topk_before_mask(self):
        config = SimpleNamespace(cap=8, gradient_threshold=.0002, reset_interval=3000)
        strategy = GaussianCubeStrategy(config, 2)
        gradients = torch.tensor([.3, .4, .5, .8, .9, 1.])[:, None]
        small_mask = torch.tensor([True, True, True, False, False, False])
        self.assertFalse(strategy.limit_candidates(gradients, small_mask, 6).any())

    def test_topology_moments_and_empty_gradient_drop(self):
        config = FitConfig(initial_count=6)
        config.cap = 8
        params = initialize_gaussians(6, 42, "cpu")
        params["scales"].data[:] = math.log(.01)
        optimizers = build_optimizers(params, config, 2)
        for value in params.values():
            value.grad = torch.ones_like(value)
        for optimizer in optimizers.values():
            optimizer.step()
        strategy = GaussianCubeStrategy(config, 2)
        strategy.initialize_state(params)
        strategy.grad_sum[:, 0] = torch.tensor([.9, .8, .7, .6, .5, .4])
        strategy.denom.fill_(1)
        old_moment = optimizers["means"].state[params["means"]]["exp_avg"].clone()
        event = strategy.densify(params, optimizers, 550)
        self.assertEqual((event["operation"], event["selected"], event["count"]), ("clone", 2, 8))
        moment = optimizers["means"].state[params["means"]]["exp_avg"]
        torch.testing.assert_close(moment[:6], old_moment)
        self.assertEqual(moment[6:].count_nonzero().item(), 0)
        self.assertTrue(all(value.grad is None for value in params.values()))
        self.assertEqual(strategy.grad_sum.count_nonzero().item(), 0)
        event = strategy.densify(params, optimizers, 600)
        self.assertEqual(event["selected"], 0)
        self.assertTrue(all(value.grad is None for value in params.values()))
        strategy.reset_opacity(params, optimizers)
        self.assertTrue((params["opacities"].sigmoid() <= .01000001).all())
        self.assertEqual(optimizers["opacities"].state[params["opacities"]]["exp_avg"].count_nonzero().item(), 0)

    def test_split_child_order_and_cap(self):
        config = FitConfig(initial_count=6)
        config.cap = 8
        params = initialize_gaussians(6, 1, "cpu")
        params["scales"].data.fill_(math.log(.08))
        parents = {key: value.detach().clone() for key, value in params.items()}
        optimizers = build_optimizers(params, config, 2)
        strategy = GaussianCubeStrategy(config, 2)
        strategy.initialize_state(params)
        strategy.alternation = 1
        strategy.grad_sum[:, 0] = torch.tensor([.9, .8, .7, .6, .5, .4])
        strategy.denom.fill_(1)
        noise = torch.zeros(4, 3)
        event = strategy.densify(params, optimizers, 600, split_samples=noise)
        self.assertEqual((event["operation"], event["selected"], event["count"]), ("split", 2, 8))
        torch.testing.assert_close(params["means"][:4], parents["means"][2:])
        torch.testing.assert_close(params["means"][4:], parents["means"][:2].repeat(2, 1))
        torch.testing.assert_close(params["scales"][4:].exp(), torch.full((4, 3), .05))

    def test_projection_gradient_units_at_both_resolutions(self):
        config = FitConfig(initial_count=4)
        params = initialize_gaussians(4, 2, "cpu")
        for side in (128, 512):
            strategy = GaussianCubeStrategy(config, 2)
            strategy.initialize_state(params)
            projected = torch.zeros(2, 2, requires_grad=True)
            projected.grad = torch.tensor([[3., 4.], [0., 2.]])
            strategy.accumulate({"means2d": projected, "gaussian_ids": torch.tensor([1, 3]),
                                 "radii": torch.tensor([[2, 3], [4, 1]])}, side, side)
            self.assertEqual(strategy.grad_sum[1].item(), 5 * side / 2)
            self.assertEqual(strategy.grad_sum[3].item(), side)
            self.assertEqual(strategy.max_radii.tolist(), [0., 3., 0., 4.])


if __name__ == "__main__":
    unittest.main()
