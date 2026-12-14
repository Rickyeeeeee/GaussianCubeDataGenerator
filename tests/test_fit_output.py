"""Fit artifact format, incomplete-run behavior, and PLY equivalence."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from gaussiancube_data.fit_gaussians import fit
from gaussiancube_data.fitting import initialize_gaussians
from gaussiancube_data.gs_io import load_gsplat_checkpoint, load_reference_ply


class Strategy:
    def __init__(self, config, extent):
        pass

    def initialize_state(self, params):
        pass

    def step_post_backward(self, params, optimizers, info, iteration, width, height):
        return {}


class FitOutputTests(unittest.TestCase):
    def test_completion_artifacts_restart_and_ply_roundtrip(self):
        config = SimpleNamespace(grid_resolution=16, image_resolution=128, iterations=2, initial_count=4,
                                 means_lr=.00016, means_lr_final=.0000016, features_lr=.0025,
                                 opacities_lr=.05, scales_lr=.005, quats_lr=.001, log_interval=100,
                                 eval_iterations=(2,))
        cameras = {'camera_to_worlds': torch.eye(4).repeat(6, 1, 1), 'Ks': torch.eye(3).repeat(6, 1, 1), 'width': 1, 'height': 1}
        images = torch.zeros(6, 1, 1, 3)
        metrics = {'views': [{'frame': i, 'psnr': 20., 'ssim': .9, 'lpips': .1} for i in range(5)],
                   'mean': {'psnr': 20., 'ssim': .9, 'lpips': .1}}
        with tempfile.TemporaryDirectory() as directory, \
                patch('gaussiancube_data.fit_gaussians.load_fitting_scene', return_value=(cameras, images, 1., {})), \
                patch('gaussiancube_data.fit_gaussians.torch.cuda.set_device'), \
                patch('gaussiancube_data.fit_gaussians.torch.cuda.reset_peak_memory_stats'), \
                patch('gaussiancube_data.fit_gaussians.torch.cuda.max_memory_allocated', return_value=42), \
                patch('gaussiancube_data.fit_gaussians.GaussianCubeStrategy', Strategy), \
                patch('gaussiancube_data.fit_gaussians.evaluate', return_value=metrics), \
                patch('gaussiancube_data.fit_gaussians.render_gaussians', side_effect=lambda params, camera: {'rgb': params['features_dc'][:1].reshape(1, 1, 1, 3), 'info': {}}):
            output = Path(directory) / 'gsplat/128/02958343/object'
            fit('scene', output, device='cpu', config=config, stop_after=1, cache_images_on_gpu=False, show_progress=False, compute_lpips=False)
            self.assertFalse(output.exists())
            fit('scene', output, device='cpu', config=config, cache_images_on_gpu=False, show_progress=False, compute_lpips=False)
            self.assertEqual({p.name for p in output.iterdir()}, {'ckpt.pt', 'point_cloud.ply', 'val.json'})
            checkpoint, ply = load_gsplat_checkpoint(output / 'ckpt.pt'), load_reference_ply(output / 'point_cloud.ply')
            for key in checkpoint:
                torch.testing.assert_close(checkpoint[key], ply[key])
            val = json.loads((output / 'val.json').read_text())
            self.assertEqual((val['num_GS'], val['iteration'], val['peak_gpu_memory_bytes']), (4, 2, 42))
            self.assertEqual((val['psnr'], val['ssim'], val['lpips']), (20., .9, .1))
            with patch('gaussiancube_data.fit_gaussians.load_fitting_scene', side_effect=AssertionError('loaded')):
                fit('missing', output, device='cpu', config=config)


if __name__ == '__main__':
    unittest.main()
