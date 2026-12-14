"""CUDA fitting continuation, including camera order and topology-changing boundaries."""

import json
import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import gin
import torch

from gaussiancube_data.fit_gaussians import fit
from test_generation import fixture_scene
from gaussiancube_data.config import write_json
from gaussiancube_data.fixtures import look_at
from gaussiancube_data.generation import atomic_json, file_hash


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fitting continuation")
class FitResumeTests(unittest.TestCase):
    def test_checkpoint_branches_match_across_reset_and_densification(self):
        gin.clear_config()
        gin.bind_parameter("FitConfig.initial_count", 8)
        gin.bind_parameter("FitConfig.log_interval", 1000)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root / "scene"
            fixture_scene(scene, 128)
            metadata = json.loads((scene / "metadata.json").read_text())
            transforms = json.loads((scene / "transforms.json").read_text())
            transforms["fl_x"] = transforms["fl_y"] = 140.
            for frame in transforms["frames"]:
                pose = look_at((1.2, -1.5, .8))
                pose[:3, 1:3] *= -1
                frame["transform_matrix"] = pose.tolist()
            # Nonzero extent is computed from the same cameras used by both runs.
            transforms["frames"][149]["transform_matrix"][0][3] += .05
            atomic_json(scene / "transforms.json", transforms)
            metadata["file_hashes"]["transforms.json"] = file_hash(scene / "transforms.json")
            atomic_json(scene / "metadata.json", metadata)
            fit(str(scene), str(root / "continuous"), seed=4, stop_after=250, compute_lpips=False, cache_images_on_gpu=False, show_progress=False)
            shutil.copytree(root / "continuous", root / "resumed")
            fit(str(scene), str(root / "continuous"), seed=4, stop_after=276, compute_lpips=False, cache_images_on_gpu=False, show_progress=False)
            terminal = io.StringIO()
            with contextlib.redirect_stderr(terminal):
                fit(str(scene), str(root / "resumed"), seed=4, stop_after=276, compute_lpips=False, cache_images_on_gpu=True)
            self.assertIn("250/276", terminal.getvalue())
            self.assertIn("276/276", terminal.getvalue())
            a = torch.load(root / "continuous/resume.pt", map_location="cpu", weights_only=True)
            b = torch.load(root / "resumed/resume.pt", map_location="cpu", weights_only=True)
            self.assertEqual(a["iteration"], b["iteration"])
            self.assertEqual(a["cycle"], b["cycle"])
            torch.testing.assert_close(a["cuda_rng"], b["cuda_rng"], rtol=0, atol=0)
            self.assertEqual(a["strategy"]["alternation"], 1)
            self.assertEqual(b["strategy"]["alternation"], 1)
            # CUDA atomic reductions need numerical, rather than bitwise, equality.
            for key in a["params"]:
                torch.testing.assert_close(a["params"][key], b["params"][key], rtol=1e-5, atol=1e-6)
                for name in ("exp_avg", "exp_avg_sq", "step"):
                    state_a = a["optimizers"][key]["state"]
                    state_b = b["optimizers"][key]["state"]
                    torch.testing.assert_close(next(iter(state_a.values()))[name], next(iter(state_b.values()))[name], rtol=1e-5, atol=1e-6)
            self.assertFalse(json.loads((root / "resumed/metadata.json").read_text())["complete"])
            self.assertFalse((root / "resumed/splats.pt").exists())
            gin.bind_parameter("FitConfig.gradient_threshold", .001)
            with self.assertRaisesRegex(ValueError, "different input/configuration"):
                fit(str(scene), str(root / "resumed"), seed=4, stop_after=277, compute_lpips=False)
        gin.clear_config()


if __name__ == "__main__":
    unittest.main()
