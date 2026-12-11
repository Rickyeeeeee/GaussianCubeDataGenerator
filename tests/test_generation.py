"""Manifest safety, alpha-aware downsampling, and paired command generation."""

import csv
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gaussiancube_data.generate_pilot import PilotWorkers, scene_commands
from gaussiancube_data.cameras import load_transforms
from gaussiancube_data.generation import (atomic_json, downsample_scene, file_hash, load_fitting_scene, material_dependencies,
                              prepare_manifest, read_manifest, stable_seed, validate_scene)


def fixture_scene(root, resolution=512):
    root.mkdir(parents=True, exist_ok=True)
    frames = []
    image = Image.new("RGBA", (resolution, resolution), (255, 0, 0, 128))
    image.save(root / "image.png")
    for index in range(150):
        pose = torch.eye(4)
        pose[0, 3] = index / 150
        pose[1, 3] = 1.2
        frames.append({"file_path": "image.png", "transform_matrix": pose.tolist()})
    transforms = {"fl_x": 560., "fl_y": 560., "cx": resolution / 2, "cy": resolution / 2, "frames": frames}
    atomic_json(root / "transforms.json", transforms)
    metadata = {"complete": True, "resolution": resolution, "identity": "fixture",
                "file_hashes": {"image.png": file_hash(root / "image.png"), "transforms.json": file_hash(root / "transforms.json")}}
    atomic_json(root / "metadata.json", metadata)
    return metadata


class GenerationTests(unittest.TestCase):
    def test_resize_intrinsics_and_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture_scene(root / "native")
            downsample_scene(root / "native", root / "small")
            cameras, _ = load_transforms(root / "small/transforms.json")
            torch.testing.assert_close(cameras["Ks"][0], torch.tensor([[140., 0, 64], [0, 140., 64], [0, 0, 1]]))
            native, _ = load_transforms(root / "native/transforms.json")
            torch.testing.assert_close(native["camera_to_worlds"], cameras["camera_to_worlds"])
            with Image.open(root / "small/image.png") as image:
                self.assertEqual(image.getpixel((0, 0)), (255, 0, 0, 128))
            first = validate_scene(root / "small", 128)
            self.assertEqual(first, downsample_scene(root / "native", root / "small"))
            with self.assertRaises(ValueError):
                validate_scene(root / "small", 512)
            (root / "small/image.png").write_bytes(b"bad")
            with self.assertRaises(OSError):
                validate_scene(root / "small", 128)

    def test_pilot_archive_staging_and_manifest_freeze(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            for synset in ("02958343", "03001627"):
                with zipfile.ZipFile(source / (synset + ".zip"), "w") as archive:
                    for object_id in ("b", "a", "c"):
                        archive.writestr(synset + "/" + object_id + "/models/model_normalized.obj", "v 0 0 0\n")
            rows = prepare_manifest(source, root / "data", dry_run=True)
            self.assertFalse((root / "data").exists())
            self.assertEqual([row["scene_id"] for row in rows], ["02958343/a", "02958343/b", "03001627/a", "03001627/b"])
            rows = prepare_manifest(source, root / "data")
            self.assertEqual(rows, prepare_manifest(source, root / "data"))
            self.assertFalse((root / "data/assets/02958343/c").exists())
            Path(rows[0]["mesh_path"]).write_text("modified")
            with self.assertRaisesRegex(ValueError, "identity changed"):
                prepare_manifest(source, root / "data")

    def test_failed_worker_continues_other_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            jobs = [{"scene_id": "03001627/fails", "commands": [[sys.executable, "-c", "raise SystemExit(2)"]]},
                    {"scene_id": "03001627/works", "commands": [[sys.executable, "-c", "print('ok')"]]}]
            workers = PilotWorkers(jobs, directory)
            workers.run(0)
            self.assertEqual(len(workers.failures), 1)
            self.assertEqual(workers.failures[0]["scene_id"], "03001627/fails")
            self.assertIn("ok", (Path(directory) / "logs/03001627/works/stage_0.log").read_text())

    def test_material_failure_and_paired_fit_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            mesh = Path(directory) / "model.obj"
            mesh.write_text("mtllib absent.mtl\n")
            with self.assertRaises(FileNotFoundError):
                material_dependencies(mesh)
        row = {"scene_id": "03001627/example", "category": "chair", "mesh_path": "/example.obj", "seed": "42"}
        commands = scene_commands(row, "/data", "/blender", "all", 8, "AUTO", None, True)
        self.assertEqual(len(commands), 3)
        self.assertTrue(any("fit_16.gin" in arg for arg in commands[1]))
        self.assertTrue(any("renders/128" in arg for arg in commands[1]))
        self.assertTrue(any("fit_32.gin" in arg for arg in commands[2]))
        self.assertTrue(any("renders/512" in arg for arg in commands[2]))
        self.assertEqual(stable_seed("a"), stable_seed("a"))
        self.assertNotEqual(stable_seed("a"), stable_seed("b"))


if __name__ == "__main__":
    unittest.main()
