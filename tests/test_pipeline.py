"""Portable command resolution, deterministic shards, and immutable membership."""

import contextlib
import io
import json
import shutil
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import gin

from gaussiancube_data.generation import prepare_manifest
from gaussiancube_data.pipeline import generate, gpu_jobs


class PipelineTests(unittest.TestCase):
    def tearDown(self):
        gin.clear_config()

    def test_dry_run_shards_cover_manifest_without_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for synset in ('02958343', '03001627'):
                for object_id in ('a', 'b', 'c'):
                    mesh = root / 'raw' / synset / object_id / 'models/model_normalized.obj'
                    mesh.parent.mkdir(parents=True)
                    mesh.write_text('v 0 0 0\n')
            outputs = []
            for index in range(2):
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream):
                    generate(str(root / 'raw'), str(root / 'data'), '/blender', dry_run=True, shard_index=index, num_shards=2)
                outputs.append(json.loads(stream.getvalue()))
            first = {job['scene_id'] for job in outputs[0]['gpu_jobs']}
            second = {job['scene_id'] for job in outputs[1]['gpu_jobs']}
            self.assertFalse(first & second)
            self.assertEqual(len(first | second), 4)
            self.assertEqual(sum(len(output['cpu_jobs']) for output in outputs), 4)
            self.assertFalse((root / 'data').exists())
            prepare_manifest(root / 'raw', root / 'data')
            with self.assertRaisesRegex(ValueError, 'different membership'):
                prepare_manifest(root / 'raw', root / 'data', count=3)

    def test_cli_scientific_bindings_reach_child_fit(self):
        gin.bind_parameter('FitConfig.gradient_threshold', .001)
        gin.bind_parameter('render_gaussians.reference_tile_support', True)
        row = {'scene_id': '03001627/a', 'category': 'chair', 'seed': '42'}
        jobs = gpu_jobs([row], '/data', None, 'fit', [16, 32], 1, 'AUTO', 10, False)
        for command in jobs[0]['commands']:
            self.assertTrue(any('FitConfig.gradient_threshold=0.001' in argument for argument in command))
            self.assertTrue(any('render_gaussians.reference_tile_support=True' in argument for argument in command))
        gin.bind_parameter('FitConfig.iterations', 10)
        with self.assertRaisesRegex(ValueError, 'derived'):
            gpu_jobs([row], '/data', None, 'fit', [16], 1, 'AUTO', None, False)

    def test_fit_only_reuses_manifest_without_source_assets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mesh = root / 'raw/03001627/a/models/model_normalized.obj'
            mesh.parent.mkdir(parents=True)
            mesh.write_text('v 0 0 0\n')
            prepare_manifest(root / 'raw', root / 'data', count=1, categories=['03001627'])
            shutil.rmtree(root / 'raw')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(generate(str(root / 'raw'), str(root / 'data'), stage='fit', dry_run=True,
                                          limit_per_category=1, categories=['03001627']), [])


class CliTests(unittest.TestCase):
    def test_config_cli_precedence_from_unrelated_working_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mesh = root / 'raw/03001627/a/models/model_normalized.obj'
            mesh.parent.mkdir(parents=True)
            mesh.write_text('v 0 0 0\n')
            config = root / 'settings.gin'
            config.write_text("generate.shapenet_root = '/wrong'\ngenerate.data_root = '/wrong'\n"
                              "generate.blender = '/blender'\ngenerate.categories = ['03001627']\n"
                              "generate.limit_per_category = 1\n")
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'gen_data_shapenet.py'),
                       '--gin_file=' + str(config), '--shapenet-root=' + str(root / 'raw'),
                       '--data-root=' + str(root / 'data'), '--dry-run']
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
            env.pop('PYTHONPATH', None)
            result = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True, check=True)
            output = json.loads(result.stdout)
            self.assertEqual(output['gpu_jobs'][0]['scene_id'], '03001627/a')
            self.assertFalse((root / 'data').exists())
