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
from gaussiancube_data.pipeline import generate
from unittest.mock import patch
from types import SimpleNamespace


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
            first = set(outputs[0]['scene_ids'])
            second = set(outputs[1]['scene_ids'])
            self.assertFalse(first & second)
            self.assertEqual(len(first | second), 4)
            self.assertFalse((root / 'data').exists())
            prepare_manifest(root / 'raw', root / 'data')
            with self.assertRaisesRegex(ValueError, 'different membership'):
                prepare_manifest(root / 'raw', root / 'data', count=3)

    def test_direct_stage_order_config_and_gpu_mapping(self):
        gin.bind_parameter('FitConfig.gradient_threshold', .001)
        row = {'scene_id': '03001627/a', 'category': 'chair', 'seed': '42', 'mesh_path': '/mesh.obj'}
        calls = []
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, CUDA_VISIBLE_DEVICES='6,9'), \
                patch('gaussiancube_data.pipeline.prepare_manifest', return_value=[row]), \
                patch('gaussiancube_data.pipeline.torch.cuda.set_device'), \
                patch.dict(sys.modules, {'gsplat.cuda._backend': SimpleNamespace(_C=object())}), \
                patch('gaussiancube_data.pipeline.render', side_effect=lambda *a, **kw: calls.append('render')), \
                patch('gaussiancube_data.pipeline.fit') as fit_mock, \
                patch('gaussiancube_data.pipeline.structuralize', side_effect=lambda root, row, side: calls.append(('cube', side))):
            fit_mock.side_effect = lambda *a, **kw: calls.append(('fit', kw['config'].grid_resolution, kw['device'], kw['config'].gradient_threshold))
            generate('/raw', temporary, '/blender', gpu_ids=[9])
        self.assertEqual(calls, ['render', ('fit', 16, 'cuda:1', .001), ('cube', 16),
                                 ('fit', 32, 'cuda:1', .001), ('cube', 32)])

    def test_fit_failure_propagates_and_stops_remaining_work(self):
        rows = [{'scene_id': '03001627/' + name, 'category': 'chair', 'seed': '42', 'mesh_path': '/mesh.obj'} for name in ('a','b')]
        failure = RuntimeError('visible fitting failure')
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, CUDA_VISIBLE_DEVICES='6'), \
                patch('gaussiancube_data.pipeline.prepare_manifest', return_value=rows), \
                patch('gaussiancube_data.pipeline.torch.cuda.set_device'), \
                patch.dict(sys.modules, {'gsplat.cuda._backend': SimpleNamespace(_C=object())}), \
                patch('gaussiancube_data.pipeline.render') as render_mock, \
                patch('gaussiancube_data.pipeline.fit', side_effect=failure) as fit_mock, \
                patch('gaussiancube_data.pipeline.structuralize') as cube_mock:
            with self.assertRaises(RuntimeError) as raised:
                generate('/raw', temporary, '/blender', gpu_ids=[6])
            self.assertIn('visible fitting failure', str(raised.exception))
            self.assertEqual(render_mock.call_count, 1)
            self.assertEqual(fit_mock.call_count, 1)
            cube_mock.assert_not_called()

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
                                          limit_per_category=1, categories=['03001627']), None)


class CliTests(unittest.TestCase):
    def test_missing_config_reports_filename_instead_of_gin_resource_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            script = Path(__file__).resolve().parents[1] / 'gen_data_shapenet.py'
            result = subprocess.run([sys.executable, str(script), '--gin_file=configs/missing.gin', '--dry-run'],
                                    cwd=temporary, text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('Gin config file does not exist: configs/missing.gin', result.stderr)
            self.assertNotIn('TypeError', result.stderr)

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
            self.assertEqual(output['scene_ids'][0], '03001627/a')
            self.assertFalse((root / 'data').exists())
