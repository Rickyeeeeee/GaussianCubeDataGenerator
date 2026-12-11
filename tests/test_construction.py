"""Assignment, physical cube round trips, and dataset finalization failures."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import gin
import torch

from gaussiancube_data.fitting import initialize_gaussians
from gaussiancube_data.gaussian_cube import activate_raw_gaussians, make_grid
from gaussiancube_data.generation import atomic_json, file_hash, prepare_manifest
from gaussiancube_data.preprocess import load_dataset, preprocess, streaming_moments
from gaussiancube_data.structuralize import assign_gaussians, fit_directory, pad_gaussians, structuralize, validate_cube


def complete_fit(root, row, side=16, count=8):
    directory = fit_directory(root, row, side)
    directory.mkdir(parents=True, exist_ok=True)
    raw = initialize_gaussians(count, int(row['seed']), 'cpu')
    splats = {key: value.detach() for key, value in raw.items() if key != 'features_dc'}
    splats['sh0'] = raw['features_dc'].detach().unsqueeze(1)
    splats['shN'] = torch.empty(count, 0, 3)
    torch.save({'splats': splats}, directory / 'splats.pt')
    atomic_json(directory / 'metadata.json', {'complete': True, 'iteration': 15000 if side == 16 else 30000,
                'inputs': {'config': {'grid_resolution': side}}, 'identity': row['scene_id'], 'count': count,
                'splats_sha256': file_hash(directory / 'splats.pt')})
    return raw


class ConstructionTests(unittest.TestCase):
    def tearDown(self):
        gin.clear_config()

    def test_assignment_restores_attributes_without_prediction_clamps(self):
        raw = {key: value.detach() for key, value in initialize_gaussians(20, 3, 'cpu').items()}
        raw['scales'][0] = 1.0
        cube, permutation = assign_gaussians(raw, 16, .35)
        self.assertEqual(tuple(cube.shape), (16, 16, 16, 14))
        torch.testing.assert_close(permutation.sort().values, torch.arange(4096))
        padded = pad_gaussians(raw, 4096, .35)
        values = activate_raw_gaussians(padded)
        flat = cube.reshape(-1, 14)
        torch.testing.assert_close(flat[:, :3] + make_grid(16, .35), values['means'][permutation], atol=1e-7, rtol=1e-6)
        for start, stop, key in ((3, 6, 'features_dc'), (6, 7, 'opacities'), (7, 10, 'scales'), (10, 14, 'quats')):
            torch.testing.assert_close(flat[:, start:stop], values[key][permutation], atol=1e-7, rtol=1e-6)
        self.assertGreater(float(flat[:, 7:10].max()), 1.)
        with self.assertRaisesRegex(ValueError, 'budget'):
            pad_gaussians(raw, 10, .35)

    def test_population_moments_include_zero_variance_channels(self):
        cubes = [torch.ones(2, 2, 2, 14) * value for value in (1., 2., 4.)]
        mean, variance, count = streaming_moments(iter(cubes))
        torch.testing.assert_close(mean, torch.stack(cubes).double().mean(0))
        torch.testing.assert_close(variance, torch.stack(cubes).double().var(0, unbiased=False))
        self.assertEqual(count, 3)
        self.assertEqual(float(streaming_moments([cubes[0]])[1].max()), 0.)

    def test_finalization_relocation_skip_and_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for object_id in ('a', 'b'):
                mesh = root / 'raw/03001627' / object_id / 'models/model_normalized.obj'
                mesh.parent.mkdir(parents=True)
                mesh.write_text('v 0 0 0\n')
            data = root / 'data'
            rows = prepare_manifest(root / 'raw', data, categories=['03001627'])
            for row in rows:
                complete_fit(data, row)
                structuralize(data, row, 16)
                first = structuralize(data, row, 16)
                self.assertEqual(first['bound'], .35)
            report = preprocess(data, grid_sizes=[16])
            self.assertTrue(report['complete'])
            self.assertEqual(report, preprocess(data, grid_sizes=[16]))
            directory = data / 'cubes/chair/n16'
            _, statistics, _ = load_dataset(directory)
            self.assertGreater(float(statistics['std'].min()), 0.)
            self.assertTrue((statistics['std_raw'] == 0).any())
            shutil.copytree(data, root / 'relocated')
            shutil.copytree(root / 'raw', root / 'moved_raw')
            moved_rows = prepare_manifest(root / 'moved_raw', root / 'relocated', categories=['03001627'])
            self.assertEqual(rows[0]['asset_hashes'], moved_rows[0]['asset_hashes'])
            self.assertNotEqual(rows[0]['mesh_path'], moved_rows[0]['mesh_path'])
            load_dataset(root / 'relocated/cubes/chair/n16')
            (directory / 'objects/a.pt').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_dataset(directory)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                preprocess(data, grid_sizes=[16])
            self.assertFalse(json.loads((data / 'preprocess_pilot.json').read_text())['complete'])

    def test_missing_or_partial_fits_cannot_finalize(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mesh = root / 'raw/02958343/a/models/model_normalized.obj'
            mesh.parent.mkdir(parents=True)
            mesh.write_text('v 0 0 0\n')
            data = root / 'data'
            row = prepare_manifest(root / 'raw', data, count=1, categories=['02958343'])[0]
            complete_fit(data, row)
            fit = fit_directory(data, row, 16)
            metadata = json.loads((fit / 'metadata.json').read_text())
            metadata['complete'] = False
            atomic_json(fit / 'metadata.json', metadata)
            with self.assertRaisesRegex(ValueError, 'complete'):
                structuralize(data, row, 16)
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                preprocess(data, grid_sizes=[16])
            self.assertFalse((data / 'cubes/car/n16/statistics.pt').exists())
