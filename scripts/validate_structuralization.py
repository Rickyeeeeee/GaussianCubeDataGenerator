"""Compare assignment against functions loaded unchanged from GaussianCube Construction."""

import argparse
import ast
import concurrent.futures
import json
import resource
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import ot
import torch
from lapjv import lapjv

from gaussiancube_data.config import environment_provenance
from gaussiancube_data.fitting import initialize_gaussians
from gaussiancube_data.generation import atomic_json, file_hash
from gaussiancube_data.structuralize import assign_gaussians


def reference_namespace(path, side):
    # Load only computation definitions; optional visualization imports are unnecessary.
    source = ast.parse(path.read_text())
    names = {'GaussianPointCloud', 'inverse_sigmoid', 'inverse_scaling', 'init_volume_grid',
             'compute_lap', 'padding_input', 'lag_segment_matching', 'activate_volume'}
    definitions = [node for node in source.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    namespace = {'np': np, 'torch': torch, 'ot': ot, 'lapjv': lapjv, 'NamedTuple': NamedTuple,
                 'concurrent': __import__('concurrent'), 'num_segments': 4, 'segment_size': side ** 3 // 4}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def compare(path, side, tied=False):
    bound = .35 if tied else .45
    raw = {key: value.detach() for key, value in initialize_gaussians(side ** 3 - 13, 123, 'cpu').items()}
    if tied:
        raw['means'][:] = 0
    ref = reference_namespace(path, side)
    cloud = ref['GaussianPointCloud'](raw['means'], raw['features_dc'], torch.empty(len(raw['means']), 0),
                                      raw['opacities'], raw['scales'], raw['quats'])
    started = time.monotonic()
    cloud = ref['padding_input'](cloud, num_pts=side ** 3, bound=bound)
    xyz = cloud.xyz.numpy()
    order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))
    grid = ref['init_volume_grid'](bound=bound, num_pts_each_axis=side)
    mapping, _ = ref['lag_segment_matching'](xyz[order], grid)
    permutation = torch.from_numpy(order[mapping].copy())
    offsets = torch.from_numpy(xyz[order][mapping] - grid)
    volume = torch.cat([offsets, cloud.features_dc[permutation], cloud.opacity[permutation],
                        cloud.scaling[permutation], cloud.rotation[permutation]], dim=-1).reshape(side, side, side, 14)
    expected = ref['activate_volume'](volume.clone(), 0).float()
    reference_seconds = time.monotonic() - started
    started = time.monotonic()
    actual, actual_mapping = assign_gaussians(raw, side, bound)
    error = float((actual - expected).abs().max())
    if not torch.equal(permutation, actual_mapping) or error > 1e-7:
        raise AssertionError('Reference mismatch: side=%s tied=%s error=%s' % (side, tied, error))
    return {'side': side, 'tied': tied, 'max_cube_error': error, 'assignment_exact': True,
            'reference_seconds': reference_seconds, 'new_seconds': time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/structuralization_validation/report.json'))
    args = parser.parse_args()
    path = args.source_root / 'data_construction/scripts/ot_structuralization.py'
    cases = [compare(path, 16), compare(path, 16, True), compare(path, 32)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'passed': True, 'cases': cases, 'source_sha256': file_hash(path),
              'implementation_sha256': file_hash(Path(__import__('gaussiancube_data.structuralize', fromlist=['x']).__file__)),
              'peak_process_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'environment': environment_provenance()}
    atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
