# GaussianCubeDataGenerator

Standalone ShapeNet GaussianCube construction using Gin and stock gsplat. This repository runs independently and is included in GaussianCubeRefined as its `DataGenerator` Git submodule.

The pipeline renders views with Blender, fits capped Gaussians with gsplat, pads and assigns them to a grid, and exports activated cubes plus training-set statistics. It follows the released GaussianCube construction algorithm; SplatFormer's `gen_data` scripts provide the orchestration style.

## Installation on another server

The supported baseline is Linux x86-64, Python 3.8.20, PyTorch 2.1.2+cu118, gsplat 1.5.3, and Blender 2.90.0. Verify GPU/CUDA compatibility before scheduling generation. The assignment solver's standard build requires AVX2; the environment check probes it in a subprocess.

```bash
conda env create -f environment.yml
conda activate gaussiancube-data
# NumPy is already installed by the environment. lapjv must build against it.
python -m pip install --no-build-isolation -r requirements.lock.txt
python -m pip install --no-build-isolation --no-deps -e .
cp configs/paths.example.gin configs/paths.local.gin
```

Edit the three paths in `configs/paths.local.gin`: ShapeNetCore v2, a **new** dataset output root, and the Blender executable. Extracted category directories and category ZIP archives are supported. Only selected archived objects are staged; original assets are not modified. Do not reuse old GaussianCubeRefined fitting-output roots: portable manifests and scientific identities use a new format.

Install a CUDA toolkit matching PyTorch when gsplat needs JIT compilation. Export `CUDA_HOME`, `CC`, and `CXX` to valid paths on that server; these paths are not hard-coded by the generator. `MAX_JOBS=2` limits compiler parallelism. Blender is downloaded/installed separately; this project does not install Blender or change another research environment.

```bash
CUDA_VISIBLE_DEVICES=0 python check_environment.py \
    --gin_file=configs/paths.local.gin --warmup --lpips
```

The optional LPIPS check downloads/caches VGG weights if missing. Run it while network access is available. `--warmup` compiles/loads gsplat. GPU 0 is an example, not an allocation. The environment file deliberately leaves lapjv to the subsequent no-build-isolation command: its isolated build requires NumPy 2, incompatible with this Python baseline.

## Pilot: one generation command, then preprocessing

```bash
python gen_data_shapenet.py \
    --gin_file=configs/paths.local.gin --gin_file=configs/pilot.gin --dry-run

python gen_data_shapenet.py \
    --gin_file=configs/paths.local.gin --gin_file=configs/pilot.gin \
    --gpu-ids 0 --stage all

python preprocess_shapenet.py \
    --gin_file=configs/paths.local.gin --gin_file=configs/pilot.gin

python preprocess_shapenet.py \
    --gin_file=configs/paths.local.gin --gin_file=configs/pilot.gin --validate-only
```

Dry runs print the selected objects and commands without staging assets, writing dataset directories, or starting GPU jobs. The first actual generation freezes two cars and two chairs in `manifests/pilot.csv`; subsequent runs check and reuse membership. Changes to membership settings require a new manifest/output root. Category and `--limit-per-category` options apply to discovery, not to silently changing an existing manifest. `configs/full.gin` selects all discovered objects and names its manifest `train`; inspect and freeze the full reproduction protocol before using it.

| Grid | Images | Initial / maximum splats | Fitting iterations | Densify start / stop / interval | Reset interval |
| --- | --- | --- | ---: | --- | ---: |
| 16³ | 128² | 2,048 / 4,096 | 15,000 | 250 / 7,500 / 25 | 1,500 |
| 32³ | 512² | 16,384 / 32,768 | 30,000 | 500 / 15,000 / 50 | 3,000 |

Both budgets are fitted independently using the same 150 camera poses. Images 0–4 evaluate fitting; 5–149 train the fits. Native 512px RGBA views are reduced in premultiplied-alpha space for 128px. Rendering retains the GET3D-derived controls validated in GaussianCubeRefined: radius 1.2, 35mm/32mm camera, 0–60° orbit-X, uniform azimuth, Cycles/32 samples/denoising, and category extent 0.9/0.7. Local ShapeNet v2 is an explicit difference from upstream v1 instructions. The released view distribution differs from the paper's camera table.

One scene runs per explicitly selected GPU, respecting `CUDA_VISIBLE_DEVICES`. No DDP is needed for independent object fitting. After GPU jobs finish, a separate CPU subprocess queue structuralizes successful fits, defaulting to one worker and sequential assignment segments to limit RAM. Increase `--cpu-workers` only after profiling. This initial scheduling is deliberately simple; CPU assignment does not overlap the GPU batch.

## Stages, resume, and several servers

Use `--stage render`, `fit`, or `structuralize` to run one stage. Fit and structuralization stages require the frozen manifest but do not require the original mesh assets. Structuralization needs no GPU flags. `--grid-sizes 16` selects one budget; it does not resize another budget's fits. Fitting image size, cap, and iteration count are derived together. Gin controls scientific settings; explicit CLI execution options override Gin and appear in saved configuration/provenance.

Repeating generation resumes fits and skips validated completed artifacts. Checkpoints include Adam state, topology statistics, camera-cycle state, and RNG state. CUDA atomic reductions permit small numerical continuation differences. Fit configuration, runtime packages, and implementation changes invalidate fit identities. Completed rendering identities exclude execution paths; copied datasets use new local roots without rewriting scientific metadata. Original fitting-only output formats are not automatically migrated.

For a short **diagnostic**, add `--stop-after 10`. This leaves incomplete fits and skips structuralization; preprocessing refuses to finalize them. Remove the option to resume to the full fitting duration. Failures continue to other objects, produce a nonzero command exit, and are recorded in `failures_MANIFEST_shardINDEX.json`; subprocess logs are under `logs/SYNSET/OBJECT/`. Interrupting the launcher stops child process groups. Per-object locks protect concurrent writers.

To divide work across servers, first share the same frozen manifest CSV and companion JSON, the same generator commit/configuration, and identical asset contents. Each server resolves its own local roots. Use disjoint shards:

```bash
# Server A
python gen_data_shapenet.py --gin_file=configs/paths.local.gin --gin_file=configs/pilot.gin \
    --gpu-ids 0 --shard-index 0 --num-shards 2
# Server B
python gen_data_shapenet.py --gin_file=configs/paths.local.gin --gin_file=configs/pilot.gin \
    --gpu-ids 0 --shard-index 1 --num-shards 2
```

Shards select sorted manifest rows by stride; seeds are independent of scheduling. For independent storage, merge disjoint per-object outputs into one data root before preprocessing. Do not overwrite colliding outputs. Only one final preprocessing invocation computes statistics over the complete union. Missing expected objects are reported and prevent finalization; there is no PSNR filtering or automatic split generation.

## Artifacts and training boundary

```text
DATA_ROOT/
  manifests/pilot.{csv,json}
  assets/SYNSET/OBJECT/                 # Selected archived assets only
  renders/{512,128}/SYNSET/OBJECT/      # RGBA views, transforms.json, metadata
  fits/{car,chair}/n{16,32}/{128,512}/OBJECT/
    splats.pt, resume.pt, metrics.json, metadata.json, config.gin
  cubes/{car,chair}/n{16,32}/
    objects/OBJECT.pt
    objects/OBJECT.assignment.pt
    objects/OBJECT.json
    manifest.csv, statistics.pt, metadata.json, config.gin
```

Cube tensors are physical float32 `[N,N,N,14]`: position offset (3), SH DC coefficients (3), opacity (1), scale (3), and wxyz quaternion (4). Positions are reconstructed with endpoint-inclusive ij/z-fast grids, bound 0.45 for cars and 0.35 for chairs. Offsets preserve fitted positions; structuralization does not snap centers to voxels. Cubes are not normalized or clipped.

Construction pads to `N³` using corner positions, tiny scales/opacities, zero SH, and normalized all-ones quaternions; lexicographically sorts positions; then solves four contiguous assignment segments using rounded squared-distance costs and lapjv. The 32³ method follows released code; four 1,024-point segments at 16³ are the explicit extension. Reference array strides are preserved because they affect rounding at tied costs. The assignment maps grid slots to padded input indices.

`statistics.pt` contains float64 per-voxel/channel mean, population variance, raw std, normalization std floored at `1e-6`, object count, and representation/dataset identity. Population moments use stable streaming accumulation and include padding. The numerical floor is recorded explicitly; upstream calculates raw population std without a floor. No training clipping is baked into files.

The parent can import `gaussiancube_data.preprocess.load_dataset(directory)` to validate artifacts after moving the dataset, then use its own training dataset loader. Percentile clipping, diffusion, and DDP remain in GaussianCubeRefined.

## Validation and Git handoff

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python scripts/validate_structuralization.py --source-root=/path/to/GaussianCube
```

The original checkout is needed only for independent comparison, never production generation. The comparison loads original computation definitions unchanged, avoiding visualization dependencies. It checks 16³, tied costs, and 32³. The CPU construction fixtures are synthetic, not evidence of full-duration reconstruction quality. The parent retains its original-rasterizer forward/gradient and fitting comparisons.

The full user pilot and full-duration reconstruction acceptance remain pending. After software validation, run the commands above to produce four paired render sets, eight fits/cubes, and four statistics sets. Inspect native reconstruction previews and metrics before scaling. Full official-example comparisons use the parent's reference runbook; investigate differences above 0.3 dB PSNR, 0.01 SSIM, or 0.01 LPIPS.

This implementation is prepared locally first. Before another server can clone it, create/provide a hosted remote, push these commits, and update the parent's submodule URL to that actual remote. No hosted repository is fabricated or published automatically. Commit generator changes first, then commit its new pinned gitlink in the parent; both worktrees should be clean.
