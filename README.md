# GaussianCubeDataGenerator

Standalone ShapeNet GaussianCube construction using Gin and stock gsplat. This repository runs independently and is included in GaussianCubeRefined as its `DataGenerator` Git submodule.

The pipeline renders views with Blender, fits capped Gaussians with gsplat, pads and assigns them to a grid, and exports activated cubes plus training-set statistics. It follows the released GaussianCube construction algorithm; SplatFormer's `gen_data` scripts provide the orchestration style.

## Setup on my server

Run from the standalone repository and use the existing research environment:

```bash
cd /home/ricky/repo/GaussianCubeDataGenerator
conda activate /home/ricky/miniconda3/envs/gaussiancube-refined
python -m pip install --no-build-isolation --no-deps -e .

export CUDA_HOME=/usr/local/cuda-11.8
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export MAX_JOBS=2
export OMP_NUM_THREADS=1

nvidia-smi
export GEN_GPU=9  # Change to an available physical GPU.
export CUDA_VISIBLE_DEVICES="$GEN_GPU"
```

The stack is Python 3.8.20, PyTorch 2.1.2+cu118, gsplat 1.5.3, and Blender 2.90.0. The existing environment already contains the generator dependencies. To recreate the environment on another machine:

```bash
conda env create -f environment.yml
conda activate gaussiancube-data
python -m pip install --no-build-isolation -r requirements.lock.txt
python -m pip install --no-build-isolation --no-deps -e .
```

NumPy is installed by the environment before building lapjv. Keep `--no-build-isolation`: lapjv's isolated build requests NumPy 2, incompatible with the pinned Python baseline. The solver's standard build requires AVX2, which the environment check probes.

### Blender for ShapeNet

Blender is already installed at the path below on this server. If it is missing, download and extract Blender 2.90.0 there:

```bash
mkdir -p /home/ricky/program
cd /home/ricky/program
wget https://download.blender.org/release/Blender2.90/blender-2.90.0-linux64.tar.xz # For ShapeNet
tar -xvf blender-2.90.0-linux64.tar.xz
cd /home/ricky/repo/GaussianCubeDataGenerator
```

### Paths

`configs/paths.example.gin` contains my actual paths and is used directly by the commands below:

```gin
SHAPENET_ROOT = '/project/ricky/ShapeNetCore'
DATA_ROOT = '/project/ricky/gaussiancube-data-v2'
BLENDER = '/home/ricky/program/blender-2.90.0-linux64/blender'
```

ShapeNetCore v2 is already available. Extracted category directories and category ZIP archives are supported; selected archived objects are staged under the output root. The output root above is new. Keep old fitting-only output roots separate because the manifest format changed.

Check Blender, dependencies, CUDA kernels, and LPIPS weights before starting:

```bash
python check_environment.py --gin_file=configs/paths.example.gin --warmup --lpips
```

The LPIPS check downloads/caches VGG weights if missing. `--warmup` compiles/loads gsplat.

## Pilot: one generation command, then preprocessing

```bash
python gen_data_shapenet.py \
    --gin_file=configs/paths.example.gin --gin_file=configs/pilot.gin --dry-run

python gen_data_shapenet.py \
    --gin_file=configs/paths.example.gin --gin_file=configs/pilot.gin \
    --gpu-ids "$GEN_GPU" --stage all

python preprocess_shapenet.py \
    --gin_file=configs/paths.example.gin --gin_file=configs/pilot.gin

python preprocess_shapenet.py \
    --gin_file=configs/paths.example.gin --gin_file=configs/pilot.gin --validate-only
```

Dry runs print the selected objects and commands without staging assets, writing dataset directories, or starting GPU jobs. The first actual generation freezes two cars and two chairs in `manifests/pilot.csv`; subsequent runs check and reuse membership. Changes to membership settings require a new manifest/output root. Category and `--limit-per-category` options apply to discovery, not to silently changing an existing manifest. `configs/full.gin` selects all discovered objects and names its manifest `train`. After reviewing the pilot, use a separate full-data output root by passing `--data-root /project/ricky/gaussiancube-data-v2-full` to both generation and preprocessing commands. This keeps pilot statistics separate.

| Grid | Images | Initial / maximum splats | Fitting iterations | Densify start / stop / interval | Reset interval |
| --- | --- | --- | ---: | --- | ---: |
| 16³ | 128² | 2,048 / 4,096 | 15,000 | 250 / 7,500 / 25 | 1,500 |
| 32³ | 512² | 16,384 / 32,768 | 30,000 | 500 / 15,000 / 50 | 3,000 |

Both budgets are fitted independently using the same 150 camera poses. Images 0–4 evaluate fitting; 5–149 train the fits. Native 512px RGBA views are reduced in premultiplied-alpha space for 128px. Rendering retains the GET3D-derived controls validated in GaussianCubeRefined: radius 1.2, 35mm/32mm camera, 0–60° orbit-X, uniform azimuth, Cycles/32 samples/denoising, and category extent 0.9/0.7. Local ShapeNet v2 is an explicit difference from upstream v1 instructions. The released view distribution differs from the paper's camera table.

Generation is a direct loop in `gaussiancube_data/pipeline.py`: for each scene, call `render`, then `fit` and `structuralize` for each budget. Everything except Blender runs in the current Python process. Tracebacks, fitting progress, and gsplat compilation are visible in the terminal. Blender needs its own runtime and inherits terminal stdout/stderr. Each invocation selects one physical GPU; use separate invocations with disjoint shards for multiple GPUs. Structuralization runs immediately after each completed fit, with sequential assignment segments to bound RAM.

## Fitting cache and logging

The fitter caches all 150 RGB images as uint8 and camera tensors on the selected GPU, like SplatFormerDataGenerator. The image portion uses about 7 MiB at 128px or 113 MiB at 512px, plus cameras, model state, and rendering/metric memory. White-background compositing and reference color quantization happen before caching, preserving the fitting targets and camera sampling order.

Tqdm shows image validation/loading and training progress, including iteration counts, speed/ETA, loss, splat count, position LR, and peak PyTorch GPU allocation. Resumed fits start the bar at the saved iteration. Evaluations print PSNR/SSIM/LPIPS when available. The existing `events.jsonl` still records loss and topology events.

To use CPU images, append `--gin_param='fit.cache_images_on_gpu=False'` to generation. To use plain JSON terminal logging, append `--gin_param='fit.show_progress=False'`. These are execution options, saved in metadata separately from scientific fitting settings. Existing checkpoints from older fitter source revisions still follow the code-hash compatibility check.

## Stages, resume, and several servers

Use `--stage render`, `fit`, or `structuralize` to run one stage. Fit and structuralization stages require the frozen manifest but do not require the original mesh assets. Structuralization needs no GPU flags. `--grid-sizes 16` selects one budget; it does not resize another budget's fits. Fitting image size, cap, and iteration count are derived together. Gin controls scientific settings; explicit CLI execution options override Gin and appear in saved configuration/provenance.

Repeating generation resumes fits and skips validated completed artifacts. Checkpoints include Adam state, topology statistics, camera-cycle state, and RNG state. CUDA atomic reductions permit small numerical continuation differences. Fit configuration, runtime packages, and implementation changes invalidate fit identities. Completed rendering identities exclude execution paths; copied datasets use new local roots without rewriting scientific metadata. Original fitting-only output formats are not automatically migrated.

For a short **diagnostic**, add `--stop-after 10`. This leaves incomplete fits and skips structuralization; preprocessing refuses to finalize them. Remove the option to resume to the full fitting duration. The first failure stops the loop and prints its traceback; errors are not caught and converted to failure records. Output is written directly to the terminal. Per-object locks protect concurrent writers. Changed fitting implementation hashes reject older incomplete checkpoints; keep those outputs and use a new output root rather than overwriting them.

To divide work across servers, first share the same frozen manifest CSV and companion JSON, the same generator commit/configuration, and identical asset contents. Each server resolves its own local roots. Use disjoint shards:

```bash
# Server A
python gen_data_shapenet.py --gin_file=configs/paths.example.gin --gin_file=configs/pilot.gin \
    --gpu-ids 0 --shard-index 0 --num-shards 2
# Server B
python gen_data_shapenet.py --gin_file=configs/paths.example.gin --gin_file=configs/pilot.gin \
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

## Validation and Git

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python scripts/validate_structuralization.py --source-root=/home/ricky/repo/GaussianCube
```

The original checkout is needed only for independent comparison, never production generation. The comparison loads original computation definitions unchanged, avoiding visualization dependencies. It checks 16³, tied costs, and 32³. The CPU construction fixtures are synthetic, not evidence of full-duration reconstruction quality. The parent retains its original-rasterizer forward/gradient and fitting comparisons.

The full user pilot and full-duration reconstruction acceptance remain pending. After software validation, run the commands above to produce four paired render sets, eight fits/cubes, and four statistics sets. Inspect native reconstruction previews and metrics before scaling. Full official-example comparisons use the parent's reference runbook; investigate differences above 0.3 dB PSNR, 0.01 SSIM, or 0.01 LPIPS.

This is my research repository. Commit changes in the generator first, then update and commit the pinned `DataGenerator` revision in GaussianCubeRefined. Both working trees should be clean. The current submodule URL points to the local sibling repository; a hosted remote is only needed if I choose to clone it on another server.
