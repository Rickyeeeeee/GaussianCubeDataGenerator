# Phase 2 software validation

The generator is implemented; full-duration user-pilot quality acceptance remains pending. Validation uses the dedicated `gaussiancube-refined` environment with its existing PyTorch 2.1.2+cu118 / gsplat 1.5.3 stack, plus POT 0.9.3 and lapjv 1.3.27. GPU checks selected an idle RTX A6000 explicitly (physical GPU 9).

- All 32 standalone CPU/CUDA tests pass. The suite covers representation/rendering, fitting topology/Adam state/resume, asset staging, manifests, worker failure continuation, scientific config forwarding, dry-run CLI precedence, sharding, assignment, dataset finalization, corruption, and relocation.
- Independent structuralization checks load the original computation definitions from `GaussianCube/data_construction/scripts/ot_structuralization.py` (SHA-256 `8f0eb3fc4f078b00990e623083d0c92d63a3c4bbc82561332c7a2ea0347badda`). They compare ordinary 16³, fully tied-position 16³, and ordinary 32³ fixtures. All slot permutations match exactly; float32 cube error is zero.
- Preserving NumPy grid strides is necessary: identical grid values with a different layout can change reduction rounding and integer assignment costs. Sequential segments preserve reference assignments while reducing simultaneous matrix allocation.
- In the 32³ comparison fixture, reference computation took about 47 seconds and sequential new computation about 124 seconds. Combined-process peak RSS was about 6 GiB, including reference's four parallel segments. These are diagnostic measurements, not full-dataset throughput or a per-worker memory guarantee.
- A fresh independent Git clone passes the CPU suite (27 tests, five explicit CUDA skips). An installed wheel also loads all four relocated synthetic datasets, with packaged configs and the Blender script present.
- Actual CLI structuralization and preprocessing produce four valid synthetic datasets (one car/one chair at each budget), then validate all four after relocation. These inputs are explicitly test fixtures, not full-duration trained fits.
- A real local-asset CLI dry run selected the expected two cars/two chairs, paired budgets, and structuralization commands without creating the requested output root.
- Ten-step official-view fitting diagnostics exercised the actual subprocess launcher at full initial counts (2,048 and 16,384). They remain incomplete, with no structuralized production cubes. Observed peak allocated GPU memory was about 13 MiB and 82 MiB without LPIPS evaluation; these are short-run measurements, not full-fit requirements.

The integrated parent also passes its 24 CPU/CUDA tests, seven original-rasterizer fixtures, and original fitting/gradient/topology/ten-step trajectory comparisons after extraction.

Detailed generated evidence is ignored under `outputs/`. Original-rasterizer rendering/fitting parity remains checked by the parent repository's independent comparison scripts. Large artifacts, original environments, and original sources are not runtime dependencies of generation.

The first complete user pilot remains two cars and two chairs at both budgets: four paired render sets, eight completed fits, eight cubes, and four statistics sets. Inspect native reconstruction previews and complete the full-duration reference comparison before scaling to the full corpus. Numerical fixture parity does not establish paper-level reconstruction or generation quality.

## Direct generation loop

Generation now calls rendering, fitting, and structuralization directly, one scene and GPU per invocation. Blender inherits terminal output; errors stop the loop and gsplat loading enables verbose compilation. The refactor suite ran 34 tests: 29 passed and five CUDA cases were explicitly skipped because all GPUs were occupied. Direct-call order, scientific settings, visible Blender errors, failure propagation, and config-file diagnostics passed. Earlier GPU numerical evidence above predates this control-flow refactor; Gaussian math is unchanged.

## GPU image cache and progress logging

Fitting defaults to uint8 RGB and camera caching on the selected GPU, with CPU-image mode available via Gin. Tqdm reports validation/loading, resumed iteration counts, loss, splat count, LR, and peak GPU allocation; JSON event records remain. CPU tests verify all 256 quantized target values, camera data, RNG state, loss, and gradients survive packing. The CUDA continuation test now compares CPU-image and GPU-cache branches across opacity reset/densification and checks resumed progress counts. CUDA cases were not rerun while GPUs were occupied.
