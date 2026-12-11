# Source references and attribution

This research implementation follows GaussianCube by Bowen Zhang and collaborators, SplatFormer by its authors, gsplat by the Nerfstudio contributors, and the Graphdeco/Inria 3D Gaussian Splatting renderer.

- GaussianCube: https://github.com/GaussianCube/GaussianCube
- GaussianCube Construction: https://github.com/GaussianCube/GaussianCube_Construction
- SplatFormer: https://github.com/ChenYutongTHU/SplatFormer
- gsplat: https://github.com/nerfstudio-project/gsplat
- Reference rasterizer: https://github.com/graphdeco-inria/diff-gaussian-rasterization

The reference exporter adapts the original renderer's camera/projection setup and uses its independently installed CUDA extension. The original reference code is Copyright (C) 2023 Inria, GRAPHDECO research group. Its applicable license is preserved in `docs/licenses/gaussian-splatting-LICENSE.md`. Installing or using the original extension also carries its own license files.

Representation conventions and source revisions are documented in `docs/reference_protocol.md`. Stock gsplat and other installed dependencies retain their respective licenses. No overall license is assigned to this new repository by this phase.

Phase 2 rendering controls are adapted from NVIDIA GET3D (Copyright (c) 2022 NVIDIA Corporation & affiliates). The NVIDIA Source Code License for GET3D is preserved in `docs/licenses/GET3D-LICENSE.txt` and applies to that adaptation. Fitting losses and topology semantics follow the Inria/Graphdeco-based GaussianCube construction code under the preserved Gaussian-Splatting license. The reference-only simple-knn extension is built separately at revision `f155ec04131cb579f53443a06879d37115f4612f`; it is not a production dependency.

The padding, segmented assignment, and volume activation in `gaussiancube_data/structuralize.py` are adapted from GaussianCube Construction; the original applicable license is retained under `docs/licenses/`. POT and lapjv remain installed dependencies with their own upstream licenses.
