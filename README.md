# Which Way Is Up? Rotated Photos Silently Hurt Multi-View 3D Foundation Models

Code for the CVIS 2026 paper by Yukun Shi and Minglun Gong (University of Guelph). Paper: [arXiv:2611.31478](https://arxiv.org/abs/2611.31478)

It measures how rotated photos affect five multi-view 3D foundation models (VGGT, π³, Depth Anything 3, MapAnything, VGGT-Ω) on
DTU, ETH3D and Tanks and Temples, and how much three fixes recover (two orientation classifiers and the gravity estimator G3T).
The models run unchanged, for inference only.

## Setup

1. **Model code.** Clone each model at the commit the study used:

   | Model | Repository | Commit |
   |---|---|---|
   | VGGT | github.com/facebookresearch/vggt | 44b3afbd1869d8bde4894dd8ea1e293112dd5eba |
   | VGGT-Ω | github.com/facebookresearch/vggt-omega | 282ec70363edeff59424bf43731658092fba3d37 |
   | π³ | github.com/yyfz/Pi3 | b412c3bd236dfd7686f1e4b48004d5087f2fa093 |
   | Depth Anything 3 | github.com/ByteDance-Seed/Depth-Anything-3 | 3fe327a |
   | MapAnything | github.com/facebookresearch/map-anything | 3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9 |
   | G3T | github.com/g3t-paper/g3t | 193ce19574b73f0778a475ee54aadeb848e86b88 |

   The two orientation classifiers: `orientation_model_v2_0.9882.pth` from github.com/duartebarbosadev/deep-image-orientation-detection
   and `2020-11-16_resnext50_32x4d.pth` from github.com/ternaus/check_orientation (release 0.0.3).
2. **Weights.** Download the model weights to the Hugging Face cache once. The runs read them offline, at the snapshots pinned in
   `rotbench/config.py`.
3. **Python.** One environment for MapAnything and one for everything else (the study used Python 3.11 with torch 2.3.1 for the
   main environment and torch 2.5.1 for MapAnything; both need PyYAML).
4. **Data.** Download DTU, ETH3D (high-resolution multi-view training set, undistorted) and Tanks and Temples (training scenes with
   COLMAP reference poses). The expected folder layout is in `rotbench/data.py`.
5. **Paths.** Fill in `config/paths.yaml` and `config/env.sh`.

## Run

```bash
source config/env.sh
$PY_MAIN gt_orientation.py                    # each photo's true orientation, from the true cameras
$PY_MAIN run_fixes.py --what clf              # the classifiers' decisions
$PY_MAIN run_fixes.py --what g3t              # the gravity estimator's decisions
for m in vggt pi3 da3 omega; do $PY_MAIN run_models.py --model $m; done
$PY_MAPANY run_models.py --model mapany
$PY_MAIN evaluate.py                          # pose accuracy (AUC@30) per model and setting
```

Add `--check portrait` to `run_models.py` for the portrait-first setting. Every run is resumable, and the results go to the output
folder set in `config/paths.yaml`. The study's design (scenes, settings, seeds) is in `config/study.yaml`.

## Licence

MIT ([LICENSE](LICENSE)). The datasets and model weights are not included. They come from their authors under their own licences.

## Citation

```bibtex
@inproceedings{shi2026whichway,
  title     = {Which Way Is Up? Rotated Photos Silently Hurt Multi-View 3D Foundation Models},
  author    = {Shi, Yukun and Gong, Minglun},
  booktitle = {Conference on Vision and Intelligent Systems (CVIS)},
  year      = {2026},
  note      = {arXiv:2611.31478}
}
```
