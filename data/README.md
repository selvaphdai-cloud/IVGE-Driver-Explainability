# Data (not included)

Only this README is committed; datasets and generated features are excluded. Put the datasets here (or anywhere else) and point `configs/paths.json` to them.
Relative paths in `configs/paths.json` are resolved against the repository root; set `IVGE_PATHS=/path/to/my_paths.json` to
use another file.

| Key in `configs/paths.json` | What it must contain | Used by |
|---|---|---|
| `state_farm_images` | the Kaggle download, unzipped: `driver_imgs_list.csv` and `imgs/train/c0 ... c9/` | step 1 |
| `state_farm_features` | keypoint arrays written by step 1 (`body.npy`, `face.npy`, `hands.npy`, `quality.npy`, `metadata.csv`, ...) | steps 2, 4 |
| `state_farm_folds` | `fold_assignments.csv`, written by `scripts/state_farm/make_folds.py` from `configs/state_farm_fold_drivers.csv` | steps 2, 4 |
| `custom_images` | one sub-folder per class whose name starts with the class code (`c0 - safe driving/`, `c1 - texting right/`, ...) | step 1 |
| `custom_features` | keypoint arrays written by step 1 for the Custom Collected Dataset | step 4 |
| `drive_and_act_zips` | `iccv_openpose_3d.zip` (3D body pose) and `iccv_activities_3s.zip` (3-second activity chunks, official splits) | step 3 |
| `drive_and_act_kinect_color` | Kinect colour videos `<participant>/<recording>.kinect_color.mp4` (only for the illustration frames of Figs 8-10; needs `ffmpeg`) | step 3 |
| `kgnar_benchmark_results` | results folder of the KG-NAR State Farm benchmark (`experiment_summary.csv`, `predictions/`) | Figs 4-5, baseline check |
| `kgnar_repo_results` | `results/state_farm` of the KG-NAR repository (`per_class_fold_metrics.csv`, `robustness/`) | Fig. 5 |

## Driver-disjoint State Farm folds

The paper's five folds (every driver in exactly one test fold) are fixed by the driver lists in
`configs/state_farm_fold_drivers.csv`. `scripts/state_farm/make_folds.py` turns them into `fold_assignments.csv`.
(`--regenerate` re-runs StratifiedGroupKFold with seed 20261101 instead; its output depends on the scikit-learn version,
so the shipped lists are the reference.)

## MediaPipe models used for the released State Farm features

MediaPipe 1.2.0, OpenCV 5.0.0. SHA-256 of the task files:

| File | SHA-256 |
|---|---|
| face landmarker | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| pose landmarker | `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a` |
| hand landmarker | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |

## Privacy

Keep raw images, videos and per-image keypoints out of the repository (`.gitignore` excludes `data/`, `results/`, `logs/`
and `figures/`). Do not redistribute State Farm images or per-image derived data.
