# IVGE: keypoint-grounded and intervention-verified LLM explanations for driver monitoring

Code for the manuscript **"Keypoint-grounded and intervention-verified explainable artificial intelligence for driver
monitoring decisions using large language models"** (Selvamani Chandrasekaran, Ramachandran K. I., Adarsh S.; Amrita Vishwa
Vidyapeetham; submitted to *Scientific Reports*).

Driver monitoring systems recognise what a driver is doing (using a phone, drinking, reaching behind) and warn when attention
leaves the road. Large language models (LLMs) can explain such decisions in plain words, but a fluent explanation is not
always true of the model it describes. This repository implements a framework that writes readable explanations for a
**keypoint-based driver activity classifier** and **checks every sentence against that classifier**:

- **KG-NAR** (keypoint-grounded explanation layer) turns body keypoints into body-part groups and pose concepts, recognises
  the activity under participant-disjoint evaluation, and computes **contrastive Shapley values**: how much each body part
  (on Drive&Act, in each third of a 3-second clip) pushed the decision toward the predicted activity rather than the
  runner-up.
- **IVGE** (intervention-verified generative explanation) gives this evidence to a **local LLM** (qwen3.6 or gemma4 through
  Ollama), which writes **typed claims** in a JSON schema. Each claim gets
  - a **narration check**: does it report the evidence the LLM was shown correctly?
  - a **model check**: move the claimed body part to the runner-up class's typical pose and measure how much the decision
    changes (contradicted / negligible / supported / key, with a displacement-matched random null);
  - a **split-conformal threshold** calibrated on held-out participants, which decides acceptance;
  - on Drive&Act, a **movement check** of movement statements against the pose concepts.
- The checks are **validated on cases with known answers**: flipped probes whose edited body part is the known cause,
  planted-reliance classifiers that can use only one body part, and an LLM given keypoints but no model evidence.

The LLM never sees the image, the true label, the participant identity or the known cause of a probe. Its confidence is
never used as evidence: every claim is accepted or rejected by the checks.

<p align="center"><img src="docs/figures/fig01_workflow.png" width="860" alt="Workflow of the framework"></p>

*Fig. 1. Workflow. KG-NAR (steps 2-5) grounds the explanation in body keypoints; IVGE (steps 6-8) gives the evidence to a
local LLM, checks each typed claim against the evidence, against the classifier by intervention and against the pose
concepts, and calibrates the acceptance threshold on held-out participants.*

<p align="center"><img src="docs/figures/fig02_architecture.png" width="860" alt="Architecture of the framework"></p>

*Fig. 2. Architecture: keypoints, body-part groups and pose concepts, the classifier, contrastive evidence, the LLM and the
verifier.*

<p align="center"><img src="docs/figures/fig03_verification.png" width="760" alt="Claim verification and its validation"></p>

*Fig. 3. Claim verification and its validation. (a) Narration check and model check with the matched null and the conformal
threshold. (b) Calibration on probes of held-out participants; validation with probes, planted-reliance classifiers and a
keypoints-only LLM.*

## Datasets

| Dataset | Input to the classifier | Role | Access |
|---|---|---|---|
| **Drive&Act** (Martin et al., ICCV 2019) | 3D body pose (OpenPose 3D), official 3-second mid-level chunks, 3 participant-disjoint splits | main dataset | [www.driveandact.com](https://www.driveandact.com) (research use only). Needed: `iccv_openpose_3d.zip`, `iccv_activities_3s.zip`; Kinect colour videos only for the illustration frames in Figs 8 and 10 |
| **State Farm Distracted Driver Detection** | 2D body, face and hand keypoints (MediaPipe) from the training images; 10 classes, 26 drivers, 5 driver-disjoint folds | replication dataset | [Kaggle competition page](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection) (accept the competition rules, download `imgs.zip` and `driver_imgs_list.csv`). No State Farm images or per-image derived data are redistributed |
| **Custom Collected Dataset** | 2D keypoints (MediaPipe) from dashcam frames recorded by the authors with a different camera | external test of the State Farm models | not public; available from the corresponding author on reasonable request, subject to the consent of the people recorded |

Keypoint extraction uses the official MediaPipe task models: [Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker),
[Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) and
[Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) (MediaPipe 1.2.0; the
SHA-256 hashes of the files used are in [`data/README.md`](data/README.md)). The KG-NAR recognition baselines (Figs 4d and 5)
are read from the companion KG-NAR repository (`<KG-NAR repository URL>`).

<p align="center"><img src="docs/figures/fig04_keypoints_evidence.png" width="760" alt="Classifier inputs and evidence"></p>

*Fig. 4. What the classifier sees: State Farm 2D keypoints (images are not shown under the dataset's rules), Drive&Act 3D
upper-body pose, KG-NAR evidence by class, and participant leakage under random image splits.*

## Inference examples

Each example runs the full pipeline on one input: the classifier's prediction, the KG-NAR evidence the LLM received
(Shapley values in log-odds units; blue favours the prediction, orange the runner-up), the LLM's claims, and the verdict of
every check. In the skeletons, blue marks the first claimed part when it passes the model check and red a part whose claim
was contradicted. Camera frames are shown for illustration only; the model never sees them.

<p align="center"><img src="docs/figures/fig08_inference_drive_and_act.png" width="900" alt="Inference on Drive&Act test clips"></p>

*Fig. 8. Drive&Act test clips, from camera frame to verified explanation, with qwen3.6 claims with and without model
evidence. (a) Talking on phone: all claims pass. (b) Putting on jacket: a correctly narrated claim that the right arm
favours the runner-up is contradicted. (c) Taking off jacket, misclassified as putting on jacket: the verified explanation
attributes the error to the torso.*

<p align="center"><img src="docs/figures/fig09_inference_probe_state_farm.png" width="900" alt="Inference on a Drive&Act probe and on State Farm"></p>

*Fig. 9. (a) Drive&Act probe: a right-arm trajectory from a placing-an-object clip was transplanted into a test clip and the
decision flipped; with KG-NAR evidence the LLM names the edited arm first, with keypoints only its first claim is
contradicted by the model. (b, c) State Farm, keypoints only: a contradicted claim on a correctly classified test image,
and a probe whose right arm was moved by inverse kinematics.*

<p align="center"><img src="docs/figures/fig10_inference_drive_and_act_more.png" width="900" alt="Further Drive&Act test clips"></p>

*Fig. 10. Further Drive&Act test clips: drinking, fastening seat belt, and using the multimedia display.*

<!-- Fig. 13 shows faces from the Custom Collected Dataset. Publish it only after both participants' written consent forms and
     the institutional (ethics) approval or waiver are on file; otherwise remove this block before pushing. -->
<p align="center"><img src="docs/figures/fig13_inference_custom_dataset.png" width="900" alt="Inference on the Custom Collected Dataset"></p>

*Fig. 13. Custom Collected Dataset (new camera; State Farm classifier applied unchanged): (a) a safe-driving frame predicted
as reaching behind, where the decision rests on the image-quality flags; (b) a drinking frame predicted as hair and makeup,
with a contradicted claim; (c) a probe whose right arm was moved toward hair and makeup.*

Main findings (from the manuscript abstract): on Drive&Act the model check ranked the edited body part first in 70-71% of
probes and the 90% conformal sets kept it in 90% of probes; both LLMs reported the evidence correctly in 99% of explanations
but named the edited part first no more often than a fixed template (54%); without the evidence, 21% of the LLM's claims were
false of the model. On State Farm, the matched random comparison cut the acceptance of false claims from 17-26% to 0.2-6.3%.

## Repository layout

```
configs/
  paths.json                     where the datasets are (edit this)
  state_farm_fold_drivers.csv    the paper's five driver-disjoint State Farm folds
  custom_inference_selection.json  examples shown in Fig. 13
  paper_runs/                    evidence lists of the paper's runs (record only; the pipelines write new ones)
src/ivge/
  paths.py        reads configs/paths.json and the logs/*.txt pointers
  feature_utils.py, state_farm.py, custom.py   keypoint features, folds and body-part groups (State Farm, Custom Collected Dataset)
  dna.py          Drive&Act data, body-part x time-window groups, pose predicates and contrastive evidence
  evidence.py     pose predicates and contrastive per-group attributions (2D keypoints)
  pose_edit.py    2D probe edits (two-link inverse kinematics; Drive&Act probes transplant trajectories instead)
  linear.py       portable logistic regression and MLP (plain arrays, load across scikit-learn versions)
  verify.py       model check by intervention with the displacement-matched null
                  (the narration check and claim scoring are in scripts/state_farm/verify_llm_claims.py)
scripts/
  state_farm/     keypoint extraction, folds, classifiers, evidence, probes, conformal sets, planted reliance, scoring
  drive_and_act/  preparation, classifiers, probes, evidence, cause sets, movement check, Kinect frames
  custom_dataset/ external test of the State Farm models on the Custom Collected Dataset
  llm/            Ollama claim generation (prompts v1-v4, d1, d0), KG-NAR template baseline, run scripts
  analysis/       masking ablation (effect-only rule vs matched null)
  figures/        one script per paper figure
pipelines/        01-07: the whole study, in order
docs/             LLM setup, README figures
data/ models/     not committed: datasets, features, MediaPipe task files (see the README in each)
results/ logs/ figures/   created by the pipelines (git-ignored)
```

Every step writes a new timestamped folder `results/<YYYYmmdd_HHMMSS>_<name>/` and never overwrites earlier outputs. The
folder of each step is recorded in a pointer file `logs/<name>.txt`, which later steps read (`ivge.paths.pointer()`).

## Installation

```bash
git clone https://github.com/selvaphdai-cloud/IVGE_Scientific_Reports_GitHub.git
cd IVGE_Scientific_Reports_GitHub
python3 -m venv .venv && source .venv/bin/activate      # Python 3.10 or newer (the paper used 3.10)
pip install -r requirements.txt                          # analysis, verification, figures
pip install -r requirements-extract.txt                  # only for step 1 (keypoint extraction)
pip install -r requirements-llm.txt                      # only for step 5 (LLM runs; also install Ollama)
```

`ffmpeg` is needed only to cut the Drive&Act illustration frames (step 3, last line).

## Configuration

1. Download the datasets (links above) and the three MediaPipe task files into `models/` (`face_landmarker.task`,
   `pose_landmarker.task`, `hand_landmarker.task`; see [`models/README.md`](models/README.md)).
2. Edit [`configs/paths.json`](configs/paths.json) so that each key points to the right folder. The expected contents of
   each folder are listed in [`data/README.md`](data/README.md). Relative paths are resolved against the repository root.

## Running the study

Run the steps in order from the repository root. Steps 1-4 and 6-7 run on CPU; step 5 needs Ollama
([`docs/LLM_SETUP.md`](docs/LLM_SETUP.md)).

```bash
bash pipelines/01_extract_keypoints.sh        # MediaPipe keypoints (State Farm, Custom Collected Dataset) and State Farm folds
bash pipelines/02_state_farm.sh               # classifiers, evidence, probes, cause recovery, conformal sets, planted reliance
bash pipelines/03_drive_and_act.sh            # Drive&Act clips, classifiers, probes, evidence, conformal sets, frames
bash pipelines/04_custom_dataset.sh           # external test with the State Farm models applied unchanged
bash pipelines/05_llm_runs_local.sh all       # LLM explanations (resumable; long: see docs/LLM_SETUP.md)
bash pipelines/06_score_and_summarize.sh      # verify every claim, pool results into the paper's tables
bash pipelines/07_figures.sh                  # all figures into figures/ (PDF and 300-dpi PNG)
```

Single scripts can be run on their own; each prints its usage with `--help`. For example, to explain one evidence file with
one model and check the claims:

```bash
python scripts/llm/llm_generate_claims.py --evidence results/<ts>_evidence_fold0_mlp_v3/evidence.jsonl \
       --model qwen3.6 --prompt v3 --limit 5 --out results/<ts>_evidence_fold0_mlp_v3/llm/qwen3.6_latest_p3.jsonl
python scripts/state_farm/verify_llm_claims.py --evidence results/<ts>_evidence_fold0_mlp_v3/evidence.jsonl \
       --llm results/<ts>_evidence_fold0_mlp_v3/llm/qwen3.6_latest_p3.jsonl --models "$(cat logs/current_mlp_models_out.txt)" \
       --out results/<ts>_evidence_fold0_mlp_v3/llm/qwen3.6_latest_p3_verified_test
```

### Where the paper's numbers come from

| Paper | Produced by |
|---|---|
| Table 8 (recognition) | `build_dna_models.py` (Drive&Act); KG-NAR release, checked by `scripts/state_farm/reproduce_state_farm_baseline.py` (State Farm) |
| Table 10 (effect-only vs calibrated acceptance) | `scripts/analysis/masking_ablation.py` |
| Table 11 (cause recovery, conformal sets) | `eval_probe_cause_recovery.py`, `conformal_cause_sets.py`, `top1_by_score.py`, `dna_cause_sets.py` |
| Tables 12-13 (LLM explanation quality; six LLMs) | `summarize_state_farm_llm.py`, `compare_runs.py`, `summarize_dna_llm.py` |
| Table 14 (with and without KG-NAR evidence) | `summarize_dna_llm.py` (d1 vs d0), `model_check_by_tag.py`, `check_claim_movement.py` |
| Tables 15-16 (Custom Collected Dataset) | `scripts/custom_dataset/*` |
| Figs 1-13 | `scripts/figures/*.py` (one script per figure; `fig4_inference.py` draws Figs 8-10) |

## Reproducibility notes

- **Seeds.** State Farm folds: fixed driver lists (`configs/state_farm_fold_drivers.csv`; originally StratifiedGroupKFold,
  seed 20261101). Evidence and probes: seed 20261128 (State Farm) and 20261203 (Drive&Act). LLM decoding: temperature 0,
  seed 20261128. Bootstrap CIs: 2,000 resamples over test drivers or participants (Custom Collected Dataset: source frames;
  six-model comparison: items). Point estimates reproduce exactly; a few CI bounds can differ by one in the last digit.
- **Versions.** Classifiers, evidence, probes and checks ran in Python 3.10 with scikit-learn 1.7.2; the LLMs ran through
  Ollama on an Apple M3 Pro laptop (36 GB). LLM outputs may differ slightly with other Ollama versions or hardware even at
  temperature 0; the checks themselves are deterministic.
- **Paper runs.** `configs/paper_runs/` lists the result folders of the runs reported in the paper; rerunning the pipelines
  writes new lists to `configs/` and new folders to `results/`.

## Data protection

No dataset images, videos, keypoints or per-image derived data are included. Figures show State Farm inputs as keypoint
skeletons only. Drive&Act frames are shown for illustration as in the paper. Custom Collected Dataset frames (Fig. 13) may be
published only with the participants' written consent and institutional approval. See [`LICENSE_NOTICE.md`](LICENSE_NOTICE.md).

## Citation

See [`CITATION.cff`](CITATION.cff). Bibliographic details and DOI will be added on publication.

## Licence

Not yet selected; see [`LICENSE_NOTICE.md`](LICENSE_NOTICE.md).

## Contact

Selvamani Chandrasekaran, Amrita Vishwa Vidyapeetham, India — c_selvamani@cb.students.amrita.edu
