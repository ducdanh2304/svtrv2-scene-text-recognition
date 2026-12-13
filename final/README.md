# Enhanced SVTRv2 — CS406 Final A123

Final coursework release, 10 December 2026. Scene text recognition on **cropped text images**; not a text detector. This repository is a structured reproduction release of the tested Final A123, not a newly trained or standalone deployment. The authoritative GPU entry point is the original Kaggle notebook below. The historical base and intermediate overlays are intentionally separate to preserve byte-level source locks.

## Method
- Frozen SVTRv2 + StageAdapters A1/A2/A3 (79,648 historically trainable parameters).
- Overlapping crops, geometry stitching, CTC Beam Search and CTC evidence for local edits.
- Whole-image CTC/AR specialist candidates, spatial-first candidate scoring and frozen calibrated fusion.
- Dual-utility verifier: Logistic Regression (exact utility) and Ridge Regression (character utility). Frozen policy fitted previously on P2A, no A123 refit.

## Results (original tested run)
| Method | Accuracy | CER | Latency |
|---|---:|---:|---:|
| Native SVTRv2 | 57.32% | 38.23% | 8.67 ms |
| Final A123 | 70.70% | 17.60% | 251.04 ms |
| Fine-tuning control | 71.83% | 16.19% | 246.24 ms |

710 observations / 355 source groups on T4. Previously inspected cohort, incomplete long-text coverage; no independent generalization or SOTA claim. Latency is warm loaded-crop inference; see `docs/VERIFIED_RESULTS.md`.

## Repository layout
```text
src/final_a123/        exact final integration, policies, tests
runtime/E2E_final/    frozen original base incl. motion and long-text implementation
runtime/r15/          exact backend overlay and R15 runtime
runtime/layers/       D1/D2/D3/D5 and P4B source layers
runtime/r19/          original runtime payload + exact relocation patch
training/            historical adapter/artistic training and P2A acquisition source
notebooks/           GPU-tested notebook and final RunAll with CPU audit
configs/             R19 locks; original runtime configs in runtime/E2E_final/configs
third_party/         historical OpenOCR source archives (reference only)
results/             original GPU archive, frozen runtime and audit tables
scripts/             package checks and source staging
docs/               report, final slides and provenance notes
```

## 1. Verify locally without GPU
Python 3.12 recommended. From repository root:
```bash
python scripts/verify_source.py
python -m pip install -r requirements-audit.txt
python results/audit/verify_release.py results/evidence/CS406_ADAPTER_ABLATION_20261210T101451Z.zip audit_recheck
```
The first command compiles source, checks all package hashes and stages source layers with the original locked runtime hashes. The second audit recomputes metrics from the original result archive; neither command performs new OCR inference.

## 2. Reproduce on Kaggle (tested path)
Use `notebooks/CS406_A123_Final_RunAll.ipynb` (original nine cells preserved plus CPU audit). Select T4 GPU, Internet On, attach the exact **e2e-repo / E2E_repro_v1**, **r19-payload** (included in `runtime/r19/CS406_R19_RUNTIME_PAYLOAD.zip`; upload as input if needed) and **P2A** dataset, then Run All. The expected GPU and audit statuses are `ADAPTER_ABLATION_COMPLETE` and `CPU_RELEASE_AUDIT_PASS`. The notebook verifies input SHA256 and downloads official HierText test and WordArt Test A when absent. See `docs/EXTERNAL_INPUTS.md` for required missing assets. No arbitrary substitute checkpoint.

`run_adapter_ablation.py` is the official evaluation entry point; `final` is A123, `s2_aug_final` is the old control. Do not use legacy `run_ablation.py` to evaluate A123. The default CLI of the old base is not Final A123.

## 3. Read or stage the source
```bash
python scripts/prepare_source.py --work work/source_runtime
```
Source staging is not environment installation: the original notebook still handles assets, local paths, dependencies, GPU preflight and evaluation. `requirements.txt` records the notebook install list, not a complete version-locked environment for every platform. No standalone single-image inference CLI has been GPU-validated for this release.

## 4. Training and policy provenance
`training/experiments/danh_motion_blur/EXP-006_stage-adapters/` is historical adapter training, not a newly executed run. `src/final_a123/fit_spatial.py` implements the two supervised verifier heads, and `final_candidate_policy.json` contains the frozen fitted coefficients. P2A acquisition code is in `training/p2a_data/`. The historical sealed training features and image pixels are not included. The current release did not refit any models.

## Publication
Review third-party licenses and dataset redistribution terms before making the repository public. Keep private benchmark inputs/checkpoints outside Git; use approved external artifacts. No license is assigned on behalf of the group. This release is a source/reproduction package intended for a private repository or a reviewed public release.
