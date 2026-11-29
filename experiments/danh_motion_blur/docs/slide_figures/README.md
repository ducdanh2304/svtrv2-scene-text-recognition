# Slide figures for Danh's motion blur experiments

Open the PNG files directly or insert them into a slide deck. Each is 16:9.

| File | Meaning |
|---|---|
| `01_s2_architecture.png` | S2_AUG trainable blocks in SVTRv2-T/RCTC |
| `02_e2e_ultimate_pipeline.png` | Final Global Spatial-first E2E: S2_AUG is one independent recognizer |
| `03_measured_results.png` | Aggregate word accuracy; S2 and E2E panels use different protocols |
| `04_s2_paired_outcomes.png` | Real paired fixed/broken counts versus B0 |
| `05_adapter_a123_architecture.png` | Separate A1+A2+A3 experiment; not part of the final E2E |
| `06_iiit5k_real_crops_blur.png` | Four real IIIT5K test crops with demonstrative motion blur |
| `07_real_ocr_predictions.png` | Real B0/S2_AUG/A1+A2+A3 predictions on four selected real crops |
| `08_adapter_paper_style_explained.png` | Paper-style view of A1+A2+A3 placement, internal residual block, and real feature changes |
| `09_adapter_manual_calculation.png` | Enlarged adapter block with a six-step hand calculation below |

**Figure 06 is an input illustration, not a per-image recognition result.**
The original crops `test/1002_1.png`, `test/1002_2.png`, `test/101_2.png`,
and `test/101_3.png` and their ground-truth labels come from IIIT5K test data
(public [Kaggle mirror](https://www.kaggle.com/datasets/prathmeshzade/iiit5k-words)).
The blurred versions were generated with the exact `kernel` and `blur` functions
in [`EXP-001/code/motion_blur_aug.py`](../../EXP-001_s2-motion-aug/code/motion_blur_aug.py),
using fixed length fractions 0.08, 0.18, and 0.31765 of each crop's height
and angles 10°, 65°, and 120°. These settings are **for visual illustration**;
they are not asserted to match the final test blur protocol or its mild,
medium, and severe categories. No B0/S2 per-image predictions are shown because
this repository does not publish them.

The aggregate S2 numbers in figures 03 and 04 come from
[`final_accuracy_cer.csv`](../../evidence/final_accuracy_cer.csv) and
[`final_paired_vs_B0.csv`](../../evidence/final_paired_vs_B0.csv).
The E2E numbers and architecture are described in the repository root README,
`E2E_final/src/str_e2e/global_pipeline.py`, and
`E2E_final/reports/global_release/full_benchmark_metrics.csv`.

`make_slides.py` regenerates figures 01–05 with matplotlib.
`make_real_examples.py` regenerates figure 06 from `examples_source/` with
Pillow, NumPy, OpenCV, and the included verbatim
`motion_blur_aug_source.py` from the team's EXP-001 source.

## Figure 07: actual model predictions

The four examples are **selected after inspection**, so they demonstrate
individual behavior and cannot estimate dataset accuracy. All three recognizers
were correct on the original version of each crop. The same fixed illustrative
blur (length `0.31765 × original crop height`, angle `120°`) was then applied
to all three recognizers. Exact predictions and CTC confidence values are in
`selected_demo_predictions.json`.

| Ground truth | B0 on blur | S2_AUG on blur | A1+A2+A3 on blur |
|---|---|---|---|
| GABBANA | GAEBANA | GABBANA | GABBANA |
| BANK | BAZ | BANK | BANZ |
| CHANNEL | CHANNEA | CHANNEL | CHANNEL |
| HERE | HERE | MERE | HERE |

`run_selected_predictions.py` calls the [Danh inference API](../../inference/)
to regenerate this JSON from the exported weights; `make_prediction_demo.py`
regenerates figure 07 from the JSON and original image crops. Run the former
with `--model-dir` pointing to the exported `b0_rctc_state.pt`,
`s2_aug_state.pt`, and `adapter_a123_state.pt`, and `--openocr-root` pointing
to OpenOCR commit `1ccfc6ee6161f7133b192e16af3a9265273997ba`.
The weights were exported from the official B0 checkpoint and the team's
Kaggle dataset version 1 with
[`export_checkpoints.py`](../../inference/scripts/export_checkpoints.py).
The exporter verified SHA256 of both sources and checked every inner entry
of the Kaggle checkpoint archive before strict loading. Model weights are
excluded from this folder, as required by the repository policy.

## Figure 08: feature-level explanation

Panel (a) marks three post-stage adapters in the frozen SVTRv2-T/RCTC model.
Panel (b) expands the exact residual operation implemented in
`inference/model.py`: GroupNorm(1,C), horizontal depthwise convolution 1×5,
1×1 channel reduction, GELU, 1×1 expansion, then addition to the input.
The expansion layer is zero-initialized. The before/after heatmaps are real
mean-absolute feature activations at A1 on the selected IIIT5K `CHANNEL` crop.
Both use the same color scale.

Panel (c) shows the actual model outputs for a fixed illustrative blur of
that crop: B0 `CHANNEA`; A1+A2+A3 `CHANNEL` (ground truth `CHANNEL`).
The three heatmaps show mean absolute adapter changes, `|F'−F|`, averaged
over channels. Each change map is scaled separately for display. The values
33.8%, 24.7%, and 9.3% are **relative L2 feature change**
`||F'−F||₂ / ||F||₂` at A1, A2, and A3; they are not OCR accuracy or pixels
recovered. This one selected example cannot establish which adapter caused
the corrected word or estimate dataset-level performance.

The arrays and checkpoint hashes are in `adapter_feature_maps_channel.npz`
and `adapter_feature_maps_channel_audit.json`.
`capture_adapter_feature_maps.py` regenerates them using the Danh inference
API and the exported weights. `make_adapter_paper_figure.py` regenerates the
PNG from those arrays. No model weights are included here.

## Figure 09: teaching calculation

The upper panel enlarges the adapter block from figure 08 and uses the same
genuine A1 before/after feature maps. The lower panel is a **separate toy
calculation** with an invented one-channel five-position input
`F=[0,0,4,0,0]`, an invented horizontal filter
`k=[0,0.25,0.5,0.25,0]`, invented down/up weights `0.5` and `0.4`,
zero biases, and simplified GroupNorm affine parameters `gamma=1, beta=0`.
It ignores the tiny numerical epsilon to keep the arithmetic readable.
The final `4.09693` is **not** a measured feature from the checkpoint.
In the full model, `F` and `F'` are tensors with the same shape; `4.09693`
is only one scalar at the center of a five-position toy row. The pictured
A1 tensor has shape `1×128×10×28`; each colored heatmap is its channel-mean
absolute magnitude, not the entire tensor. The illustrative filter values
`[0,0.25,0.5,0.25,0]` were chosen for arithmetic, whereas the actual
depthwise 1×5 coefficients are trainable parameters learned from the OCR
training loss. They are not the kernel used to synthesize input motion blur.
`adapter_toy_arithmetic_audit.json` contains the computed intermediate
values; `make_adapter_hand_calculation.py` recomputes and checks them before
drawing the slide.
