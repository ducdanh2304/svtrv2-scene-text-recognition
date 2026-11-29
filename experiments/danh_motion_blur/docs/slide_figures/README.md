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
