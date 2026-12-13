# Final A123 — verified results (10 Dec 2026)
Same T4 run, 710 observations / 355 groups.

| Method | Accuracy (%) | CER (%) | Mean (ms) | P95 (ms) |
|---|---:|---:|---:|---:|
| native | 57.32 | 38.23 | 8.67 | 9.83 |
| s2_aug_final | 71.83 | 16.19 | 246.24 | 650.38 |
| final | 70.70 | 17.60 | 251.04 | 654.03 |
| symmetric_single | 70.42 | 17.43 | 347.21 | 1221.44 |
| global_only | 66.34 | 35.66 | 143.49 | 218.96 |
| no_verifier | 66.34 | 37.70 | 239.56 | 582.53 |
| exact_only | 70.42 | 17.25 | — | — |
| pairwise_edit | 70.70 | 18.22 | — | — |
| mbr | 66.34 | 37.61 | — | — |

No-verifier timing is nested. Exact-only, pairwise-edit and MBR are same-pool decisions, not separately timed.
See audit/metrics_all.csv for cohort results and audit/paired_contrasts.csv for paired intervals.
All results are exposed-cohort results. Coverage incomplete (3 source groups in 56–100-character bucket).