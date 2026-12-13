# R16-D3 — Structural evidence-conditioned local hypothesis expansion

Research pilot, not a validated speedup or novel method claim. Preserve D2-Both, frozen experts, R9, calibration and all full-image candidates. On multi-view images only, test whether local CTC beam expansions can be avoided without changing the local winner or raw-string event sets used by projected global candidate scoring.

## Protocol
- Exact original R16 source and checkpoints; D2-Both for all four timing arms.
- Original R16 train (395 image-condition records), validation (133), no R16B evaluation or model selection. Source groups and RGB hashes disjoint.
- Capture full and seed-only local mixtures on train. Seed scoring is independently requested to preserve worker EOS support. Training target is structural change in local winner OR raw variant set for any full-path projected candidate. No GT in features or fit. This is a retrospective full-path necessity label, not a proof of safe simultaneous pruning on novel images.
- Conservative logistic gate using normalized CTC entropy, peak/margin, greedy/nomination agreement, geometry. Grouped 5-fold OOF on train; choose strict skip region with zero observed missed positives; refit on train. OOF threshold transfer to refit is not guaranteed; insufficient support falls back to full beam.
- Validation interventions: original D2-Both baseline; skip all eligible local beams (fallback if no supported candidate); exact normalized consensus gate; learned structural gate. Single-view path is preserved. No threshold selection on validation, no holdout claim.
- Smoke first: original vs capture and always-expand fallback parity, actual multi-view path and both control paths. Full run repeats smoke, captures all training records, freezes gate, evaluates four arms on 133 validation images. Ground truth is joined only after the prediction seal; label normalization matches R16. Per-source-group bootstrap. Baseline history parity is recorded, not silently assumed. Training capture is instrumented and its timing must not be used as a speed claim. Validation end-to-end times include feature computation and existing D2 reuse.
- Outputs: raw train/view records, frozen policy, blind validation, metric tables, paired CIs, source/asset locks, partial archive on exceptions. GPU not executed locally. CPU synthetic tests and exact archived class patch compilation are not neural parity.

## How to run
Import standalone notebook, attach e2e-repo, GPU T4, Internet On, Run All. No old notebook evaluation or extra zip upload. Download D3_SMOKE and D3_COMPLETE/PARTIAL archive. If fit falls back to full, report it, do not tune on validation. If quality drops or no speedup, analyze loss of candidate coverage and gate false negatives before expanding experiments.
