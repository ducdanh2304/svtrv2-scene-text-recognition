# CS406 — Enhanced SVTRv2 / Final A123 frozen handoff
Release evidence: CS406_ADAPTER_ABLATION_20261210T101451Z.zip (Tesla T4, 10 Dec 2026).
This supersedes the 07 Dec S2_AUG frozen handoff for the Adapter coursework variant.
This is a reproduction/source handoff, not a self-contained installable deployment.
External Kaggle inputs, dependencies, model weights and official dataset downloads remain required.

## Entry points
- notebooks/CS406_A123_Final_RunAll.ipynb: all nine original, GPU-tested Audited V2 cells unchanged, plus a new CPU-only audit/report export cell.
- notebooks/Adapter_A123_GPU_tested.ipynb: exact Audited V2 bytes used for the successful run (no added cells).
- source_archives/CS406_Final_Adapter_A123_Audited_Source.zip: exact source overlay, includes original control scripts; use run_adapter_ablation.py, not run_ablation.py.
- evidence/CS406_ADAPTER_ABLATION_20261210T101451Z.zip: original untouched GPU result.
- frozen/: exact policies, backend runtime, audit and observed metrics from the new run.
- audit/: independently recomputed metrics and 10,000-draw grouped bootstrap verification; verify_release.py uses NumPy and Python standard library.
- legacy/: original frozen handoff for historical reference only; source Git bundle for provenance only (main is not the latest A123 integrated runner).

## Reproduce
Kaggle GPU T4, Internet On, same e2e-repo, r19-payload and P2A inputs.
Run All. Required GPU status ADAPTER_ABLATION_COMPLETE, then CPU_RELEASE_AUDIT_PASS.
The GPU archive and CPU audit archive are separately emitted. Do not mix previous runtime or coefficients.
For CPU audit of existing evidence:
  python audit/verify_release.py evidence/CS406_ADAPTER_ABLATION_20261210T101451Z.zip audit/recheck
The existing run already passes CPU audit; GPU rerun is optional for reproduction on same cohort.
The additional CPU cell was syntax checked and the exact audit function executed on existing archive; it has not itself been rerun in Kaggle.
No model training, coefficient refit, data selection changes or new GPU inference were performed while packaging.

## Scope
final = A123 replacing S2_AUG in full-image and spatial recognizer; s2_aug_final = original final rerun.
All other algorithms and coefficients frozen, 710 observations / 355 source groups.
Six arms with latency (no_verifier nested), three same-pool decisions without standalone timing.
Cohort is previously inspected and long-text coverage incomplete. This does not establish an independent official benchmark or formal noninferiority.
Latency: warm synchronized wall clock per loaded RGB crop on T4; excludes loading weights, file I/O, mode-selection RPC, offline scoring.
Both motion models resident. No standalone deployment memory or throughput claim.
Adapter has 79,648 trainable parameters in historical training; 4,823,647 for selective fine-tuning. Do not equate trainable parameter reduction with inference speed.
Results do not establish that Adapter is more accurate than S2_AUG or that all gains are due to Adapter alone.
Use source/metrics from this release to update slide/report; historical reports and ULTIMATE results in legacy are not A123 results.
