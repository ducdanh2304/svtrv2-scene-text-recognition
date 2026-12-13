# Packaging validation (13 Dec 2026)

Performed in CPU environment, using original source and recorded GPU evidence:
- Original R19 ZIP SHA256 and all 9 member hashes: PASS.
- Exact relocated run_r19.py SHA256: PASS.
- Source staging: all 34 locked runtime files match historical previous_runtime_lock.json.
- Python compilation: PASS (163 modules).
- Independent recorded archive audit: CPU_RELEASE_AUDIT_PASS, 710 observations, 355 source groups, 10,000 grouped bootstrap draws.
- Original CPU fixtures executed on staged source: test_fit_spatial.py, test_spatial_native.py, test_ablation_backend.py, test_ablation_infer.py, test_capture_memory.py, test_adapter_hooks.py: all PASS.

No new GPU inference, full training rerun or GitHub push performed. CPU fixtures test source/control flow, not live neural parity. The original GPU run remains the performance evidence.

Git staging QA: the historical base ignored `research_upstream/`; repository-only ignore rules were adjusted to track all frozen code, while source staging restores the exact original ignore file. No algorithm changes.
