# CS406 JOINT-R16-D1: full-pipeline factorization

Instrumentation-only, no model training, no new router. Uses the 64 deterministic train-split development samples in `profile_manifest.json` (8 per condition). The historical cost table includes 528 timed rows, including one empty normalized GT; no labels are used to select the profiling cohort.

## Run
Requires a fully initialized R16B `E2E_final` runtime, including local YAML, checkpoint files, LMDB datasets, the archived backend modules, SCOPE upstream modules, and a working GPU Python environment. This package is NOT a replacement for the original Kaggle bootstrap. Do not run against a raw checkout. Reuse setup cells of R16B (stop before `r16b_live.py`); no need to rerun R16B inference. The add-on notebook embeds the package and discovers the prepared runtime. If more than one runtime exists, set `ROOT` and `PYTHON` explicitly in its code cell.

CLI, from the prepared environment:
```
/path/to/venv/bin/python /path/to/R16D1/run_d1.py --root /path/to/E2E_final --out /kaggle/working/CS406_R16D1_SMOKE --smoke
/path/to/venv/bin/python /path/to/R16D1/run_d1.py --root /path/to/E2E_final --out /kaggle/working/CS406_R16D1_PROFILE
```
Use a new output path each time. Smoke: 4 images; profile: 64 images. Each includes one warmup image (both modes) then one original and one instrumented execution per sample. Order alternates. GPU synchronization around stages adds instrumentation overhead; stage times are diagnostic, not independently additive clean latency. Parent synchronization does not synchronize subprocess GPU work directly; worker requests block for responses. Baseline capture only copies references to evidence arrays before final serialization. No speedup is claimed. Full execution not tested in this container (no CUDA runtime/data/checkpoints).

## Outputs
`profile_blind.jsonl`: original/profiled transcripts, raw candidate order, posterior and evidence tables, per-stage wall time, per-image CTC net cache statistics, WATERec observation cache hits/misses, raw AR score request strings, scores, repeated valid raw-string counts for each exact RGB view, maximum repeated-score difference and unavailable reasons. `summary.json`: aggregate and per-condition timings/counts. `run_lock.json`: runtime source paths and observed asset hashes, exact cohort. `status.json`: explicit completion or partial/failure. ZIP is written in finally after execution starts. Historical candidate or transcript drift is reported, not hidden. Profiled vs clean parity failure stops the run and saves partial results. No GT is exposed to recognition or used for selection.

## Source facts and limitations
- E4 already has per-image exact CTC tensor caching (`efficient_vision.py`), bounded image-local CTC forward scoring (`efficient_ctc.py`), and WATERec observation-state cache (`efficient_cache.py`). Do not count these as novel.
- `waterec_ar_worker.py` returns no score for the entire requested set if native EOS is absent or a requested string exceeds the supported length. A cache that reuses a supported subset on an unsupported expanded set would silently change the algorithm. Raw-string scores must be keyed by observation and scoring contract; full candidate distributions must be recomputed on expanded support, including observed spelling variants and projection changes.
- The current worker batches by candidate length; batch composition may change floating point scores. Repeated raw-score observations are diagnostic, not proof that cross-batch caching preserves output. D2 needs live parity tests before reuse.
- Source files, calibration and R9 lock are checked against the archives; official checkpoint is checked against the R9 source lock. Other configured files have observed hashes recorded; the package does not independently revalidate every external archive or checkpoint against original release bytes. Historical parity is necessary but not sufficient for provenance.
- No new GPU measurements or novelty claims are established by the CPU tests. No independent benchmark, no training, no GT-based selection.

## Tests
`python test_profiler.py` (5 tests): AST equality after stripping instrumentation, per-observation raw-score repeat accounting and unsupported request handling, exception-safe restoration, parity rejection, frozen manifest. Actual neural parity is a separate GPU task.
