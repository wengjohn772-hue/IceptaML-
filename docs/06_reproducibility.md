# Stage 7 — Reproducibility Record

| Item required by the brief | Where it is recorded |
|---|---|
| Dataset version and source | `data/MANIFEST.json` (URL, server Last-Modified date, citations) for CIC-IDS2017 and UNSW-NB15; a copy is saved in every run as `dataset_manifest.json` |
| Dataset hashes | SHA-256 of every raw file, in `data/MANIFEST.json`. `scripts/fetch_data.sh` (CIC-IDS2017) and `scripts/fetch_unsw.sh` (UNSW-NB15) check them |
| Preprocessing configuration | `configs/base.yaml` (`prepare`, `preprocess`), saved per run in `config.json`; row counts at each step in `prepare_log.json` |
| Feature lists | Per run and seed: `results.json → preprocessing.features` (features kept), plus `dropped_constant` and `dropped_correlated` |
| Split strategy | Experiment script docstrings and `docs/03_methodology.md`; split sizes per run in `results.json → sizes`; train ∩ test overlap in `train_test_hash_overlap` |
| Model parameters | `results.json → models.<name>.params` (the full parameter dictionary actually used) |
| Random seeds | `config.json → seeds`, and `seed` in each result. Seeds are passed to every splitter, model, sampler and PyTorch |
| Software and dependency versions | `uv.lock` (full lock); `environment.json` (Python, OS, CPU, RAM, versions of the main packages) |
| Code version | `environment.json → code_sha256`: a hash of `src/`, `scripts/`, `configs/` and `uv.lock` at run time. There are no git commits yet, so `git_commit` shows "HEAD" |
| Results and logs | `results.json`, `run.log`, and `results/pipeline.log` for the full pipeline (all in git). Per-flow test scores `scores_*.parquet` (~200 MB) are kept locally but not in git; re-running an experiment regenerates them |

## Determinism

The same seed and code gave the same metrics in independent runs. For example,
logistic regression in E1 (seed 0) gave F1 = 0.9694 and FPR = 0.0042 both in the
development trial and in the final pipeline.
The E1 multiclass re-run (after the LightGBM fix) also reproduced logistic regression,
RF and XGBoost exactly, across all three seeds.

**Run selection.** `summarize.py` takes each E1 task (binary or multiclass) from the
latest run that contains it. The binary and multiclass results therefore come from two
run directories, each with its own `code_sha256` (listed in `05_results.md` §0).

Exact bit-for-bit reproducibility across *different* hardware or BLAS builds is not
guaranteed. Multi-threaded tree building and floating-point summation order can change
the last digits.

**Timing figures** (training time, latency) depend on the hardware and on system load.
They were measured on the host described in `01_project_audit.md`, with experiments run
one at a time.

## Reproducing all results from scratch

```bash
uv sync
./scripts/fetch_data.sh
uv run pytest -q
uv run python scripts/audit_dataset.py
uv run python scripts/run_anomaly_selection.py
./scripts/run_all.sh          # E1–E5 + results/summary/tables.md

# UNSW-NB15 secondary benchmark (about 1.5 h)
./scripts/fetch_unsw.sh
uv run python scripts/audit_unsw.py
uv run python scripts/run_u_unsw.py --mode official
uv run python scripts/run_u_unsw.py --mode holdout
uv run python scripts/run_u_shift.py
uv run python scripts/summarize.py
```
