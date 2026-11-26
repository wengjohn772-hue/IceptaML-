# Stage 1 — Project Audit

*Audit date: 2026-11-23. Last updated 2026-11-26, after the CIC-IDS2017 pipeline and the UNSW-NB15 benchmark.*

## 1. Repository state at the start of the project

The brief asked for work to continue from an existing repository. The audit found that
`IceptaML/` was **empty**: no source code, notebooks, datasets, experiment outputs or
documentation. A search of the author's home directory for CIC-IDS2017, UNSW-NB15,
intrusion-detection or IceptaML material found **no earlier implementation**. The
project was therefore started from a clean state. No earlier architecture existed to
preserve, so no existing work was replaced or duplicated.

## 2. Execution environment

| Item | Value |
|---|---|
| Host | Linux (Parrot OS 7.1), 8 logical CPUs, 16 GB RAM, no GPU, no swap |
| Python | 3.13.14, isolated `uv` virtual environment (`.venv`), versions pinned in `uv.lock` |
| Key libraries | scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1 (CPU build), PyTorch 2.15.0 (CPU), pandas 3.1.1, NumPy 2.5.4, pyarrow 26.0.1 |

Every run also records its exact versions in `results/<experiment>/<run>/environment.json`.

**Practical constraint.** The 16 GB host is shared with the IDE and browser, and there is
no swap. During development, other applications left about 1 GB free and an experiment
had to be stopped to avoid the kernel's out-of-memory killer. Experiments are therefore
run one at a time, with other applications closed.

## 3. Implementation stage (current)

| Stage | Status |
|---|---|
| 1 Project audit | Done (this document) |
| 2 Dataset validation | Done for CIC-IDS2017 (corrected) — `docs/02_dataset_audit.md`. UNSW-NB15 is waiting for a manual download |
| 3 Baselines | Done: LR, RF, LightGBM, XGBoost; anomaly baselines Isolation Forest, autoencoder, k-NN distance (E1) |
| 4 Proposed method | Done: LightGBM → k-NN cascade, compared with a matched-FPR control in E1–E4 |
| 5 Generalisation | Done: family holdout (E2), temporal + shift analysis (E3), adaptive replay (E4) |
| 6 Evaluation | Done: results and hypothesis verdicts in `docs/05_results.md`; tables in `results/summary/tables.md` |
| 7 Reproducibility | Done: dataset hashes, configs, seeds, environment capture, run logs, saved scores (`docs/06_reproducibility.md`) |
| Secondary benchmark (UNSW-NB15) | Done: audit (`02_dataset_audit.md` Part B); U1 official split, U2 family holdout and shift analysis (`05_results.md` §7) |

## 4. Repository layout

```
configs/base.yaml            single source of experiment configuration
data/MANIFEST.json           dataset provenance + SHA-256 hashes
scripts/fetch_data.sh        download + hash verification
scripts/audit_dataset.py     Stage 2 audit  -> results/audit/
scripts/run_e1..e5_*.py      experiments    -> results/<exp>/<UTC timestamp>/
scripts/summarize.py         tables/figures -> results/summary/
src/iceptaml/
  data.py           loading, day-first timestamp parsing, label/family mapping
  data_unsw.py      UNSW-NB15 loading and deterministic preparation
  prepare.py        deterministic cleaning + deduplication (nothing fitted)
  preprocessing.py  train-only fitted feature filtering and scaling
  splits.py         grouped random, family-holdout, temporal, naive (ablation only)
  models.py         baseline + anomaly model factory (LR, RF, LightGBM, XGBoost, IF, autoencoder, k-NN)
  hybrid.py         proposed cascade + matched-FPR control
  metrics.py        metrics, latency, memory, model size
  experiment.py     shared fit/calibrate/evaluate routine with leakage guard
  tracking.py       per-run config, environment, logging
tests/test_core.py   unit tests for leakage-critical components
```

## 5. Unresolved technical and research decisions

| # | Decision | Current choice | Status |
|---|---|---|---|
| D1 | Primary dataset version | Corrected CIC-IDS2017 (Engelen et al., 2021) | Decided (author, 2026-11-23) |
| D2 | Secondary benchmark | UNSW-NB15 official training/testing CSVs, downloaded from the official UNSW page's public SharePoint folder (`scripts/fetch_unsw.sh`). Full 2.54 M-record CSVs not used | Decided (2026-11-26) |
| D3 | Treatment of "– Attempted" flows | Relabelled as BENIGN; sensitivity tested in E5 | Decided, with an ablation |
| D4 | Destination port as a feature | Excluded (shortcut risk); tested in E5 | Decided, with an ablation |
| D5 | Hyperparameters | Fixed a priori (no tuning on test). One stability fix: LightGBM multiclass uses `min_child_weight=1`, because training diverged under balanced class weights (diagnosed on validation; see `05_results.md` §2.2). No other tuning | Decided; validation-based tuning is future work |
| D6 | Anomaly-detector choice | k-NN distance to benign reference flows, selected on E1 validation over Isolation Forest and an autoencoder (`03_methodology.md` §4.2) | Decided (2026-11-24) |
| D7 | Label delay in adaptive experiments | Labels assumed available one day later | Assumption, stated in E4 |
