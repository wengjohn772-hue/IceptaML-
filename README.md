# IceptaML

**Development and Experimental Evaluation of an Adaptive Machine Learning Framework for
Network Intrusion Detection and Anomaly Classification.** Final-year research project.

IceptaML is a reproducible experimental framework for flow-based network intrusion
detection. The primary dataset is the corrected CIC-IDS2017; UNSW-NB15 is a secondary
benchmark. It contains:

- leakage-controlled data preparation;
- supervised and anomaly-detection baselines;
- a classifier → anomaly-detector cascade, tested against a matched-false-positive-rate
  control;
- evaluation on unseen attack families, later days of traffic and day-by-day adaptive
  retraining.

## Documentation

| Document | Contents |
|---|---|
| [docs/01_project_audit.md](docs/01_project_audit.md) | Stage 1: repository state, environment, open decisions |
| [docs/02_dataset_audit.md](docs/02_dataset_audit.md) | Stage 2: provenance, label quality, duplicates, leakage, preprocessing decisions |
| [docs/03_methodology.md](docs/03_methodology.md) | Research questions, hypotheses, splits, models, metrics, leakage checklist |
| [docs/05_results.md](docs/05_results.md) | Results, findings, negative results, limitations |
| [docs/06_reproducibility.md](docs/06_reproducibility.md) | What is recorded per run, and how to reproduce it |
| `results/summary/tables.md` | Auto-generated result tables (`scripts/summarize.py`) |

## Quick start

```bash
# 1. environment (Python 3.12/3.13, uv); versions are pinned in uv.lock
uv sync

# 2. data: download + SHA-256 check of the corrected CIC-IDS2017 (≈334 MB zip, 1.1 GB CSV)
./scripts/fetch_data.sh

# 3. tests (leakage-critical components)
uv run pytest -q

# 4. dataset audit  -> results/audit/cicids2017_audit.json
uv run python scripts/audit_dataset.py

# 5. anomaly-detector selection on validation data  -> results/anomaly_selection/
uv run python scripts/run_anomaly_selection.py

# 6. all experiments E1-E5 + summary tables (several hours on 8 CPU cores / 16 GB RAM)
./scripts/run_all.sh

# 7. UNSW-NB15 secondary benchmark (download ~48 MB; about 1.5 h)
./scripts/fetch_unsw.sh
uv run python scripts/audit_unsw.py
uv run python scripts/run_u_unsw.py --mode official
uv run python scripts/run_u_unsw.py --mode holdout
uv run python scripts/run_u_shift.py
uv run python scripts/summarize.py
```

Experiments can also be run individually. For example:

```bash
uv run python scripts/run_e2_family_holdout.py --families Bot --seeds 0 1 2
```

Every run writes to `results/<experiment>/<UTC timestamp>/`:

- `config.json`, `environment.json`, `dataset_manifest.json`, `prepare_log.json`;
- `run.log` and `results.json`;
- per-flow test scores (`scores_*.parquet`), for re-analysis without retraining.

**Hardware note.** Close memory-heavy applications before running. The pipeline needs
about 4–5 GB of RAM at its peak, and a machine without swap can trigger the kernel's
out-of-memory killer.

## Scope

The project covers network-level detection only, using flow features. The wider
autonomous cyber-defence platform is future work.

## Data citations

- I. Sharafaldin, A. Habibi Lashkari, A. A. Ghorbani. *Toward Generating a New Intrusion
  Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018.
- G. Engelen, V. Rimmer, W. Joosen. *Troubleshooting an Intrusion Detection Dataset: the
  CICIDS2017 Case Study.* IEEE Security and Privacy Workshops (WTMC), 2021.
- N. Moustafa, J. Slay. *UNSW-NB15: a comprehensive data set for network intrusion
  detection systems (UNSW-NB15 network data set).* MilCIS 2015.
