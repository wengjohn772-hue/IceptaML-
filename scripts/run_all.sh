#!/usr/bin/env bash
# Run the full experimental pipeline sequentially (one experiment at a time to keep
# memory use and timing measurements clean), then build the summary tables.
set -euo pipefail
cd "$(dirname "$0")/.."
run() { echo "=== $(date -u +%FT%TZ) START $*"; uv run python "$@"; echo "=== $(date -u +%FT%TZ) END $1"; }
run scripts/run_e1_in_distribution.py
run scripts/run_e2_family_holdout.py
run scripts/run_e3_temporal.py
run scripts/run_e4_adaptive.py
run scripts/run_e5_ablations.py
run scripts/summarize.py
