"""E1 - In-distribution (known-attack) baselines.

Split: group-aware stratified random split 60/20/20 on the deduplicated dataset.
Tasks: binary (benign vs attack) and multiclass (attack family).
This estimates performance on attack types SEEN during training; it is not a
zero-day/generalisation result (see E2-E4).

Usage: uv run python scripts/run_e1_in_distribution.py [--seeds 0 1 2] [--task binary multiclass]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iceptaml import splits  # noqa: E402
from iceptaml.experiment import fit_eval, load_config, load_prepared  # noqa: E402
from iceptaml.tracking import Run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--task", nargs="*", default=["binary", "multiclass"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    seeds = a.seeds if a.seeds is not None else cfg["seeds"]
    run = Run("e1_in_distribution", {**cfg, "seeds": seeds, "tasks": a.task})
    df, feats, plog = load_prepared(cfg)
    run.write_json("prepare_log.json", plog)
    out = []
    for seed in seeds:
        sp = splits.random_group(df, seed, cfg["split"]["val_frac"], cfg["split"]["test_frac"])
        for task in a.task:
            r = fit_eval(df, feats, sp, cfg, seed, run, task=task, hybrid=(task == "binary"),
                         anomaly=None if task == "binary" else [], tag=task)
            out.append(r)
            run.write_json("results.json", out)
    run.log.info("done")


if __name__ == "__main__":
    main()
