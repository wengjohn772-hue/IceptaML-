"""E4 - Adaptive detection under changing traffic (day-by-day deployment simulation).

The capture week is replayed in order. Each strategy is evaluated on every later day:

  static       train once on Mon+Tue; never updated                    -> Wed, Thu, Fri
  cumulative   before day d, retrain on ALL labelled days < d           -> Wed, Thu, Fri
  sliding      before day d, retrain on day d-1 only (forgets older)    -> Wed, Thu, Fri

Assumption (stated, not demonstrated): labels for a day become available at the end of that
day (e.g. analyst triage), i.e. a one-day label delay. Each strategy is run with the
supervised classifier alone and with the classifier+anomaly cascade.

Usage: uv run python scripts/run_e4_adaptive.py [--seeds 0]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iceptaml import metrics as M  # noqa: E402
from iceptaml import splits  # noqa: E402
from iceptaml.experiment import fit_eval, load_config, load_prepared  # noqa: E402
from iceptaml.tracking import Run  # noqa: E402

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
EVAL = ["Wednesday", "Thursday", "Friday"]


def plan():
    jobs = [("static", ["Monday", "Tuesday"], EVAL)]
    for d in EVAL:
        i = DAYS.index(d)
        if d != "Wednesday":  # for Wednesday, cumulative == static (Mon+Tue)
            jobs.append(("cumulative", DAYS[:i], [d]))
        jobs.append(("sliding", [DAYS[i - 1]], [d]))
    return jobs


def per_day(scores: pd.DataFrame, res: dict, models: list[str], anomaly: list[str]) -> dict:
    out = {}
    for d, s in scores.groupby("day"):
        y = s["is_attack"].to_numpy()
        row = {}
        for m in models:
            p = s[f"{m}_score"].to_numpy()
            row[m] = M.binary(y, (p >= 0.5).astype(int), p)
            row[m]["per_family_flagged"] = M.recall_by_group(s["family"].to_numpy(), (p >= 0.5).astype(int), s["family"].to_numpy())
        for a in anomaly:
            sc = s[f"{a}_score"].to_numpy()
            pr = (sc > res["models"][a]["threshold"]).astype(int)
            row[a] = M.binary(y, pr, sc)
        if "hybrid_pred" in s:
            for k in ("hybrid", "control"):
                pr = s[f"{k}_pred"].to_numpy().astype(int)
                row[k] = M.binary(y, pr)
                row[k]["per_family_flagged"] = M.recall_by_group(s["family"].to_numpy(), pr, s["family"].to_numpy())
        out[d] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--models", nargs="*", default=["random_forest", "lightgbm"])
    ap.add_argument("--anomaly", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    anomaly = a.anomaly if a.anomaly is not None else [cfg["hybrid"]["anomaly"]]
    run = Run("e4_adaptive", {**cfg, "seeds": a.seeds, "supervised": a.models, "anomaly_models": anomaly,
                              "jobs": plan(), "label_delay_days": 1})
    df, feats, plog = load_prepared(cfg)
    run.write_json("prepare_log.json", plog)
    out = []
    for seed in a.seeds:
        for strat, train_days, test_days in plan():
            tag = f"{strat}_{'+'.join(d[:3] for d in train_days)}_to_{'+'.join(d[:3] for d in test_days)}"
            sp = splits.temporal(df, train_days, test_days, seed, val_frac=cfg["split"]["val_frac"])
            r = fit_eval(df, feats, sp, cfg, seed, run, task="binary", supervised=a.models, anomaly=anomaly,
                         tag=tag, measure_latency=False)
            sc = pd.read_parquet(run.dir / f"scores_{tag}_seed{seed}.parquet")
            r.update({"strategy": strat, "train_days": train_days, "test_days": test_days,
                      "per_day": per_day(sc, r, a.models, anomaly)})
            out.append(r)
            run.write_json("results.json", out)
    run.log.info("done")


if __name__ == "__main__":
    main()
