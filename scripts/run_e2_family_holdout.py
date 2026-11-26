"""E2 - Leave-one-attack-family-out (unseen attack generalisation).

For each family F: F is removed from train and validation entirely; the test set is the
normal grouped test partition plus every flow of F. Reported per family:
  * detection rate on the unseen family F  (the generalisation measure)
  * detection rate on known families, FPR on benign test flows
for supervised classifiers, the benign-trained anomaly detector, the cascade and the
matched-FPR control. The unseen attacks still come from the same network and capture
week, so this is a controlled approximation of novel attacks, not a zero-day guarantee.

Usage: uv run python scripts/run_e2_family_holdout.py [--seeds 0] [--families DoS Bot ...]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iceptaml import splits  # noqa: E402
from iceptaml.experiment import fit_eval, load_config, load_prepared  # noqa: E402
from iceptaml.tracking import Run  # noqa: E402

FAMILIES = ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", "Infiltration", "Heartbleed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--families", nargs="*", default=FAMILIES)
    ap.add_argument("--models", nargs="*", default=["logreg", "random_forest", "lightgbm", "xgboost"])
    ap.add_argument("--anomaly", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    anomaly = a.anomaly if a.anomaly is not None else cfg["models"]["anomaly"]
    run = Run("e2_family_holdout", {**cfg, "seeds": a.seeds, "families": a.families, "supervised": a.models,
                                    "anomaly_models": anomaly})
    df, feats, plog = load_prepared(cfg)
    run.write_json("prepare_log.json", plog)
    out = []
    for seed in a.seeds:
        for fam in a.families:
            sp = splits.family_holdout(df, fam, seed, val_frac=cfg["split"]["val_frac"], test_frac=cfg["split"]["test_frac"])
            r = fit_eval(df, feats, sp, cfg, seed, run, task="binary", supervised=a.models, anomaly=anomaly,
                         tag=f"holdout_{fam}", measure_latency=False)
            r["holdout_family"] = fam
            out.append(r)
            run.write_json("results.json", out)
            unseen = {m: v["per_family_flagged"][fam]["flagged_rate"] for m, v in r["models"].items()}
            if "hybrid" in r:
                unseen["hybrid"] = r["hybrid"]["per_family_flagged"][fam]["flagged_rate"]
                unseen["control"] = r["hybrid"]["control_classifier_matched_fpr"]["per_family_flagged"][fam]["flagged_rate"]
            run.log.info("UNSEEN %s detection rate: %s", fam, {k: round(v, 4) for k, v in unseen.items()})
    run.log.info("done")


if __name__ == "__main__":
    main()
