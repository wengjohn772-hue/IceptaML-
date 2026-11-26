"""Select the anomaly detector for the cascade using VALIDATION data only.

Motivation: in the first E2 run, Isolation Forest detected ~1% of attacks at 1% benign FPR.
Candidate benign-trained detectors are compared on the E1 grouped split (seed 0):
  isolation_forest, autoencoder, knn
Selection criterion (fixed before looking at results): recall on VALIDATION attacks at the
cascade's operating point (1% benign FPR, threshold set on validation benign flows), with
validation PR-AUC as tie-breaker. Held-out-family (E2) and temporal (E3) results are not
used for this choice, so the choice does not peek at the test sets.
Test-partition per-family rates are also logged for information only.

Usage: uv run python scripts/run_anomaly_selection.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iceptaml import metrics as M  # noqa: E402
from iceptaml import splits  # noqa: E402
from iceptaml.experiment import load_config, load_prepared  # noqa: E402
from iceptaml.hybrid import threshold_at_fpr  # noqa: E402
from iceptaml.models import Anomaly  # noqa: E402
from iceptaml.preprocessing import Preprocessor  # noqa: E402
from iceptaml.tracking import Run, set_seed  # noqa: E402

CANDIDATES = ["isolation_forest", "autoencoder", "knn"]


def main():
    cfg = load_config()
    seed, fpr = 0, cfg["hybrid"]["added_fpr"]
    set_seed(seed)
    run = Run("anomaly_selection", {**cfg, "candidates": CANDIDATES, "seed": seed,
                                    "criterion": f"val recall @ {fpr} benign FPR; tie-break val PR-AUC"})
    df, feats, _ = load_prepared(cfg)
    sp = splits.random_group(df, seed, cfg["split"]["val_frac"], cfg["split"]["test_frac"])
    tr, va, te = (df.iloc[sp[k]] for k in ("train", "val", "test"))
    pre = Preprocessor(cfg["preprocess"]["corr_threshold"], scale=True, seed=seed).fit(tr[feats])
    Xtr = pre.transform(tr.loc[tr["is_attack"] == 0, feats])
    Xva, Xte = pre.transform(va[feats]), pre.transform(te[feats])
    yva, yte = va["is_attack"].to_numpy(), te["is_attack"].to_numpy()
    out = {}
    for name in CANDIDATES:
        det = Anomaly(name, seed)
        with M.PeakRSS() as prof:
            det.fit(Xtr)
        sva, ste = det.anomaly_score(Xva), det.anomaly_score(Xte)
        thr = threshold_at_fpr(sva[yva == 0], fpr)
        r = {"train_seconds": prof.seconds, "peak_rss_delta_mb": prof.peak_delta_mb,
             "val": {"recall_at_fpr": float((sva[yva == 1] > thr).mean()), "fpr": float((sva[yva == 0] > thr).mean()),
                     "roc_auc": float(roc_auc_score(yva, sva)), "pr_auc": float(average_precision_score(yva, sva)),
                     "per_family": M.recall_by_group(va["family"].to_numpy(), (sva > thr).astype(int), va["family"].to_numpy())},
             "test_info_only": {"per_family": M.recall_by_group(te["family"].to_numpy(), (ste > thr).astype(int), te["family"].to_numpy()),
                                "roc_auc": float(roc_auc_score(yte, ste))}}
        if name == "autoencoder":
            r["epochs_run"], r["es_history"] = det.model_.epochs_run_, det.model_.history_
        out[name] = r
        run.log.info("%s: val recall@%.0f%%FPR=%.4f ROC=%.4f PR=%.4f train=%.0fs | val per family %s", name, fpr * 100,
                     r["val"]["recall_at_fpr"], r["val"]["roc_auc"], r["val"]["pr_auc"], prof.seconds,
                     {k: round(v["flagged_rate"], 3) for k, v in r["val"]["per_family"].items()})
        run.write_json("results.json", out)
    best = max(out, key=lambda k: (round(out[k]["val"]["recall_at_fpr"], 3), out[k]["val"]["pr_auc"]))
    out["selected"] = best
    run.write_json("results.json", out)
    run.log.info("SELECTED: %s", best)


if __name__ == "__main__":
    main()
