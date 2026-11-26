"""E3 - Temporal evaluation and distribution-shift quantification.

Part A (shift measurement, attack labels not used): how much does BENIGN traffic change
across capture days? For each day d != Monday, a LightGBM domain classifier is trained to
separate Monday-benign from day-d-benign flows (grouped 50/50 split). ROC-AUC 0.5 = no
detectable shift; 1.0 = fully separable. Per-feature population stability index (PSI) is
also reported.

Part B (temporal generalisation): train on Mon-Wed, test on Thu-Fri. Every attack family in
Thu-Fri (WebAttack, Infiltration, Bot, PortScan, DDoS) is absent from training, and benign
traffic comes from later days, so this combines novel attacks with natural drift.

Usage: uv run python scripts/run_e3_temporal.py [--seeds 0 1 2]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iceptaml import splits  # noqa: E402
from iceptaml.experiment import fit_eval, load_config, load_prepared  # noqa: E402
from iceptaml.preprocessing import Preprocessor  # noqa: E402
from iceptaml.tracking import Run  # noqa: E402

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    q = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return 0.0
    q[0], q[-1] = -np.inf, np.inf
    r = np.histogram(ref, q)[0] / len(ref) + 1e-6
    c = np.histogram(cur, q)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))


def shift_analysis(df, feats, cfg, seed, log, ref_day="Monday", days=None):
    """Benign shift of each `days` value relative to `ref_day` (domain classifier AUC + PSI)."""
    from lightgbm import LGBMClassifier
    ben = df[df["is_attack"] == 0]
    day = ben["day"].astype(str)
    rng = np.random.default_rng(seed)
    out = {}
    ref = ben[day == ref_day]
    for d in (DAYS[1:] if days is None else days):
        cur = ben[day == d]
        n = min(len(ref), len(cur), 150_000)
        a = ref.iloc[rng.choice(len(ref), n, replace=False)]
        b = cur.iloc[rng.choice(len(cur), n, replace=False)]
        pair = pd.concat([a, b], ignore_index=True)
        y = np.r_[np.zeros(n), np.ones(n)]
        # grouped split: a vector seen on both days cannot sit in both train and test
        keys = pd.unique(pair["fhash"])
        test_keys = rng.choice(keys, size=len(keys) // 2, replace=False)
        te = pair["fhash"].isin(test_keys).to_numpy()
        pre = Preprocessor(cfg["preprocess"]["corr_threshold"]).fit(pair.loc[~te, feats])
        Xtr, Xte = pre.transform(pair.loc[~te, feats]), pre.transform(pair.loc[te, feats])
        clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=8,
                             random_state=seed).fit(Xtr, y[~te])
        auc = roc_auc_score(y[te], clf.predict_proba(Xte)[:, 1])
        Xa, Xb = pre.transform(a[feats]), pre.transform(b[feats])
        psis = {f: psi(Xa[:, i], Xb[:, i]) for i, f in enumerate(pre.feature_names_)}
        out[d] = {"domain_classifier_auc": float(auc), "n_per_day": int(n),
                  "psi_mean": float(np.mean(list(psis.values()))),
                  "n_features_psi_gt_0.25": int(sum(v > 0.25 for v in psis.values())),
                  "n_features": len(psis), "psi_top10": dict(sorted(psis.items(), key=lambda kv: -kv[1])[:10])}
        log.info("benign shift %s->%s: domain AUC=%.4f, mean PSI=%.3f, #PSI>0.25=%d/%d", ref_day, d, auc,
                 out[d]["psi_mean"], out[d]["n_features_psi_gt_0.25"], len(psis))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--models", nargs="*", default=["logreg", "random_forest", "lightgbm", "xgboost"])
    ap.add_argument("--anomaly", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    anomaly = a.anomaly if a.anomaly is not None else cfg["models"]["anomaly"]
    run = Run("e3_temporal", {**cfg, "seeds": a.seeds, "supervised": a.models, "anomaly_models": anomaly,
                              "train_days": DAYS[:3], "test_days": DAYS[3:]})
    df, feats, plog = load_prepared(cfg)
    run.write_json("prepare_log.json", plog)
    run.write_json("shift_analysis.json", shift_analysis(df, feats, cfg, a.seeds[0], run.log))
    out = []
    for seed in a.seeds:
        sp = splits.temporal(df, DAYS[:3], DAYS[3:], seed, val_frac=cfg["split"]["val_frac"])
        r = fit_eval(df, feats, sp, cfg, seed, run, task="binary", supervised=a.models, anomaly=anomaly,
                     tag="mon-wed_to_thu-fri", measure_latency=False)
        out.append(r)
        run.write_json("results.json", out)
    run.log.info("done")


if __name__ == "__main__":
    main()
