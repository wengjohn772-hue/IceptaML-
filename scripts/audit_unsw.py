"""Stage 2 audit of UNSW-NB15 (official training/testing files) -> results/audit/unsw_nb15_audit.json

Checks: provenance hashes, class balance per partition, missing/infinite values, duplicates and
label conflicts, train->test feature-vector overlap, and single-feature shortcut signals.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iceptaml.data import sha256_file  # noqa: E402
from iceptaml.data_unsw import CATEGORICAL, UNSW_FILES, feature_candidates, load_unsw_nb15  # noqa: E402

RAW = ROOT / "data" / "raw" / "unsw_nb15"


def main():
    out: dict = {"files": {f: {"bytes": (RAW / f).stat().st_size, "sha256": sha256_file(RAW / f)}
                           for f in UNSW_FILES.values()}}
    df = load_unsw_nb15(RAW)
    feats_all = feature_candidates(df, exclude=())
    num = [c for c in feats_all if c not in CATEGORICAL]
    out["rows_by_partition"] = df["day"].value_counts().to_dict()
    out["n_features"] = len(feats_all)
    out["family_counts"] = {p: g["family"].value_counts().to_dict() for p, g in df.groupby("day")}
    out["attack_share"] = {p: float(g["is_attack"].mean()) for p, g in df.groupby("day")}
    out["label_attackcat_inconsistent"] = int(((df["is_attack"] == 1) != (df["family"] != "BENIGN")).sum())

    a = df[num].to_numpy()
    out["missing"] = {c: int(v) for c, v in df[feats_all].isna().sum().items() if v}
    out["infinite"] = {c: int(v) for c, v in zip(num, np.isinf(a).sum(0)) if v}
    out["negative_values"] = {c: int(v) for c, v in zip(num, (a < 0).sum(0)) if v}
    out["constant_features"] = [c for c in num if df[c].nunique() <= 1]

    df["fhash"] = pd.util.hash_pandas_object(df[feats_all], index=False).to_numpy()
    dup = {}
    for p, g in df.groupby("day"):
        d = g.duplicated("fhash")
        dup[p] = {"rows": int(len(g)), "duplicate_rows": int(d.sum()), "share": float(d.mean()),
                  "share_by_family": {f: round(float(x), 4) for f, x in g.assign(_d=d).groupby("family")["_d"].mean().items()}}
    out["duplicates_within_partition"] = dup
    nfam = df.groupby("fhash")["family"].nunique()
    conf = nfam[nfam > 1].index
    cm = df["fhash"].isin(conf)
    out["label_conflicts"] = {"vectors": int(len(conf)), "rows": int(cm.sum()),
                              "rows_by_family": df.loc[cm, "family"].value_counts().to_dict()}

    tr_h = set(df.loc[df["day"] == "train", "fhash"])
    te = df[df["day"] == "test"]
    seen = te["fhash"].isin(tr_h)
    out["test_rows_with_vector_in_train"] = {
        "rows": int(seen.sum()), "share": float(seen.mean()),
        "share_by_family": {f: round(float(x), 4) for f, x in te.assign(_s=seen).groupby("family")["_s"].mean().items()}}

    y = df["is_attack"].to_numpy()
    auc = {}
    for c in num:
        x = np.nan_to_num(df[c].to_numpy(), nan=-1.0, posinf=-1.0, neginf=-1.0)
        s = roc_auc_score(y, x)
        auc[c] = round(float(max(s, 1 - s)), 4)
    out["single_feature_auc_top15"] = dict(sorted(auc.items(), key=lambda kv: -kv[1])[:15])
    out["categorical"] = {}
    for c in CATEGORICAL:
        g = df.groupby(c)["is_attack"].agg(["size", "mean"]).sort_values("size", ascending=False)
        out["categorical"][c] = {"n_levels": int(len(g)),
                                 "top_levels": {k: {"n": int(r["size"]), "attack_share": round(float(r["mean"]), 4)}
                                                for k, r in g.head(8).iterrows()}}
    ttl = df.groupby(["sttl"])["is_attack"].agg(["size", "mean"]).sort_values("size", ascending=False).head(8)
    out["sttl_top_values"] = {str(int(k)): {"n": int(r["size"]), "attack_share": round(float(r["mean"]), 4)} for k, r in ttl.iterrows()}

    dst = ROOT / "results" / "audit" / "unsw_nb15_audit.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
