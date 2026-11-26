"""Stage 2 - Dataset validation for CIC-IDS2017 (corrected).

Produces results/audit/cicids2017_audit.json (all numbers quoted in
docs/02_dataset_audit.md come from this file).

Usage: uv run python scripts/audit_dataset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from iceptaml.data import (  # noqa: E402
    IDENTIFIER_COLUMNS,
    feature_candidates,
    load_cicids2017_raw,
    sha256_file,
)

RAW = ROOT / "data/raw/cicids2017_corrected"
OUT = ROOT / "results/audit"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rep: dict = {}
    rep["files"] = {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
                    for p in sorted(RAW.glob("*")) if p.suffix in {".csv", ".zip"}}

    df = load_cicids2017_raw(RAW, ROOT / "data/interim")
    feats = feature_candidates(df, include_port=True)
    X = df[feats]
    rep["shape"] = {"rows": int(len(df)), "raw_columns": int(len(df.columns)), "numeric_feature_candidates": len(feats)}
    rep["rows_per_day"] = {str(k): int(v) for k, v in df["day"].value_counts(sort=False).items()}
    rep["time_range_per_day"] = {str(d): [str(g.min()), str(g.max())] for d, g in df.groupby("day", observed=True)["timestamp"]}

    # ---- label distribution
    rep["label_raw_counts"] = df["label_raw"].value_counts().to_dict()
    rep["family_counts_attempted_as_benign"] = (
        df.loc[~df["attempted"], "family"].value_counts().to_dict() | {"BENIGN": int((df["family"].eq("BENIGN") | df["attempted"]).sum())}
    )
    rep["attempted_total"] = int(df["attempted"].sum())
    rep["attack_ratio_excl_attempted"] = float(((df["is_attack"] == 1) & ~df["attempted"]).mean())
    rep["label_by_day"] = {str(d): g.value_counts().to_dict() for d, g in df.groupby("day", observed=True)["label_raw"]}
    rep["attack_time_windows"] = {
        lab: [str(g.min()), str(g.max())]
        for lab, g in df.loc[df["is_attack"] == 1].groupby("label_raw")["timestamp"]
    }

    # ---- missing / infinite / negative values
    arr = X.to_numpy(dtype=np.float64)
    nan = np.isnan(arr).sum(0)
    inf = np.isinf(arr).sum(0)
    neg = (arr < 0).sum(0)
    rep["missing_values"] = {c: int(n) for c, n in zip(feats, nan) if n}
    rep["infinite_values"] = {c: int(n) for c, n in zip(feats, inf) if n}
    rep["negative_values"] = {c: int(n) for c, n in zip(feats, neg) if n}
    rep["rows_with_nan_or_inf"] = int((np.isnan(arr) | np.isinf(arr)).any(1).sum())
    rep["identifier_missing"] = {c: int(df[c].isna().sum()) for c in IDENTIFIER_COLUMNS}

    # ---- constant columns
    nunique = X.nunique(dropna=False)
    rep["constant_columns"] = [c for c in feats if nunique[c] <= 1]

    # ---- duplicates (computed on model features only, i.e. what a model sees)
    model_feats = [c for c in feature_candidates(df, include_port=False) if c not in rep["constant_columns"]]
    h = pd.util.hash_pandas_object(df[model_feats], index=False)
    dup_feat = h.duplicated(keep="first")
    rep["duplicates"] = {
        "exact_duplicate_rows_all_columns": int(df.drop(columns=["timestamp"]).duplicated().sum()),
        "duplicate_feature_vectors_excl_port": int(dup_feat.sum()),
        "duplicate_feature_vectors_pct": float(dup_feat.mean() * 100),
        "unique_feature_vectors": int((~dup_feat).sum()),
    }
    tmp = pd.DataFrame({"h": h, "fam": df["family"].where(~df["attempted"], "BENIGN"), "lab": df["label_raw"], "day": df["day"].astype(str)})
    fam_per_hash = tmp.groupby("h")["fam"].nunique()
    conflict_h = fam_per_hash[fam_per_hash > 1].index
    conflict_rows = tmp[tmp["h"].isin(conflict_h)]
    rep["duplicates"]["feature_vectors_with_conflicting_family"] = int(len(conflict_h))
    rep["duplicates"]["rows_involved_in_conflicts"] = int(len(conflict_rows))
    rep["duplicates"]["conflict_rows_by_label"] = conflict_rows["lab"].value_counts().to_dict()
    rep["duplicates"]["dup_rate_by_label_pct"] = (
        tmp.assign(d=dup_feat).groupby("lab")["d"].mean().mul(100).round(2).to_dict()
    )
    days_per_hash = tmp.groupby("h")["day"].nunique()
    rep["duplicates"]["feature_vectors_spanning_multiple_days"] = int((days_per_hash > 1).sum())

    # ---- identifier / shortcut leakage diagnostics
    att = df[(df["is_attack"] == 1) & ~df["attempted"]]
    rep["leakage"] = {
        "top_src_ip_per_family": {f: g["Src IP"].value_counts(normalize=True).head(3).round(4).to_dict() for f, g in att.groupby("family")},
        "top_dst_ip_per_family": {f: g["Dst IP"].value_counts(normalize=True).head(3).round(4).to_dict() for f, g in att.groupby("family")},
        "top_dst_port_per_family": {f: {str(int(k)): v for k, v in g["Dst Port"].value_counts(normalize=True).head(3).round(4).items()} for f, g in att.groupby("family")},
        "benign_share_of_attacker_src_ips": {},
    }
    attacker_ips = set(att["Src IP"].value_counts().head(5).index)
    ben = df[df["family"].eq("BENIGN") & ~df["attempted"]]
    for ip in attacker_ips:
        rep["leakage"]["benign_share_of_attacker_src_ips"][ip] = int((ben["Src IP"] == ip).sum())

    # Univariate separability: any single feature with AUC ~1 is a red flag for leakage.
    rng = np.random.default_rng(0)
    samp = rng.choice(len(df), size=min(400_000, len(df)), replace=False)
    y = df["is_attack"].to_numpy()[samp] * (~df["attempted"].to_numpy()[samp])
    uni = {}
    for c in feats:
        v = np.nan_to_num(df[c].to_numpy(dtype=np.float64)[samp], nan=0, posinf=1e12, neginf=-1e12)
        if np.unique(v).size < 2:
            continue
        a = roc_auc_score(y, v)
        uni[c] = round(float(max(a, 1 - a)), 4)
    rep["univariate_auc_top15"] = dict(sorted(uni.items(), key=lambda kv: -kv[1])[:15])

    # ---- redundancy (Pearson |r| > 0.99 on a sample, constant cols excluded)
    s = df.iloc[samp][model_feats].replace([np.inf, -np.inf], np.nan).astype(np.float64)
    corr = s.corr().abs()
    pairs = [(a, b, round(float(corr.loc[a, b]), 5)) for i, a in enumerate(model_feats) for b in model_feats[i + 1:]
             if corr.loc[a, b] > 0.99]
    rep["highly_correlated_pairs_gt_0.99"] = pairs

    (OUT / "cicids2017_audit.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps({k: rep[k] for k in ["shape", "duplicates", "constant_columns", "infinite_values", "missing_values", "negative_values", "univariate_auc_top15"]}, indent=1, default=str))
    print("correlated pairs:", len(pairs))
    print("leakage:", json.dumps(rep["leakage"], indent=1))


if __name__ == "__main__":
    main()
