"""UNSW-NB15 (Moustafa & Slay, 2015): loading and deterministic preparation.

Uses the official partitioned files ("Training and Testing Sets") from the authors' UNSW
SharePoint. These contain 42 flow features (Argus/Bro derived), `attack_cat` (10 classes incl.
Normal) and the binary `label`. There are no IP/port identifier columns in these files; `id` is
a row counter and is dropped.

The `day` column of the prepared frame holds the official partition ("train" / "test"), so the
generic temporal splitter can reproduce the official split (train/val grouped inside the
official training file; test = the official testing file).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

UNSW_FILES = {"train": "UNSW_NB15_training-set.csv", "test": "UNSW_NB15_testing-set.csv"}
CATEGORICAL = ["proto", "service", "state"]
NON_FEATURES = ["id", "attack_cat", "label"]
# TCP initial sequence numbers: random per connection, carry no behavioural meaning (identifier-like)
IDENTIFIER_LIKE = ["stcpb", "dtcpb"]


def load_unsw_nb15(raw_dir: str | Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    parts = []
    for part, fname in UNSW_FILES.items():
        d = pd.read_csv(raw_dir / fname, encoding="utf-8-sig", low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        d["day"] = part
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    cat = df["attack_cat"].astype(str).str.strip()
    df["label_raw"] = cat
    df["family"] = np.where(cat.str.lower() == "normal", "BENIGN", cat)
    df["is_attack"] = df["label"].astype(int)
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip()
    feats = feature_candidates(df, exclude=())
    num = [c for c in feats if c not in CATEGORICAL]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    return df


def feature_candidates(df: pd.DataFrame, exclude=IDENTIFIER_LIKE) -> list[str]:
    drop = set(NON_FEATURES) | {"day", "label_raw", "family", "is_attack", "fhash"} | set(exclude)
    return [c for c in df.columns if c not in drop]


def prepare_unsw(df: pd.DataFrame, deduplicate: bool = True, exclude=IDENTIFIER_LIKE,
                 cross_partition: str = "keep") -> tuple[pd.DataFrame, list[str], dict]:
    """Deterministic, unfitted cleaning.

    * fhash over the model-visible features;
    * deduplicate (fhash, family) WITHIN each official partition, keeping the first row;
    * cross_partition: "keep" (official test file unchanged), "drop_test" (remove test rows whose
      feature vector also occurs in the training file = leakage-controlled official split), or
      "pool" (deduplicate across both files; used for re-splitting, e.g. family holdout).
    """
    feats = feature_candidates(df, exclude)
    log = {"rows_raw": int(len(df)), "rows_raw_by_partition": df["day"].value_counts().to_dict(),
           "excluded_features": list(exclude), "n_features": len(feats)}
    bad = (df["is_attack"] == 1) != (df["family"] != "BENIGN")
    log["label_attackcat_inconsistent"] = int(bad.sum())
    df = df.loc[~bad].copy()
    df["fhash"] = pd.util.hash_pandas_object(df[feats], index=False).to_numpy()
    if deduplicate:
        key = ["fhash", "family"] if cross_partition == "pool" else ["day", "fhash", "family"]
        n0 = len(df)
        df = df.drop_duplicates(key, keep="first")
        log["dropped_duplicates"] = int(n0 - len(df))
    if cross_partition == "drop_test":
        tr_h = set(df.loc[df["day"] == "train", "fhash"])
        m = (df["day"] == "test") & df["fhash"].isin(tr_h)
        log["dropped_test_rows_seen_in_train"] = int(m.sum())
        df = df.loc[~m]
    df = df.reset_index(drop=True)
    log["rows_final"] = int(len(df))
    log["family_counts_by_partition"] = {p: g["family"].value_counts().to_dict() for p, g in df.groupby("day")}
    return df, feats, log
