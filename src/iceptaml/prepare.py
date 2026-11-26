"""Deterministic, label-independent dataset preparation (applied before any split).

Nothing here is *fitted*: every rule is a fixed function of a single row or an
exact-duplicate check, so it cannot leak test information into training.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .data import apply_attempted_policy, feature_candidates


@dataclass
class PrepareConfig:
    attempted_policy: str = "benign"      # benign | drop | attack
    deduplicate: bool = True              # drop repeated (feature vector, family) pairs
    include_port: bool = False            # ablation only (shortcut-learning risk)
    drop_negative_duration: bool = True   # physically impossible -> measurement artefact


def prepare(df: pd.DataFrame, cfg: PrepareConfig) -> tuple[pd.DataFrame, list[str], dict]:
    log: dict = {"config": asdict(cfg), "rows_in": int(len(df))}
    df = apply_attempted_policy(df, cfg.attempted_policy)
    log["rows_after_attempted_policy"] = int(len(df))

    if cfg.drop_negative_duration:
        bad = df["Flow Duration"] < 0
        log["dropped_negative_duration"] = int(bad.sum())
        df = df.loc[~bad]

    feats = feature_candidates(df, include_port=cfg.include_port)
    # 64-bit hash of the model-visible feature vector: used for deduplication and as the
    # group id in splitting, so identical vectors never straddle train and test.
    df = df.assign(fhash=pd.util.hash_pandas_object(df[feats], index=False).to_numpy())

    if cfg.deduplicate:
        before = len(df)
        # keep the earliest occurrence so temporal experiments see the first appearance
        df = df.sort_values("timestamp", kind="stable").drop_duplicates(["fhash", "family"], keep="first")
        log["dropped_duplicates"] = int(before - len(df))

    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    log["rows_out"] = int(len(df))
    log["family_counts"] = df["family"].value_counts().to_dict()
    log["n_features_candidate"] = len(feats)
    return df, feats, log


def class_balance(y: np.ndarray) -> dict:
    vals, cnt = np.unique(y, return_counts=True)
    return {str(v): int(c) for v, c in zip(vals, cnt)}
