"""Split strategies. All return {"train": idx, "val": idx, "test": idx} (positional indices).

* random_group   - stratified by family, grouped by feature-vector hash, so identical
                   vectors never appear on both sides. This is an IN-DISTRIBUTION
                   (known-attack) estimate and is NOT evidence of zero-day detection.
* family_holdout - one attack family is removed from train/val entirely and appears
                   only at test time (unseen-attack generalisation).
* temporal       - train on earlier capture days, test on strictly later days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def _group_strata(df: pd.DataFrame, strat_col: str = "family") -> pd.Series:
    """One stratification label per feature-hash group: its attack family if any member is an
    attack (conflicting groups), else BENIGN. Deterministic (attack families sorted)."""
    t = df[["fhash", strat_col]].copy()
    t["_b"] = t[strat_col] == "BENIGN"
    t = t.sort_values(["fhash", "_b", strat_col], kind="stable").drop_duplicates("fhash")
    return pd.Series(t[strat_col].to_numpy(), index=t["fhash"].to_numpy())


def random_group(df: pd.DataFrame, seed: int, val_frac: float = 0.2, test_frac: float = 0.2,
                 strat_col: str = "family") -> dict[str, np.ndarray]:
    g = _group_strata(df, strat_col)
    keys, strat = g.index.to_numpy(), g.to_numpy()
    k_trval, k_test, s_trval, _ = train_test_split(keys, strat, test_size=test_frac, stratify=strat, random_state=seed)
    k_train, k_val = train_test_split(k_trval, test_size=val_frac / (1 - test_frac), stratify=s_trval, random_state=seed)
    part = pd.Series("train", index=keys)
    part.loc[k_val] = "val"
    part.loc[k_test] = "test"
    assign = part.reindex(df["fhash"].to_numpy()).to_numpy()
    return {p: np.flatnonzero(assign == p) for p in ("train", "val", "test")}


def naive_random(df: pd.DataFrame, seed: int, val_frac: float = 0.2, test_frac: float = 0.2) -> dict[str, np.ndarray]:
    """Row-level stratified split WITHOUT grouping (common in the literature).
    Used only in the ablation that quantifies duplicate-induced optimism; never for headline results."""
    idx = np.arange(len(df))
    y = df["family"].to_numpy()
    trv, te = train_test_split(idx, test_size=test_frac, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=val_frac / (1 - test_frac), stratify=y[trv], random_state=seed)
    return {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)}


def family_holdout(df: pd.DataFrame, holdout: str, seed: int, **kw) -> dict[str, np.ndarray]:
    base = random_group(df, seed, **kw)
    is_ho = (df["family"] == holdout).to_numpy()
    return {
        "train": base["train"][~is_ho[base["train"]]],
        "val": base["val"][~is_ho[base["val"]]],
        # test = the normal test partition + every row of the held-out family
        "test": np.union1d(base["test"], np.flatnonzero(is_ho)),
    }


def temporal(df: pd.DataFrame, train_days: list[str], test_days: list[str], seed: int,
             val_frac: float = 0.2) -> dict[str, np.ndarray]:
    day = df["day"].astype(str).to_numpy()
    tr_mask = np.isin(day, train_days)
    sub = df.loc[tr_mask]
    # train/val inside the training period (grouped + stratified); test strictly later
    pos = np.flatnonzero(tr_mask)
    g = _group_strata(sub)
    k_tr, k_val = train_test_split(g.index.to_numpy(), test_size=val_frac, stratify=g.to_numpy(), random_state=seed)
    in_val = np.isin(sub["fhash"].to_numpy(), k_val)
    return {"train": pos[~in_val], "val": pos[in_val], "test": np.flatnonzero(np.isin(day, test_days))}
