"""Feature preprocessing. Every data-dependent step is fitted on TRAINING rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SENTINEL = -1.0  # rate/IAT features are undefined (0/0, x/0) for zero-duration or single-packet flows
MAX_CATEGORIES = 20  # per categorical column: most frequent TRAINING levels kept; the rest -> "other"


def _clean(X: pd.DataFrame) -> np.ndarray:
    a = X.to_numpy(dtype=np.float64, copy=True)
    a[~np.isfinite(a)] = SENTINEL  # fixed rule, not fitted -> no leakage
    return a


def signed_log1p(a: np.ndarray) -> np.ndarray:
    return np.sign(a) * np.log1p(np.abs(a))


class Preprocessor:
    """inf/NaN -> sentinel; drop train-constant and train-redundant features; optional scaling.

    scale=True applies signed log1p then standardisation (used for linear and
    distance/isolation-based models; tree ensembles are monotone-invariant and use raw values).

    Non-numeric columns (e.g. UNSW-NB15 proto/service/state) are one-hot encoded. The vocabulary
    (up to MAX_CATEGORIES most frequent levels per column) is learned from TRAINING rows only;
    unseen or rare levels map to an "other" indicator. Datasets with only numeric columns
    (CIC-IDS2017) are unaffected.
    """

    def __init__(self, corr_threshold: float | None = 0.99, scale: bool = False,
                 corr_sample: int = 200_000, seed: int = 0):
        self.corr_threshold = corr_threshold
        self.scale = scale
        self.corr_sample = corr_sample
        self.seed = seed

    def _expand(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.cat_levels_:
            return X
        parts = [X.drop(columns=list(self.cat_levels_))]
        for c, levels in self.cat_levels_.items():
            v = X[c].astype(str).to_numpy()
            oh = {f"{c}={lv}": (v == lv).astype(np.float32) for lv in levels}
            oh[f"{c}=other"] = (~np.isin(v, levels)).astype(np.float32)
            parts.append(pd.DataFrame(oh, index=X.index))
        return pd.concat(parts, axis=1)

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        self.input_columns_ = list(X.columns)
        cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.cat_levels_ = {c: X[c].astype(str).value_counts().index[:MAX_CATEGORIES].tolist() for c in cats}
        X = self._expand(X)
        a = _clean(X)
        cols = list(X.columns)
        keep = [i for i in range(a.shape[1]) if np.ptp(a[:, i]) > 0]
        self.dropped_constant_ = [cols[i] for i in range(len(cols)) if i not in keep]

        self.dropped_correlated_ = []
        if self.corr_threshold is not None:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(a), size=min(self.corr_sample, len(a)), replace=False)
            c = np.abs(np.corrcoef(a[np.ix_(idx, keep)], rowvar=False))
            c = np.nan_to_num(c)
            kept: list[int] = []
            for j in range(len(keep)):  # greedy: keep a feature unless it duplicates an earlier kept one
                if any(c[j, k] > self.corr_threshold for k in kept):
                    self.dropped_correlated_.append(cols[keep[j]])
                else:
                    kept.append(j)
            keep = [keep[j] for j in kept]

        self.keep_idx_ = np.array(keep)
        self.feature_names_ = [cols[i] for i in keep]
        if self.scale:
            self.scaler_ = StandardScaler().fit(signed_log1p(a[:, self.keep_idx_]))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if list(X.columns) != self.input_columns_:
            raise ValueError("column mismatch between fit and transform")
        a = _clean(self._expand(X))[:, self.keep_idx_]
        if self.scale:
            a = self.scaler_.transform(signed_log1p(a))
        return a.astype(np.float32)

    def summary(self) -> dict:
        return {"n_in": len(self.input_columns_), "n_out": len(self.feature_names_),
                "categorical_levels": self.cat_levels_,
                "dropped_constant": self.dropped_constant_, "dropped_correlated": self.dropped_correlated_,
                "features": self.feature_names_, "scaled": self.scale}
