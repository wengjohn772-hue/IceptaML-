"""Model factory with a uniform interface.

Supervised models: fit(X, y) / predict_proba(X).
Anomaly models: fit on BENIGN training rows only; anomaly_score(X) (higher = more anomalous).

Class weighting rule (single, documented rule for all supervised models):
* binary task      -> unweighted (benign:attack ~ 3:1 after dedup; threshold-free metrics reported)
* multiclass task  -> 'balanced' sample weights (family ratio up to ~10^5:1)

TASK_PARAMS: with balanced weights the per-flow weight ranges from ~0.13 (BENIGN) to ~1.6e4
(Heartbleed). LightGBM's default min_child_weight (1e-3 summed hessian) then allows near-empty
leaves with huge outputs, and multiclass training diverged (validation multi_logloss 0.0008 at
iteration 150 -> 5.1 at iteration 200; E1 seed-0 diagnostic, validation split only).
min_child_weight=1 (XGBoost's default) removes the divergence. It is applied to the
weighted multiclass task only; the unweighted binary task keeps the LightGBM default.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

SUPERVISED = ("logreg", "random_forest", "lightgbm", "xgboost")
ANOMALY = ("isolation_forest", "autoencoder", "knn")
NEEDS_SCALING = {"logreg": True, "random_forest": False, "lightgbm": False, "xgboost": False,
                 "isolation_forest": True, "autoencoder": True, "knn": True}

DEFAULT_PARAMS = {
    "logreg": {"C": 1.0, "max_iter": 3000, "tol": 1e-4},
    "random_forest": {"n_estimators": 200, "max_features": "sqrt", "min_samples_leaf": 1, "n_jobs": 8},
    "lightgbm": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 63, "subsample": 0.8,
                 "subsample_freq": 1, "colsample_bytree": 0.8, "n_jobs": 8, "verbose": -1},
    "xgboost": {"n_estimators": 400, "learning_rate": 0.1, "max_depth": 8, "subsample": 0.8,
                "colsample_bytree": 0.8, "tree_method": "hist", "n_jobs": 8},
    "isolation_forest": {"n_estimators": 200, "max_samples": 256, "n_jobs": 8},
    "autoencoder": {"hidden": [64, 32, 16], "epochs": 30, "batch_size": 1024, "lr": 1e-3, "patience": 3},
    "knn": {"n_neighbors": 5, "n_reference": 100_000, "n_jobs": 8},
}

TASK_PARAMS = {("lightgbm", "multiclass"): {"min_child_weight": 1.0}}


class Supervised:
    def __init__(self, name: str, task: str, seed: int, params: dict | None = None):
        self.name, self.task, self.seed = name, task, seed
        self.params = {**DEFAULT_PARAMS[name], **TASK_PARAMS.get((name, task), {}), **(params or {})}

    def _make(self, n_classes: int):
        p, s = self.params, self.seed
        if self.name == "logreg":
            return LogisticRegression(random_state=s, **p)
        if self.name == "random_forest":
            return RandomForestClassifier(random_state=s, **p)
        if self.name == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(random_state=s, **p)
        if self.name == "xgboost":
            from xgboost import XGBClassifier
            obj = "binary:logistic" if n_classes == 2 else "multi:softprob"
            return XGBClassifier(random_state=s, objective=obj, eval_metric="logloss" if n_classes == 2 else "mlogloss", **p)
        raise KeyError(self.name)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Supervised":
        self.le_ = LabelEncoder().fit(y)
        yy = self.le_.transform(y)
        self.model_ = self._make(len(self.le_.classes_))
        sw = compute_sample_weight("balanced", yy) if self.task == "multiclass" else None
        self.model_.fit(X, yy, sample_weight=sw)
        return self

    @property
    def classes_(self):
        return self.le_.classes_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)

    def attack_score(self, X: np.ndarray) -> np.ndarray:
        """P(attack). For binary: P(class 1). For multiclass: 1 - P(BENIGN)."""
        P = self.predict_proba(X)
        if self.task == "binary":
            return P[:, list(self.classes_).index(1)]
        return 1.0 - P[:, list(self.classes_).index("BENIGN")]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.le_.inverse_transform(self.predict_proba(X).argmax(1))


class Anomaly:
    def __init__(self, name: str, seed: int, params: dict | None = None):
        self.name, self.seed = name, seed
        self.params = {**DEFAULT_PARAMS[name], **(params or {})}

    def fit(self, X_benign: np.ndarray) -> "Anomaly":
        if self.name == "isolation_forest":
            self.model_ = IsolationForest(random_state=self.seed, **self.params).fit(X_benign)
        elif self.name == "autoencoder":
            self.model_ = AutoencoderDetector(seed=self.seed, **self.params).fit(X_benign)
        elif self.name == "knn":
            from sklearn.neighbors import NearestNeighbors
            p = self.params
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(X_benign), size=min(p["n_reference"], len(X_benign)), replace=False)
            self.model_ = NearestNeighbors(n_neighbors=p["n_neighbors"], algorithm="brute", n_jobs=p["n_jobs"]).fit(X_benign[idx])
        else:
            raise KeyError(self.name)
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        if self.name == "isolation_forest":
            return -self.model_.score_samples(X)
        if self.name == "autoencoder":
            return self.model_.score(X)
        if self.name == "knn":
            out = np.empty(len(X), dtype=np.float32)
            for s in range(0, len(X), 20_000):  # chunked to bound memory
                d, _ = self.model_.kneighbors(X[s:s + 20_000])
                out[s:s + 20_000] = d.mean(1)
            return out
        raise KeyError(self.name)


class AutoencoderDetector:
    """Under-complete MLP autoencoder trained on benign flows; score = per-flow reconstruction MSE.

    Early stopping uses a 10% hold-out of the BENIGN TRAINING rows (never the validation or
    test split). Inputs are the standardised signed-log features, clipped to +-clip.
    """

    def __init__(self, seed: int = 0, hidden=(64, 32, 16), epochs: int = 30, batch_size: int = 1024,
                 lr: float = 1e-3, patience: int = 3, clip: float = 10.0, n_threads: int = 8):
        self.seed, self.hidden, self.epochs, self.batch_size = seed, tuple(hidden), epochs, batch_size
        self.lr, self.patience, self.clip, self.n_threads = lr, patience, clip, n_threads

    def _net(self, d):
        import torch.nn as nn
        dims = [d, *self.hidden]
        enc = []
        for a, b in zip(dims[:-1], dims[1:]):
            enc += [nn.Linear(a, b), nn.ReLU()]
        rev = dims[::-1]
        dec = []
        for i, (a, b) in enumerate(zip(rev[:-1], rev[1:])):
            dec += [nn.Linear(a, b)] + ([nn.ReLU()] if i < len(rev) - 2 else [])
        return nn.Sequential(*enc, *dec)

    def fit(self, X: np.ndarray) -> "AutoencoderDetector":
        import torch
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.n_threads)
        rng = np.random.default_rng(self.seed)
        X = np.clip(X, -self.clip, self.clip).astype(np.float32)
        perm = rng.permutation(len(X))
        n_es = max(1, len(X) // 10)
        Xes, Xtr = torch.from_numpy(X[perm[:n_es]]), torch.from_numpy(X[perm[n_es:]])
        self.net_ = self._net(X.shape[1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        best, bad, self.history_ = np.inf, 0, []
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(self.epochs):
            self.net_.train()
            for b in torch.randperm(len(Xtr), generator=g).split(self.batch_size):
                xb = Xtr[b]
                loss = torch.mean((self.net_(xb) - xb) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
            es = float(self._mse(Xes).mean())
            self.history_.append(es)
            if es < best - 1e-5:
                best, bad = es, 0
                state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(state)
        self.epochs_run_ = len(self.history_)
        return self

    def _mse(self, X):
        import torch
        self.net_.eval()
        with torch.no_grad():
            out = [torch.mean((self.net_(xb) - xb) ** 2, 1) for xb in X.split(65536)]
        return torch.cat(out).numpy()

    def score(self, X: np.ndarray) -> np.ndarray:
        import torch
        return self._mse(torch.from_numpy(np.clip(X, -self.clip, self.clip).astype(np.float32)))

    def get_params(self):  # minimal API so latency() can set threads
        return {"n_jobs": self.n_threads}

    def set_params(self, n_jobs=None):
        import torch
        self.n_threads = n_jobs or 8
        torch.set_num_threads(self.n_threads)
        return self
