"""Evaluation metrics, latency and resource measurement."""
from __future__ import annotations

import pickle
import threading
import time

import numpy as np
import psutil
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def binary(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else float("nan")
    out = {
        "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0,
        "macro_f1": f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }
    if score is not None and 0 < y.sum() < len(y):
        out["roc_auc"] = roc_auc_score(y, score)
        out["pr_auc"] = average_precision_score(y, score)
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def multiclass(y: np.ndarray, pred: np.ndarray, labels: list[str]) -> dict:
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y, pred, labels=labels)
    yb, pb = (np.asarray(y) != "BENIGN").astype(int), (np.asarray(pred) != "BENIGN").astype(int)
    return {
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0)),
        "per_class": {lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, lab in enumerate(labels)},
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
        "binary_collapsed": binary(yb, pb),
    }


def recall_by_group(y: np.ndarray, pred: np.ndarray, groups: np.ndarray) -> dict:
    """Detection rate (attack groups) or FPR (BENIGN) per family."""
    out = {}
    for g in np.unique(groups):
        m = groups == g
        out[str(g)] = {"n": int(m.sum()), "flagged_rate": float(np.mean(pred[m]))}
    return out


class PeakRSS:
    """Context manager sampling process RSS to estimate peak memory during a block."""

    def __init__(self, interval: float = 0.05):
        self.interval, self.proc = interval, psutil.Process()

    def __enter__(self):
        self.base = self.proc.memory_info().rss
        self.peak, self._stop = self.base, False
        self.t0 = time.perf_counter()

        def run():
            while not self._stop:
                self.peak = max(self.peak, self.proc.memory_info().rss)
                time.sleep(self.interval)
        self.th = threading.Thread(target=run, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *exc):
        self._stop = True
        self.th.join()
        self.seconds = time.perf_counter() - self.t0
        self.peak_delta_mb = (self.peak - self.base) / 2**20


def _set_threads(model, n: int | None):
    """Return previous n_jobs and set a new value (no-op for models without n_jobs)."""
    if model is None or not hasattr(model, "get_params") or "n_jobs" not in model.get_params():
        return None
    prev = model.get_params()["n_jobs"]
    model.set_params(n_jobs=n)
    return prev


def latency(fn, X: np.ndarray, n_single: int = 300, seed: int = 0, model=None) -> dict:
    """Batch throughput over X (all threads) and single-flow latency (batch size 1, ONE thread,
    as a per-flow online detector would run; multi-threaded dispatch overhead would otherwise
    dominate tree-ensemble timings)."""
    t = time.perf_counter()
    fn(X)
    batch_s = time.perf_counter() - t
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_single, len(X)), replace=False)
    prev = _set_threads(model, 1)
    try:
        fn(X[idx[:1]])  # warm-up
        times = []
        for i in idx:
            t = time.perf_counter()
            fn(X[i:i + 1])
            times.append(time.perf_counter() - t)
    finally:
        if prev is not None:
            _set_threads(model, prev)
    times = np.array(times) * 1e3
    return {"batch_n": int(len(X)), "batch_seconds": batch_s, "batch_us_per_flow": batch_s / len(X) * 1e6,
            "throughput_flows_per_s": len(X) / batch_s,
            "single_ms_median": float(np.median(times)), "single_ms_p95": float(np.percentile(times, 95))}


class _ByteCounter:
    def __init__(self):
        self.n = 0

    def write(self, b):
        n = memoryview(b).nbytes  # handles bytes and protocol-5 PickleBuffer objects
        self.n += n
        return n


def model_size_mb(obj) -> float:
    """Serialised size, streamed to a counter so the model is never duplicated in memory."""
    c = _ByteCounter()
    pickle.dump(obj, c, protocol=pickle.HIGHEST_PROTOCOL)
    return c.n / 2**20
