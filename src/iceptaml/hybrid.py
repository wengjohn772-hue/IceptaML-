"""Proposed method: two-stage cascade of a supervised classifier and a benign-trained anomaly detector.

Stage 1  supervised classifier flags known attack patterns (threshold 0.5).
Stage 2  for traffic Stage 1 accepts as benign, a benign-profile anomaly detector raises an
         alert when its score exceeds tau_a. tau_a is calibrated on VALIDATION benign flows that
         Stage 1 passed, so that Stage 2 adds at most `added_fpr` false-positive rate.

The cascade can only add alerts, so its FPR >= the classifier's. To test whether it adds
value beyond simply being more permissive, it is compared against the CONTROL
`classifier_matched`: the same classifier with its threshold lowered on validation until
its validation FPR equals the cascade's validation FPR.
"""
from __future__ import annotations

import numpy as np


class Cascade:
    def __init__(self, added_fpr: float = 0.01, clf_threshold: float = 0.5):
        self.added_fpr = added_fpr
        self.clf_threshold = clf_threshold

    def calibrate(self, p_val: np.ndarray, a_val: np.ndarray, y_val: np.ndarray) -> "Cascade":
        ben = y_val == 0
        passed = ben & (p_val < self.clf_threshold)
        # threshold so that a fraction `added_fpr` of ALL benign val flows are newly flagged
        k = int(np.floor(self.added_fpr * ben.sum()))
        s = np.sort(a_val[passed])[::-1]
        self.tau_a_ = float(s[k]) if 0 <= k < len(s) else float(np.inf)
        self.benign_ref_ = np.sort(a_val[ben])  # for a rank-normalised combined score
        val_pred = self.predict(p_val, a_val)
        self.val_fpr_ = float(val_pred[ben].mean())
        # control: classifier threshold giving the same validation FPR
        pb = np.sort(p_val[ben])[::-1]
        kk = int(np.floor(self.val_fpr_ * ben.sum()))
        self.matched_threshold_ = float(np.nextafter(pb[kk], np.inf)) if kk < len(pb) else 0.0
        return self

    def predict(self, p: np.ndarray, a: np.ndarray) -> np.ndarray:
        return ((p >= self.clf_threshold) | (a > self.tau_a_)).astype(np.int8)

    def score(self, p: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Continuous score for ROC/PR curves: max(P(attack), benign-ECDF(anomaly score))."""
        ecdf = np.searchsorted(self.benign_ref_, a, side="right") / len(self.benign_ref_)
        return np.maximum(p, ecdf)

    def predict_matched_control(self, p: np.ndarray) -> np.ndarray:
        return (p >= self.matched_threshold_).astype(np.int8)


def threshold_at_fpr(scores_benign: np.ndarray, fpr: float) -> float:
    """Score threshold such that at most `fpr` of the given benign scores exceed it."""
    s = np.sort(scores_benign)[::-1]
    k = int(np.floor(fpr * len(s)))
    return float(s[k]) if k < len(s) else float(-np.inf)
