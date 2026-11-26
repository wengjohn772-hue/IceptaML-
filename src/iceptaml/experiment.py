"""Shared fit-and-evaluate routine used by every experiment script."""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import metrics as M
from .data import load_cicids2017_raw
from .hybrid import Cascade, threshold_at_fpr
from .models import NEEDS_SCALING, Anomaly, Supervised
from .prepare import PrepareConfig, prepare
from .preprocessing import Preprocessor
from .tracking import ROOT, Run, set_seed


def load_config(path: str | Path = "configs/base.yaml", **overrides) -> dict:
    cfg = yaml.safe_load((ROOT / path).read_text())
    for k, v in overrides.items():
        cfg[k] = {**cfg.get(k, {}), **v} if isinstance(v, dict) else v
    return cfg


def load_prepared(cfg: dict) -> tuple[pd.DataFrame, list[str], dict]:
    raw = load_cicids2017_raw(ROOT / cfg["dataset"]["raw_dir"], ROOT / cfg["dataset"]["cache_dir"],
                              drop_identifiers=True)
    df, feats, log = prepare(raw, PrepareConfig(**cfg["prepare"]))
    del raw
    keep = feats + ["Dst Port", "day", "timestamp", "label", "attempted", "family", "is_attack", "fhash"]
    df = df[list(dict.fromkeys(keep))]
    for c in ("label", "family"):
        df[c] = df[c].astype(str)
    gc.collect()
    return df, feats, log


def _per_family(pred: np.ndarray, fam: np.ndarray) -> dict:
    """Share of flows flagged as attack, per family (= detection rate; FPR for BENIGN)."""
    return M.recall_by_group(fam, np.asarray(pred).astype(int), fam)


def fit_eval(df: pd.DataFrame, feats: list[str], split: dict, cfg: dict, seed: int, run: Run,
             task: str = "binary", supervised: list[str] | None = None, anomaly: list[str] | None = None,
             hybrid: bool = True, tag: str = "", save_scores: bool = True, measure_latency: bool = True) -> dict:
    """Fit preprocessing + models on split['train'], calibrate on split['val'], evaluate on split['test']."""
    set_seed(seed)
    supervised = cfg["models"]["supervised"] if supervised is None else supervised
    anomaly = cfg["models"]["anomaly"] if anomaly is None else anomaly
    params = cfg["models"].get("params") or {}
    log = run.log
    tr, va, te = (df.iloc[split[k]] for k in ("train", "val", "test"))
    res: dict = {"seed": seed, "task": task, "tag": tag,
                 "sizes": {k: int(len(v)) for k, v in split.items()},
                 "train_family_counts": tr["family"].value_counts().to_dict(),
                 "test_family_counts": te["family"].value_counts().to_dict(), "models": {}}

    # leakage guard: no feature vector may appear in both train and test
    overlap = np.intersect1d(tr["fhash"].to_numpy(), te["fhash"].to_numpy()).size
    res["train_test_hash_overlap"] = int(overlap)

    need_scaled = any(NEEDS_SCALING[m] for m in supervised + anomaly)
    pre_raw = Preprocessor(cfg["preprocess"]["corr_threshold"], scale=False, seed=seed).fit(tr[feats])
    res["preprocessing"] = pre_raw.summary()
    X = {"raw": {k: pre_raw.transform(d[feats]) for k, d in (("train", tr), ("val", va), ("test", te))}}
    if need_scaled:
        pre_s = Preprocessor(cfg["preprocess"]["corr_threshold"], scale=True, seed=seed).fit(tr[feats])
        X["scaled"] = {k: pre_s.transform(d[feats]) for k, d in (("train", tr), ("val", va), ("test", te))}

    ycol = "is_attack" if task == "binary" else "family"
    y = {k: d[ycol].to_numpy() for k, d in (("train", tr), ("val", va), ("test", te))}
    yb = {k: d["is_attack"].to_numpy().astype(int) for k, d in (("train", tr), ("val", va), ("test", te))}
    fam_te = te["family"].to_numpy()
    labels = sorted(set(y["train"]) | set(y["test"]), key=lambda s: (s != "BENIGN", s)) if task == "multiclass" else None
    scores = {"family": fam_te, "is_attack": yb["test"], "day": te["day"].astype(str).to_numpy()}
    cache: dict = {}

    for name in supervised:
        Xs = X["scaled" if NEEDS_SCALING[name] else "raw"]
        log.info("[%s seed=%d] fit %s (%s) on %d rows", tag, seed, name, task, len(y["train"]))
        mdl = Supervised(name, task, seed, params.get(name))
        with M.PeakRSS() as prof:
            mdl.fit(Xs["train"], y["train"])
        r = {"train_seconds": prof.seconds, "train_peak_rss_delta_mb": prof.peak_delta_mb,
             "model_size_mb": M.model_size_mb(mdl.model_), "params": mdl.params}
        p_te, p_va = mdl.attack_score(Xs["test"]), mdl.attack_score(Xs["val"])
        if task == "binary":
            pred = (p_te >= 0.5).astype(int)
            r["test"] = M.binary(yb["test"], pred, p_te)
        else:
            pred_lab = mdl.predict(Xs["test"])
            r["test"] = M.multiclass(y["test"], pred_lab, labels)
            r["test_attack_vs_benign"] = M.binary(yb["test"], (pred_lab != "BENIGN").astype(int), p_te)
            pred = (pred_lab != "BENIGN").astype(int)
        r["per_family_flagged"] = _per_family(pred, fam_te)
        if measure_latency:
            r["latency"] = M.latency(mdl.predict_proba, Xs["test"], seed=seed, model=mdl.model_)
        res["models"][name] = r
        scores[f"{name}_score"] = p_te.astype(np.float32)
        cache[name] = (p_va, p_te, mdl)
        log.info("   %s: %s", name, {k: round(v, 4) for k, v in (r.get("test_attack_vs_benign") or r["test"]).items()
                                     if k in ("precision", "recall", "f1", "macro_f1", "fpr", "pr_auc")})

    for name in anomaly:
        Xs = X["scaled" if NEEDS_SCALING[name] else "raw"]
        ben_tr = Xs["train"][yb["train"] == 0]
        log.info("[%s seed=%d] fit %s on %d benign rows", tag, seed, name, len(ben_tr))
        det = Anomaly(name, seed, params.get(name))
        with M.PeakRSS() as prof:
            det.fit(ben_tr)
        a_va, a_te = det.anomaly_score(Xs["val"]), det.anomaly_score(Xs["test"])
        thr = threshold_at_fpr(a_va[yb["val"] == 0], cfg["hybrid"]["added_fpr"])
        pred = (a_te > thr).astype(int)
        r = {"train_seconds": prof.seconds, "train_peak_rss_delta_mb": prof.peak_delta_mb,
             "model_size_mb": M.model_size_mb(det.model_), "params": det.params,
             "threshold_rule": f"val benign FPR={cfg['hybrid']['added_fpr']}", "threshold": thr,
             "test": M.binary(yb["test"], pred, a_te), "per_family_flagged": _per_family(pred, fam_te)}
        if measure_latency:
            r["latency"] = M.latency(det.anomaly_score, Xs["test"], seed=seed, model=det.model_)
        res["models"][name] = r
        scores[f"{name}_score"] = a_te.astype(np.float32)
        cache[name] = (a_va, a_te, det)
        log.info("   %s: %s", name, {k: round(v, 4) for k, v in r["test"].items() if k in ("precision", "recall", "f1", "fpr", "pr_auc")})

    hc, ha = cfg["hybrid"]["classifier"], cfg["hybrid"]["anomaly"]
    if hybrid and hc in cache and ha in cache:
        p_va, p_te, _ = cache[hc]
        a_va, a_te, _ = cache[ha]
        cas = Cascade(added_fpr=cfg["hybrid"]["added_fpr"]).calibrate(p_va, a_va, yb["val"])
        pred = cas.predict(p_te, a_te)
        ctrl = cas.predict_matched_control(p_te)
        lat = None
        if measure_latency and "latency" in res["models"][hc]:
            lat = {k: res["models"][hc]["latency"][k] + res["models"][ha]["latency"][k]
                   for k in ("batch_us_per_flow", "single_ms_median", "single_ms_p95")}
        res["hybrid"] = {
            "classifier": hc, "anomaly": ha, "added_fpr_budget": cas.added_fpr, "tau_a": cas.tau_a_,
            "val_fpr": cas.val_fpr_, "matched_threshold": cas.matched_threshold_,
            "test": M.binary(yb["test"], pred, cas.score(p_te, a_te)),
            "per_family_flagged": _per_family(pred, fam_te),
            "control_classifier_matched_fpr": {"test": M.binary(yb["test"], ctrl, p_te),
                                               "per_family_flagged": _per_family(ctrl, fam_te)},
            "latency_additive_estimate": lat,
        }
        scores["hybrid_pred"] = pred
        scores["control_pred"] = ctrl
        log.info("   hybrid: %s | control: %s",
                 {k: round(v, 4) for k, v in res["hybrid"]["test"].items() if k in ("recall", "fpr", "f1", "pr_auc")},
                 {k: round(v, 4) for k, v in res["hybrid"]["control_classifier_matched_fpr"]["test"].items() if k in ("recall", "fpr", "f1")})

    if save_scores:
        pd.DataFrame(scores).to_parquet(run.dir / f"scores_{tag}_seed{seed}.parquet", index=False)
    return res
