import numpy as np
import pandas as pd
import pytest

from iceptaml import splits
from iceptaml.data import TIMESTAMP_FORMAT, apply_attempted_policy
from iceptaml.hybrid import Cascade, threshold_at_fpr
from iceptaml.metrics import binary
from iceptaml.preprocessing import SENTINEL, Preprocessor


def _toy(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    fam = rng.choice(["BENIGN", "DoS", "PortScan", "Bot"], size=n, p=[0.7, 0.1, 0.1, 0.1])
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["fhash"] = rng.integers(0, n // 2, size=n)  # forces duplicate groups
    df["family"] = fam
    df["is_attack"] = (fam != "BENIGN").astype(int)
    df["day"] = rng.choice(["Monday", "Tuesday", "Wednesday"], size=n)
    return df


def test_timestamp_is_day_first():
    ts = pd.to_datetime("03/07/2017 01:59:50 PM", format=TIMESTAMP_FORMAT)
    assert (ts.month, ts.day) == (7, 3)


def test_attempted_policy():
    df = pd.DataFrame({"label": ["DoS Hulk", "DoS Hulk"], "family": ["DoS", "DoS"], "is_attack": [1, 1],
                       "attempted": [False, True]})
    b = apply_attempted_policy(df, "benign")
    assert b["is_attack"].tolist() == [1, 0] and b["family"].tolist() == ["DoS", "BENIGN"]
    assert len(apply_attempted_policy(df, "drop")) == 1
    assert apply_attempted_policy(df, "attack")["is_attack"].tolist() == [1, 1]


def test_random_group_split_disjoint_and_grouped():
    df = _toy()
    s = splits.random_group(df, seed=0)
    allidx = np.concatenate(list(s.values()))
    assert len(allidx) == len(df) == len(np.unique(allidx))
    h = {k: set(df["fhash"].iloc[v]) for k, v in s.items()}
    assert not (h["train"] & h["test"]) and not (h["train"] & h["val"]) and not (h["val"] & h["test"])


def test_family_holdout_excludes_family_from_training():
    df = _toy()
    s = splits.family_holdout(df, "Bot", seed=0)
    assert not (df["family"].iloc[s["train"]] == "Bot").any()
    assert not (df["family"].iloc[s["val"]] == "Bot").any()
    assert (df["family"].iloc[s["test"]] == "Bot").sum() == (df["family"] == "Bot").sum()


def test_temporal_split():
    df = _toy()
    s = splits.temporal(df, ["Monday", "Tuesday"], ["Wednesday"], seed=0)
    assert set(df["day"].iloc[s["test"]]) == {"Wednesday"}
    assert set(df["day"].iloc[np.r_[s["train"], s["val"]]]) <= {"Monday", "Tuesday"}


def test_preprocessor_fit_on_train_only_and_handles_inf():
    tr = pd.DataFrame({"x": [1.0, 2, 3, 4], "x2": [2.0, 4, 6, 8], "c": [5.0] * 4, "r": [1.0, np.inf, np.nan, 2]})
    p = Preprocessor(corr_threshold=0.99, scale=False).fit(tr)
    assert "c" in p.dropped_constant_ and "x2" in p.dropped_correlated_
    out = p.transform(tr)
    assert np.isfinite(out).all() and (out[:, p.feature_names_.index("r")][1:3] == SENTINEL).all()
    te = pd.DataFrame({"x": [1e9], "x2": [0.0], "c": [7.0], "r": [0.0]})
    p2 = Preprocessor(corr_threshold=0.99, scale=True).fit(tr)
    mu = p2.scaler_.mean_.copy()
    p2.transform(te)
    assert np.array_equal(mu, p2.scaler_.mean_)


def test_threshold_at_fpr_respects_budget():
    s = np.random.default_rng(0).normal(size=10_000)
    t = threshold_at_fpr(s, 0.01)
    assert (s > t).mean() <= 0.01


def test_cascade_calibration():
    rng = np.random.default_rng(1)
    n = 20_000
    y = (rng.random(n) < 0.2).astype(int)
    p = np.clip(rng.normal(0.2 + 0.6 * y, 0.2), 0, 1)
    a = rng.normal(y * 1.0, 1.0)
    c = Cascade(added_fpr=0.01).calibrate(p, a, y)
    clf_fpr = ((p >= 0.5) & (y == 0)).sum() / (y == 0).sum()
    assert c.val_fpr_ <= clf_fpr + 0.01 + 1e-9
    ctrl_fpr = c.predict_matched_control(p)[y == 0].mean()
    assert ctrl_fpr <= c.val_fpr_ + 1e-9
    assert c.predict(p, a)[p >= 0.5].all()  # cascade never removes classifier alerts


def test_binary_metrics():
    m = binary(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0]), np.array([0.1, 0.6, 0.9, 0.4]))
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == 0.5
    assert m["roc_auc"] == pytest.approx(0.75)


@pytest.mark.parametrize("name,params", [("autoencoder", {"epochs": 3}), ("knn", {"n_reference": 2000}),
                                         ("isolation_forest", {})])
def test_anomaly_detectors_rank_shifted_data_higher(name, params):
    from iceptaml.models import Anomaly
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 10)).astype(np.float32)
    det = Anomaly(name, 0, params).fit(X)
    inlier, outlier = det.anomaly_score(X[:500]), det.anomaly_score(X[:500] + 4)
    assert np.median(outlier) > np.quantile(inlier, 0.95)


def test_model_size_handles_torch():
    from iceptaml.metrics import model_size_mb
    from iceptaml.models import Anomaly
    det = Anomaly("autoencoder", 0, {"epochs": 1}).fit(np.zeros((256, 4), np.float32))
    assert model_size_mb(det.model_) > 0


def test_lightgbm_multiclass_uses_stable_min_child_weight():
    from iceptaml.models import Supervised
    assert Supervised("lightgbm", "multiclass", 0).params["min_child_weight"] == 1.0
    assert "min_child_weight" not in Supervised("lightgbm", "binary", 0).params


def test_categorical_vocabulary_fitted_on_train_only():
    tr = pd.DataFrame({"x": [1.0, 2, 3, 4], "proto": ["tcp", "tcp", "udp", "tcp"]})
    te = pd.DataFrame({"x": [5.0, 6], "proto": ["icmp", "udp"]})  # icmp unseen in train
    p = Preprocessor(corr_threshold=None, scale=False).fit(tr)
    assert p.cat_levels_ == {"proto": ["tcp", "udp"]}
    out = p.transform(te)
    names = p.feature_names_
    # "proto=other" is constant on train here, so the train-fitted constant filter drops it;
    # the unseen level is still encoded distinctly: all of its proto indicators are zero
    oh = [i for i, n in enumerate(names) if n.startswith("proto=")]
    assert out[0, oh].sum() == 0 and out[1, names.index("proto=udp")] == 1


def test_unsw_prepare_dedup_and_leakage_control():
    from iceptaml.data_unsw import prepare_unsw
    df = pd.DataFrame({"id": range(6), "dur": [1.0, 1.0, 2.0, 1.0, 3.0, 2.0],
                       "proto": ["tcp"] * 6, "stcpb": [9, 8, 7, 6, 5, 4],
                       "attack_cat": ["Normal", "Normal", "DoS", "Normal", "DoS", "DoS"],
                       "label": [0, 0, 1, 0, 1, 1], "day": ["train"] * 3 + ["test"] * 3})
    df["family"] = np.where(df["attack_cat"] == "Normal", "BENIGN", df["attack_cat"])
    df["is_attack"] = df["label"]
    keep, feats, _ = prepare_unsw(df, cross_partition="keep")
    assert "stcpb" not in feats and "id" not in feats
    assert (keep["day"] == "train").sum() == 2  # duplicate benign vector dropped within train
    ctrl, _, log = prepare_unsw(df, cross_partition="drop_test")
    assert log["dropped_test_rows_seen_in_train"] == 2 and (ctrl["day"] == "test").sum() == 1
    pool, _, _ = prepare_unsw(df, cross_partition="pool")
    assert len(pool) == 3
