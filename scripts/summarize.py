"""Aggregate the latest run of each experiment into markdown tables + figures.

Output: results/summary/{tables.md, *.png, summary.json}
Every number in docs/05_results.md is taken from tables.md produced here.

Usage: uv run python scripts/summarize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/summary"
DET_ORDER = ["logreg", "random_forest", "lightgbm", "xgboost", "isolation_forest", "autoencoder", "knn", "hybrid", "control"]
NICE = {"logreg": "Logistic Regression", "random_forest": "Random Forest", "lightgbm": "LightGBM",
        "xgboost": "XGBoost", "isolation_forest": "Isolation Forest (benign-trained)",
        "autoencoder": "Autoencoder (benign-trained)", "knn": "k-NN distance (benign-trained)",
        "hybrid": "Cascade (LightGBM + k-NN)", "control": "Control: LightGBM @ matched FPR"}


def latest(exp: str) -> Path | None:
    runs = sorted((ROOT / "results" / exp).glob("*/results.json"))
    return runs[-1].parent if runs else None


def ms(vals) -> str:
    v = np.asarray([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    if v.size == 0:
        return "n/a"
    return f"{v.mean():.4f}" if v.size == 1 else f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"


def pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.2f}%"


def detectors(r: dict) -> dict:
    """name -> {'test': metrics, 'per_family_flagged': ...} including hybrid and control."""
    d = {k: v for k, v in r["models"].items()}
    if "hybrid" in r:
        d["hybrid"] = r["hybrid"]
        d["control"] = r["hybrid"]["control_classifier_matched_fpr"]
    return d


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


# --------------------------------------------------------------------------- E1
def e1(md: list, js: dict):
    # Each task is taken from the latest run that contains it, so a task can be re-run on its own
    # (e.g. multiclass after a fix) without discarding the other task's results.
    runs = sorted((ROOT / "results" / "e1_in_distribution").glob("*/results.json"))
    if not runs:
        return
    src = {}
    for f in runs:
        for t in {r["task"] for r in json.loads(f.read_text())}:
            src[t] = f.parent
    d = src.get("binary") or src.get("multiclass")
    R = [r for t, rd in src.items() for r in json.loads((rd / "results.json").read_text()) if r["task"] == t]
    md.append("## E1 - In-distribution (known attacks)\n" + "".join(
        f"{t.capitalize()} run: `{rd.relative_to(ROOT)}`  \n" for t, rd in sorted(src.items())))
    rb = [r for r in R if r["task"] == "binary"]
    if rb:
        seeds = sorted({r["seed"] for r in rb})
        md.append(f"### Binary (benign vs attack), seeds {seeds}, mean ± sd\n")
        rows = []
        for m in DET_ORDER:
            ts = [detectors(r)[m] for r in rb if m in detectors(r)]
            if not ts:
                continue
            g = lambda k: ms([t["test"].get(k, np.nan) for t in ts])  # noqa: E731
            rows.append([NICE[m], g("precision"), g("recall"), g("f1"), g("macro_f1"), g("fpr"), g("roc_auc"), g("pr_auc")])
        md.append(md_table(pd.DataFrame(rows, columns=["Detector", "Precision", "Recall", "F1", "Macro-F1", "FPR", "ROC-AUC", "PR-AUC"])))
        rows = []
        for m in DET_ORDER[:7]:
            ts = [r["models"][m] for r in rb if m in r["models"]]
            if not ts or "latency" not in ts[0]:
                continue
            g = lambda f: ms([f(t) for t in ts])  # noqa: E731
            rows.append([NICE[m], g(lambda t: t["train_seconds"]), g(lambda t: t["train_peak_rss_delta_mb"]),
                         g(lambda t: t["model_size_mb"]), g(lambda t: t["latency"]["batch_us_per_flow"]),
                         g(lambda t: t["latency"]["throughput_flows_per_s"]), g(lambda t: t["latency"]["single_ms_median"]),
                         g(lambda t: t["latency"]["single_ms_p95"])])
        md.append("\n### Resource overhead and detection latency (binary)\n")
        md.append(md_table(pd.DataFrame(rows, columns=["Model", "Train s", "Train peak RSS Δ MB", "Model MB",
                                                        "Batch µs/flow", "Throughput flows/s", "Single-flow ms (median)", "Single-flow ms (p95)"])))
        md.append(f"\nSplit sizes (seed {rb[0]['seed']}): {rb[0]['sizes']}; train/test identical-vector overlap: "
                  f"{[r['train_test_hash_overlap'] for r in rb]}; features used: {rb[0]['preprocessing']['n_out']}\n")
    rm = [r for r in R if r["task"] == "multiclass"]
    if rm:
        md.append("\n### Multiclass (attack family), mean ± sd over seeds\n")
        rows = []
        for m in DET_ORDER[:4]:
            ts = [r["models"][m] for r in rm if m in r["models"]]
            if ts:
                rows.append([NICE[m], ms([t["test"]["macro_f1"] for t in ts]), ms([t["test"]["weighted_f1"] for t in ts]),
                             ms([t["test"]["binary_collapsed"]["fpr"] for t in ts])])
        md.append(md_table(pd.DataFrame(rows, columns=["Model", "Macro-F1", "Weighted-F1", "FPR (benign→any attack)"])))
        labels = rm[0]["models"][next(iter(rm[0]["models"]))]["test"]["confusion_matrix"]["labels"]
        rows = []
        for lab in labels:
            row = [lab, rm[0]["models"][next(iter(rm[0]["models"]))]["test"]["per_class"][lab]["support"]]
            for m in DET_ORDER[:4]:
                if m in rm[0]["models"]:
                    row.append(ms([r["models"][m]["test"]["per_class"][lab]["f1"] for r in rm]))
            rows.append(row)
        md.append("\n#### Per-family F1 (test support from seed %d)\n" % rm[0]["seed"])
        md.append(md_table(pd.DataFrame(rows, columns=["Family", "Support"] + [NICE[m] for m in DET_ORDER[:4] if m in rm[0]["models"]])))
        # confusion matrix figure for each model (first seed), row-normalised
        for m in rm[0]["models"]:
            cm = np.array(rm[0]["models"][m]["test"]["confusion_matrix"]["matrix"], dtype=float)
            cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
            fig, ax = plt.subplots(figsize=(7, 6))
            im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    if cm[i, j]:
                        ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=7,
                                color="white" if cmn[i, j] > 0.5 else "black")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"E1 multiclass confusion matrix - {NICE[m]} (seed {rm[0]['seed']}; colour = row-normalised)")
            fig.colorbar(im, fraction=0.046)
            fig.tight_layout()
            fig.savefig(OUT / f"e1_confusion_{m}.png", dpi=150)
            plt.close(fig)
    js["e1"] = {t: str(rd) for t, rd in src.items()}


# --------------------------------------------------------------------------- E2
def e2(md: list, js: dict):
    _holdout(md, js, "e2_family_holdout", "E2 - Leave-one-family-out (unseen attack family)", "e2")


def _holdout(md: list, js: dict, exp: str, title: str, key: str):
    d = latest(exp)
    if not d:
        return
    R = json.loads((d / "results.json").read_text())
    seeds = sorted({r["seed"] for r in R})
    md.append(f"\n## {title}\nRun: `{d.relative_to(ROOT)}`; seeds {seeds} (cells = mean over seeds)\n")
    md.append("Cells: detection rate on the HELD-OUT family (never seen in training/validation). "
              "Last rows: FPR on benign test flows (mean over holdouts).\n")
    fams = list(dict.fromkeys(r["holdout_family"] for r in R))
    dets = [m for m in DET_ORDER if m in detectors(R[0])]
    mat = pd.DataFrame(index=dets, columns=fams, dtype=float)
    fpr = pd.DataFrame(index=dets, columns=fams, dtype=float)
    known = pd.DataFrame(index=dets, columns=fams, dtype=float)
    sd = pd.DataFrame(index=dets, columns=fams, dtype=float)
    n = {}
    for f in fams:
        rs = [r for r in R if r["holdout_family"] == f]
        for m in dets:
            mat.loc[m, f] = np.mean([detectors(r)[m]["per_family_flagged"][f]["flagged_rate"] for r in rs])
            sd.loc[m, f] = np.std([detectors(r)[m]["per_family_flagged"][f]["flagged_rate"] for r in rs], ddof=1) if len(rs) > 1 else np.nan
            fpr.loc[m, f] = np.mean([detectors(r)[m]["test"]["fpr"] for r in rs])
            kn = []
            for r in rs:
                pf = detectors(r)[m]["per_family_flagged"]
                tot = sum(v["n"] for k, v in pf.items() if k not in ("BENIGN", f))
                kn.append(sum(v["n"] * v["flagged_rate"] for k, v in pf.items() if k not in ("BENIGN", f)) / max(tot, 1))
            known.loc[m, f] = np.mean(kn)
        n[f] = rs[0]["models"][dets[0]]["per_family_flagged"][f]["n"]
    t = mat.map(pct)
    t.insert(0, "Detector", [NICE[m] for m in dets])
    t.loc[len(t)] = ["(n held-out flows)"] + [str(n[f]) for f in fams]
    md.append(md_table(t.reset_index(drop=True)))
    if len(seeds) > 1:
        md.append("\n#### Seed SD of the held-out detection rate (percentage points)\n")
        ts = sd.map(lambda v: "n/a" if np.isnan(v) else f"{100 * v:.2f}")
        ts.insert(0, "Detector", [NICE[m] for m in dets])
        md.append(md_table(ts.reset_index(drop=True)))
    md.append("\n#### Benign FPR in each holdout run\n")
    t2 = fpr.map(pct)
    t2.insert(0, "Detector", [NICE[m] for m in dets])
    md.append(md_table(t2.reset_index(drop=True)))
    md.append("\n#### Detection rate on the remaining KNOWN attack families\n")
    t3 = known.map(pct)
    t3.insert(0, "Detector", [NICE[m] for m in dets])
    md.append(md_table(t3.reset_index(drop=True)))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    im = ax.imshow(mat.to_numpy(float), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(fams)), [f"{f}\n(n={n[f]})" for f in fams], fontsize=8)
    ax.set_yticks(range(len(dets)), [NICE[m] for m in dets], fontsize=8)
    for i in range(len(dets)):
        for j in range(len(fams)):
            v = mat.iloc[i, j]
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=8, color="black" if v > 0.6 else "white")
    ax.set_title(f"{key.upper()}: detection rate (%) on the held-out (unseen) attack family")
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(OUT / f"{key}_unseen_family_heatmap.png", dpi=150)
    plt.close(fig)
    js[key] = {"run": str(d), "unseen_detection": mat.to_dict(), "unseen_detection_sd": sd.to_dict(),
               "benign_fpr": fpr.to_dict()}


# --------------------------------------------------------------------------- UNSW-NB15
def u1(md: list, js: dict):
    d = latest("u1_unsw_official")
    if not d:
        return
    R = json.loads((d / "results.json").read_text())
    md.append(f"\n## U1 - UNSW-NB15 official train/test split\nRun: `{d.relative_to(ROOT)}`\n")
    js["u1"] = {"run": str(d)}
    for v in dict.fromkeys(r["variant"] for r in R):
        rb = [r for r in R if r["variant"] == v and r["task"] == "binary"]
        rm = [r for r in R if r["variant"] == v and r["task"] == "multiclass"]
        md.append(f"\n### {v}: binary, seeds {sorted({r['seed'] for r in rb})}, mean ± sd\n")
        md.append(f"Sizes (seed {rb[0]['seed']}): {rb[0]['sizes']}; train∩test identical vectors: "
                  f"{[r['train_test_hash_overlap'] for r in rb]}; features after preprocessing: {rb[0]['preprocessing']['n_out']}\n")
        rows = []
        for m in DET_ORDER:
            ts = [detectors(r)[m] for r in rb if m in detectors(r)]
            if ts:
                g = lambda k: ms([t["test"].get(k, np.nan) for t in ts])  # noqa: E731
                rows.append([NICE[m], g("precision"), g("recall"), g("f1"), g("fpr"), g("roc_auc"), g("pr_auc")])
        md.append(md_table(pd.DataFrame(rows, columns=["Detector", "Precision", "Recall", "F1", "FPR", "ROC-AUC", "PR-AUC"])))
        fams = [f for f in rb[0]["test_family_counts"] if f != "BENIGN"]
        rows = []
        for f in sorted(fams):
            row = [f, rb[0]["test_family_counts"][f]]
            for m in ("lightgbm", "knn", "hybrid", "control"):
                row.append(pct(np.mean([detectors(r)[m]["per_family_flagged"][f]["flagged_rate"] for r in rb])))
            rows.append(row)
        md.append(f"\n#### {v}: per-family detection rate (mean over seeds)\n")
        md.append(md_table(pd.DataFrame(rows, columns=["Family", "Test n (seed 0)"] + [NICE[m] for m in ("lightgbm", "knn", "hybrid", "control")])))
        if rm:
            md.append(f"\n#### {v}: multiclass (attack_cat), mean ± sd\n")
            rows = []
            for m in DET_ORDER[:4]:
                ts = [r["models"][m] for r in rm if m in r["models"]]
                if ts:
                    rows.append([NICE[m], ms([t["test"]["macro_f1"] for t in ts]), ms([t["test"]["weighted_f1"] for t in ts])])
            md.append(md_table(pd.DataFrame(rows, columns=["Model", "Macro-F1", "Weighted-F1"])))
            labels = rm[0]["models"]["lightgbm"]["test"]["confusion_matrix"]["labels"]
            rows = [[lab] + [ms([r["models"][m]["test"]["per_class"][lab]["f1"] for r in rm]) for m in DET_ORDER[:4]] for lab in labels]
            md.append(f"\n#### {v}: per-class F1\n")
            md.append(md_table(pd.DataFrame(rows, columns=["Class"] + [NICE[m] for m in DET_ORDER[:4]])))
        js["u1"][v] = {"overlap": [r["train_test_hash_overlap"] for r in rb]}


def u2(md: list, js: dict):
    _holdout(md, js, "u2_unsw_family_holdout", "U2 - UNSW-NB15 leave-one-family-out (unseen attack family)", "u2")


# --------------------------------------------------------------------------- E3
def e3(md: list, js: dict):
    d = latest("e3_temporal")
    if not d:
        return
    R = json.loads((d / "results.json").read_text())
    md.append(f"\n## E3 - Temporal: train Mon-Wed, test Thu-Fri\nRun: `{d.relative_to(ROOT)}`\n")
    sh = d / "shift_analysis.json"
    if sh.exists():
        S = json.loads(sh.read_text())
        rows = [[day, f"{v['domain_classifier_auc']:.4f}", f"{v['psi_mean']:.3f}",
                 f"{v['n_features_psi_gt_0.25']}/{v['n_features']}", ", ".join(list(v["psi_top10"])[:3])] for day, v in S.items()]
        md.append("### Benign distribution shift relative to Monday\n")
        md.append(md_table(pd.DataFrame(rows, columns=["Day", "Domain-classifier ROC-AUC", "Mean PSI", "#features PSI>0.25", "Most shifted features"])))
    dets = [m for m in DET_ORDER if m in detectors(R[0])]
    seeds = [r["seed"] for r in R]
    md.append(f"\n### Overall test metrics (Thu+Fri), seeds {seeds}\n")
    rows = []
    for m in dets:
        ts = [detectors(r)[m]["test"] for r in R]
        rows.append([NICE[m]] + [ms([t.get(k, np.nan) for t in ts]) for k in ("precision", "recall", "f1", "fpr", "roc_auc", "pr_auc")])
    md.append(md_table(pd.DataFrame(rows, columns=["Detector", "Precision", "Recall", "F1", "FPR", "ROC-AUC", "PR-AUC"])))
    fams = [f for f in R[0]["models"][dets[0]]["per_family_flagged"]]
    md.append("\n### Per-family flagged rate on Thu-Fri (all attack families here are unseen in training; BENIGN row = FPR)\n")
    rows = []
    for f in fams:
        row = [f, R[0]["models"][dets[0]]["per_family_flagged"][f]["n"]]
        for m in dets:
            row.append(pct(np.mean([detectors(r)[m]["per_family_flagged"][f]["flagged_rate"] for r in R])))
        rows.append(row)
    md.append(md_table(pd.DataFrame(rows, columns=["Family", "n"] + [NICE[m] for m in dets])))
    js["e3"] = str(d)


# --------------------------------------------------------------------------- E4
def e4(md: list, js: dict):
    d = latest("e4_adaptive")
    if not d:
        return
    R = json.loads((d / "results.json").read_text())
    md.append(f"\n## E4 - Adaptive retraining under drift (day-by-day replay)\nRun: `{d.relative_to(ROOT)}`\n")
    rows = []
    for r in R:
        for day, row in r["per_day"].items():
            for m, v in row.items():
                rows.append({"strategy": r["strategy"], "train": "+".join(x[:3] for x in r["train_days"]), "day": day,
                             "detector": m, "recall": v["recall"], "fpr": v["fpr"], "f1": v["f1"], "seed": r["seed"]})
    df = pd.DataFrame(rows)
    df = df.groupby(["day", "strategy", "train", "detector"], as_index=False)[["recall", "fpr", "f1"]].mean()
    order = {"Wednesday": 0, "Thursday": 1, "Friday": 2}
    df = df.sort_values(["day", "detector", "strategy"], key=lambda s: s.map(order) if s.name == "day" else s)
    t = df.assign(detector=df["detector"].map(NICE), recall=df["recall"].map(pct), fpr=df["fpr"].map(pct), f1=df["f1"].map(lambda x: f"{x:.4f}"))
    md.append(md_table(t[["day", "detector", "strategy", "train", "recall", "fpr", "f1"]]))
    js["e4"] = str(d)


# --------------------------------------------------------------------------- E5
def e5(md: list, js: dict):
    d = latest("e5_ablations")
    if not d:
        return
    R = json.loads((d / "results.json").read_text())
    md.append(f"\n## E5 - Ablations of data-handling decisions (LightGBM, in-distribution)\nRun: `{d.relative_to(ROOT)}`\n")
    rows = []
    for r in R:
        lg, h = r["models"]["lightgbm"]["test"], r.get("hybrid", {}).get("test", {})
        rows.append([r["variant"], r["n_rows"], r["sizes"]["test"], r["train_test_hash_overlap"],
                     f"{lg['f1']:.4f}", pct(lg["recall"]), pct(lg["fpr"]), f"{lg.get('pr_auc', np.nan):.4f}",
                     f"{h.get('f1', np.nan):.4f}", r["seed"]])
    md.append(md_table(pd.DataFrame(rows, columns=["Variant", "Rows", "Test rows", "Train∩test identical vectors",
                                                    "LightGBM F1", "Recall", "FPR", "PR-AUC", "Cascade F1", "Seed"])))
    js["e5"] = str(d)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md, js = ["# IceptaML - experiment summary (auto-generated by scripts/summarize.py)\n"], {}
    for f in (e1, e2, e3, e4, e5, u1, u2):
        try:
            f(md, js)
        except Exception as ex:  # keep other sections if one experiment is incomplete
            md.append(f"\n> {f.__name__}: summary failed: {ex!r}\n")
            print(f"{f.__name__} failed: {ex!r}", file=sys.stderr)
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    (OUT / "summary.json").write_text(json.dumps(js, indent=2, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main()
