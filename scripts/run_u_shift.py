"""UNSW-NB15: benign distribution shift between the official training and testing files.

Same method as E3 (scripts/run_e3_temporal.py::shift_analysis): a LightGBM domain classifier
separates benign training-file flows from benign testing-file flows (grouped 50/50 split by
feature vector), plus per-feature PSI. Data = leakage-controlled preparation (no test vector that
also occurs in the training file). Output: results/u_shift_unsw/<run>/shift_analysis.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402
from iceptaml.data_unsw import CATEGORICAL, load_unsw_nb15, prepare_unsw  # noqa: E402
from iceptaml.experiment import load_config  # noqa: E402
from iceptaml.tracking import ROOT, Run  # noqa: E402
from run_e3_temporal import shift_analysis  # noqa: E402


def main():
    cfg = load_config("configs/unsw_nb15.yaml")
    run = Run("u_shift_unsw", cfg)
    df, feats, plog = prepare_unsw(load_unsw_nb15(ROOT / cfg["dataset"]["raw_dir"]), cfg["prepare"]["deduplicate"],
                                   cfg["prepare"]["exclude"], cross_partition="drop_test")
    out = {str(s): shift_analysis(df, feats, cfg, s, run.log, ref_day="train", days=["test"]) for s in cfg["seeds"]}
    # which kinds of benign traffic changed: share of each categorical level among benign flows
    ben = df[df["is_attack"] == 0]
    cats = {}
    for c in CATEGORICAL:
        t = pd.crosstab(ben[c], ben["day"], normalize="columns")
        t["abs_change"] = (t["test"] - t["train"]).abs()
        cats[c] = t.sort_values("abs_change", ascending=False).head(8).round(4).to_dict(orient="index")
    out["benign_categorical_shares"] = cats
    run.log.info("benign categorical shares (train vs test): %s", cats)
    run.write_json("shift_analysis.json", out)
    run.log.info("done")


if __name__ == "__main__":
    main()
