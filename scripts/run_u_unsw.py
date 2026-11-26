"""UNSW-NB15 secondary benchmark (same models, preprocessing and cascade as CIC-IDS2017).

--mode official : U1. Official split: train/val grouped inside the official training file,
                  test = official testing file. Two variants:
                    as_published       - test file unchanged (many test vectors also occur in
                                         the training file; reported, not hidden);
                    leakage_controlled - test rows whose feature vector occurs in the training
                                         file are removed;
                    leakage_controlled_no_ttl - as above, without the TTL features
                                         (sttl, dttl, ct_state_ttl), which carry a testbed
                                         artefact (audit: sttl=31 is always benign).
                  Binary (with cascade + control) and multiclass (attack_cat).
--mode holdout  : U2. Leave-one-family-out on the pooled, deduplicated data (grouped split),
                  binary, seeds from config. Mirrors E2.

Usage: uv run python scripts/run_u_unsw.py --mode official|holdout [--seeds 0 1 2] [--families ...]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iceptaml import splits  # noqa: E402
from iceptaml.data_unsw import load_unsw_nb15, prepare_unsw  # noqa: E402
from iceptaml.experiment import fit_eval, load_config  # noqa: E402
from iceptaml.tracking import ROOT, Run  # noqa: E402

TTL_FEATURES = ["sttl", "dttl", "ct_state_ttl"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/unsw_nb15.yaml")
    ap.add_argument("--mode", choices=["official", "holdout"], required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--families", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config)
    seeds = a.seeds if a.seeds is not None else cfg["seeds"]
    pc = cfg["prepare"]
    raw = load_unsw_nb15(ROOT / cfg["dataset"]["raw_dir"])
    out = []
    if a.mode == "official":
        run = Run("u1_unsw_official", {**cfg, "seeds": seeds, "mode": a.mode})
        for variant, cp, extra in (("as_published", "keep", []), ("leakage_controlled", "drop_test", []),
                                   ("leakage_controlled_no_ttl", "drop_test", TTL_FEATURES)):
            df, feats, plog = prepare_unsw(raw, pc["deduplicate"], pc["exclude"] + extra, cross_partition=cp)
            run.write_json(f"prepare_log_{variant}.json", plog)
            run.log.info("[%s] %s", variant, {k: v for k, v in plog.items() if k != "family_counts_by_partition"})
            for seed in seeds:
                sp = splits.temporal(df, ["train"], ["test"], seed, val_frac=cfg["split"]["val_frac"])
                for task in ("binary", "multiclass"):
                    r = fit_eval(df, feats, sp, cfg, seed, run, task=task, hybrid=(task == "binary"),
                                 anomaly=None if task == "binary" else [], tag=f"{variant}_{task}")
                    r["variant"] = variant
                    out.append(r)
                    run.write_json("results.json", out)
    else:
        run = Run("u2_unsw_family_holdout", {**cfg, "seeds": seeds, "mode": a.mode})
        df, feats, plog = prepare_unsw(raw, pc["deduplicate"], pc["exclude"], cross_partition="pool")
        run.write_json("prepare_log.json", plog)
        fams = a.families or sorted(f for f in df["family"].unique() if f != "BENIGN")
        for fam in fams:
            for seed in seeds:
                sp = splits.family_holdout(df, fam, seed, val_frac=cfg["split"]["val_frac"],
                                           test_frac=cfg["split"]["test_frac"])
                r = fit_eval(df, feats, sp, cfg, seed, run, tag=f"holdout_{fam}", measure_latency=False)
                r["holdout_family"] = fam
                out.append(r)
                run.write_json("results.json", out)
                pf = {m: round(v["per_family_flagged"][fam]["flagged_rate"], 4) for m, v in r["models"].items()}
                pf["hybrid"] = round(r["hybrid"]["per_family_flagged"][fam]["flagged_rate"], 4)
                pf["control"] = round(r["hybrid"]["control_classifier_matched_fpr"]["per_family_flagged"][fam]["flagged_rate"], 4)
                run.log.info("UNSEEN %s seed=%d detection rate: %s", fam, seed, pf)
    run.log.info("done")


if __name__ == "__main__":
    main()
