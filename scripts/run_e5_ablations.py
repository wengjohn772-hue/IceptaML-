"""E5 - Ablations of data-handling decisions (in-distribution setting, LightGBM + cascade).

  reference          dedup + grouped split, Attempted->benign, no Dst Port  (headline protocol)
  naive_no_dedup     NO dedup + row-level random split  (common literature protocol)
  dedup_naive_split  dedup + row-level split (isolates the grouping effect)
  attempted_drop     '- Attempted' flows removed
  attempted_attack   '- Attempted' flows labelled as their parent attack
  with_dst_port      Dst Port added as a feature (shortcut-learning check)

Usage: uv run python scripts/run_e5_ablations.py [--seeds 0]
"""
import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iceptaml import splits  # noqa: E402
from iceptaml.experiment import fit_eval, load_config, load_prepared  # noqa: E402
from iceptaml.tracking import Run  # noqa: E402

VARIANTS = {
    "reference": ({}, "group"),
    "naive_no_dedup": ({"deduplicate": False}, "naive"),
    "dedup_naive_split": ({}, "naive"),
    "attempted_drop": ({"attempted_policy": "drop"}, "group"),
    "attempted_attack": ({"attempted_policy": "attack"}, "group"),
    "with_dst_port": ({"include_port": True}, "group"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    a = ap.parse_args()
    base = load_config(a.config)
    run = Run("e5_ablations", {**base, "seeds": a.seeds, "variants": {v: VARIANTS[v] for v in a.variants}})
    out = []
    for v in a.variants:
        prep_over, split_kind = VARIANTS[v]
        cfg = load_config(a.config, prepare=prep_over)
        df, feats, plog = load_prepared(cfg)
        run.write_json(f"prepare_log_{v}.json", plog)
        for seed in a.seeds:
            fn = splits.random_group if split_kind == "group" else splits.naive_random
            sp = fn(df, seed, cfg["split"]["val_frac"], cfg["split"]["test_frac"])
            r = fit_eval(df, feats, sp, cfg, seed, run, task="binary", supervised=["lightgbm"],
                         anomaly=[cfg["hybrid"]["anomaly"]],
                         tag=v, measure_latency=False, save_scores=False)
            r.update({"variant": v, "prepare": cfg["prepare"], "split_kind": split_kind, "n_rows": len(df)})
            out.append(r)
            run.write_json("results.json", out)
            run.log.info("%s: train/test identical-vector overlap = %d", v, r["train_test_hash_overlap"])
        del df
        gc.collect()
    run.log.info("done")


if __name__ == "__main__":
    main()
