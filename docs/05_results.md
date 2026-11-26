# Results, Findings and Limitations

All numbers below come from `results/summary/tables.md` and `summary.json`, which
`scripts/summarize.py` generates from the run directories listed in §0. A few figures
were derived directly from those runs' `results.json` and `scores_*.parquet` files; the
text says so where that happens. Test partitions were never used to make a modelling
choice (see `03_methodology.md` §3).

**Notation.**
- *Detection rate* = share of attack flows flagged (recall).
- *FPR* = share of benign test flows flagged.
- *Cascade* = LightGBM → k-NN cascade (§4.3 of the methodology).
- *Control* = the same LightGBM with its threshold lowered to the cascade's validation
  FPR.
- Values for E1 and E3 are mean ± sample SD over seeds 0, 1 and 2. E2, E4 and E5 use
  seed 0 only.

## 0. Run provenance

| Experiment | Run directory | `code_sha256` (prefix) |
|---|---|---|
| E1 binary | `results/e1_in_distribution/20261124T214652Z` | `1f08140f7748c458` |
| E1 multiclass (re-run after the fix in §2.2) | `results/e1_in_distribution/20261125T035820Z` | `2632d65c5f3584a4` |
| E2 family holdout | `results/e2_family_holdout/20261124T233526Z` | `1f08140f7748c458` |
| E3 temporal | `results/e3_temporal/20261125T013646Z` | `1f08140f7748c458` |
| E4 adaptive | `results/e4_adaptive/20261125T021955Z` | `1f08140f7748c458` |
| E5 ablations | `results/e5_ablations/20261125T030258Z` | `1f08140f7748c458` |
| U1 UNSW-NB15 official split | `results/u1_unsw_official/20261126T140652Z` | `cb44f2224b8ff6c7` |
| U2 UNSW-NB15 family holdout | `results/u2_unsw_family_holdout/20261126T145630Z` | `26658ebeea11e59c` |
| UNSW-NB15 benign shift | `results/u_shift_unsw/20261126T152512Z` | `e8052accde88aed5` |

The three UNSW hashes differ from one another only because scripts that these runs do
not execute (the shift script and the summary script) were edited between runs. The
library code, `run_u_unsw.py` and the configuration are the same.

The only code change between the two CIC-IDS2017 hashes is the LightGBM multiclass setting
(`TASK_PARAMS` in `models.py`) plus a change to how `summarize.py` picks runs. Neither
affects the binary task, which is all that E2–E5 use.

### 0.1 Leakage check: train ∩ test identical feature vectors

The overlap is **0** in every E1 run, every E5 run without a naive split, and every E2,
E3 and E4 run except those listed below.

| Run | Overlap |
|---|---|
| E2, PortScan held out | 60 |
| E3, each seed | 1 |
| E4, Friday cumulative | 96 |
| E4, Friday sliding | 83 |

Each non-zero overlap was checked by rebuilding the split. **In every case, the shared
vectors are labelled BENIGN in training and PortScan in test.** These are the
label-conflicting probe flows found in the dataset audit (§3.4). The model was trained
to call these exact vectors benign, so they make the test *harder*, not easier. No
vector with the *same* label appears on both sides of any split.

## 1. Summary of hypotheses

Verdicts are given for CIC-IDS2017, the primary dataset. The last column gives the
outcome of the replication on UNSW-NB15 (§7).

| Hypothesis | Verdict (CIC-IDS2017) | Key evidence | UNSW-NB15 replication |
|---|---|---|---|
| H1: trees reach very high F1 on known attacks; LR is worse | **Confirmed** | F1: RF, LightGBM and XGBoost 0.9995–0.9996; LR 0.9696. FPR: trees 0.01%; LR 0.43%. Multiclass macro-F1: trees 0.969–0.985; LR 0.610 | Direction holds, but far from "very high": tree F1 is 0.81 at 25% FPR on the official test file; multiclass macro-F1 is 0.56–0.58 |
| H2: supervised detection of an unseen family is far lower and varies by family | **Confirmed** | LightGBM detects an unseen family at 0–6% for 7 of 8 families. DDoS is the exception (99.6%) | **Not replicated:** LightGBM detects unseen categories at 82–100%, except Fuzzers (18%) |
| H3: a benign-trained anomaly detector catches some unseen families that supervised models miss | **Confirmed for k-NN; rejected for Isolation Forest** | k-NN: BruteForce 99.6%, Heartbleed 100%, Infiltration 96.9%, DoS 80.8%, PortScan 69.3%. Isolation Forest ≤ 37.5% on every family | **Not replicated:** k-NN averages 45% against 87% for LightGBM, and is better on no category |
| H4: the cascade raises unseen-family detection over the classifier, for ≤ 1 pp extra FPR | **Confirmed in-distribution; the FPR budget fails under temporal drift** | E2: unseen-family detection averaged over 8 families rises from 13.3% to 75.0% at FPR ≈ 1.0%. E3: test FPR is 2.6% against a 1.0% calibrated budget | **Not replicated:** +0.6 pp mean unseen detection for +1.0 pp FPR (U2); on the official test file the cascade adds +3.5 pp FPR |
| H5: the cascade beats the matched-FPR control | **Partially supported: it depends on the family; no overall dominance** | Cascade wins on PortScan, BruteForce and Infiltration. Control wins on DoS, WebAttack and Bot. Tie on known attacks (E1) | **Rejected:** within ±1.5 pp of the control on all 9 categories; the control is ahead on average (87.7% vs 87.6%) and on U1 F1 |

## 2. RQ1: known attacks (E1, grouped random split)

### 2.1 Binary detection

| Detector | F1 | Recall | FPR | PR-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.9696 ± 0.0007 | 0.9619 ± 0.0012 | 0.43% | 0.9943 |
| Random Forest | 0.9995 ± 0.0001 | 0.9994 ± 0.0001 | 0.01% | 0.9999 |
| LightGBM | 0.9996 ± 0.0001 | 0.9996 ± 0.0001 | 0.01% | 1.0000 |
| XGBoost | 0.9996 ± 0.0000 | 0.9996 ± 0.0001 | 0.01% | 1.0000 |
| Isolation Forest | 0.0079 ± 0.0061 | 0.0042 ± 0.0033 | 1.02% | 0.3775 |
| Autoencoder | 0.2898 ± 0.1314 | 0.1828 ± 0.0907 | 0.99% | 0.6931 |
| k-NN distance | 0.8113 ± 0.0143 | 0.7177 ± 0.0216 | 0.99% | 0.9334 |
| Cascade | 0.9746 ± 0.0005 | 0.9997 ± 0.0001 | 0.99% | 0.9997 |
| Control | 0.9743 ± 0.0007 | 0.9999 ± 0.0000 | 1.01% | 1.0000 |

**Known attacks.** When test attacks belong to families seen in training, the three tree
ensembles are almost perfect and indistinguishable from one another. Logistic regression
is clearly worse: its FPR is 40 times higher. This supports H1.

**Cascade on known attacks.** The cascade lowers F1 (0.9746 against 0.9996), because it
spends a 1% FPR budget on attacks the classifier already catches. It is statistically
tied with the control: the difference is 0.0003 F1, well within one SD. For known
attacks, the anomaly stage therefore adds cost and no benefit.

**Anomaly detectors.**
- The autoencoder's results vary widely between seeds (F1 SD 0.13).
- Isolation Forest is close to useless at an operational FPR of 1%, although its
  ROC-AUC is 0.868.

### 2.2 Multiclass (attack family)

**Training failure found and fixed.** In the first E1 run, LightGBM multiclass
collapsed: macro-F1 was 0.227 ± 0.191, and 65% of benign test flows were assigned to
tiny classes. A diagnostic on the seed-0 *validation* split showed numerical divergence.

- **Symptom:** validation multi-logloss was 0.0008 at iteration 150 and 5.08 at
  iteration 200.
- **Cause:** with "balanced" class weights, per-flow weights range from 0.13 (BENIGN)
  to 16,320 (Heartbleed). LightGBM's default `min_child_weight` of 10⁻³ then allows
  near-empty leaves with extreme outputs.
- **Fix:** setting `min_child_weight=1`, which is XGBoost's default, removed the
  divergence. Validation macro-F1 rose from 0.425 to 0.980.

The fix applies only to the weighted multiclass task, and only the E1 multiclass task
was re-run. The superseded run is kept for transparency
(`results/e1_in_distribution/20261124T214652Z`, multiclass entries).

After the fix, the per-family F1 results (mean ± SD over 3 seeds; test support from seed 0) are:

| Family (test n) | Logistic Regression | Random Forest | LightGBM | XGBoost |
|---|---|---|---|---|
| BENIGN (287,502) | 0.9905 | 0.9999 | 0.9999 | 0.9999 |
| DoS (34,272) | 0.9915 | 0.9999 | 0.9999 | 1.0000 |
| DDoS (19,025) | 0.9993 | 1.0000 | 1.0000 | 1.0000 |
| BruteForce (1,391) | 0.8941 | 0.9992 | 0.9994 | 0.9999 |
| PortScan (335) | 0.2761 | 0.9422 | 0.9469 | 0.9446 |
| Bot (148) | 0.4587 | 0.9920 | 0.9955 | 0.9955 |
| WebAttack (38) | 0.0303 | 0.9328 | 0.9516 | 0.9433 |
| Infiltration (6) | 0.2240 | 0.9697 | 0.9697 | 0.9697 |
| Heartbleed (2) | 0.6222 | 0.8889 | 1.0000 | 0.8889 |
| **Macro-F1** | 0.6096 ± 0.0462 | 0.9694 ± 0.0200 | **0.9848 ± 0.0104** | 0.9713 ± 0.0167 |
| Benign → any-attack FPR | 1.86% | 0.01% | 0.01% | 0.01% |

**Fixed-model reproducibility.** Re-running the unchanged models (LR, RF, XGBoost)
reproduced their earlier multiclass results exactly.

**Tree ensembles.** All three attribute known attacks to the right family almost
perfectly.

**Hardest families.**
- PortScan (F1 ≈ 0.94–0.95) is limited by the benign-identical probe vectors.
- WebAttack (≈ 0.93–0.95) has 38 test flows.
- Heartbleed (2 test flows) and Infiltration (6) are too small for stable estimates.
  For example, Heartbleed's SD of 0.19 comes from one flow changing class.

**Logistic regression.** It cannot separate the small families (macro-F1 0.61).

Confusion matrices: `results/summary/e1_confusion_<model>.png`.

### 2.3 Resource overhead and latency (binary, mean over 3 seeds)

| Model | Train time | Model size | Batch µs/flow | Single-flow latency, median |
|---|---|---|---|---|
| Logistic Regression | 39 s | < 0.01 MB | 0.06 | 0.31 ms |
| Random Forest | 263 s | 12.5 MB | 4.3 | 17.4 ms |
| LightGBM | 52 s | 2.7 MB | 11.8 | 0.69 ms |
| XGBoost | 66 s | 1.0 MB | 4.1 | 0.37 ms |
| k-NN distance | 0.05 s (stores 100k flows) | 24.2 MB | 422 | 8.0 ms |
| **Cascade** (LightGBM + k-NN, additive estimate) | — | 26.9 MB | **≈ 430** | **≈ 8.0–9.4 ms** |

These are inference costs on *completed* flow records. CICFlowMeter only emits a record
when the flow ends or times out after up to 120 s, so end-to-end detection delay is
dominated by flow assembly, not by the model.

**Deployment cost.** The k-NN stage is the bottleneck: about 2,400 flows/s on 8 cores,
against about 85,000 flows/s for LightGBM. An approximate nearest-neighbour index or a
smaller reference set would be needed at line rate. This was not evaluated.

## 3. RQ2: unseen attack families (E2, leave one family out; seed 0)

Each cell is the detection rate on the family that was left out of training and
validation. Benign FPR is about 0.01% for the tree models and 1.0% for the anomaly
detector, the cascade and the control in every holdout run.

| Held-out family (n) | LightGBM | XGBoost | k-NN | Cascade | Control |
|---|---|---|---|---|---|
| DoS (171,362) | 0.95% | 14.99% | 80.80% | 80.98% | **99.86%** |
| DDoS (95,123) | 99.57% | 98.70% | 100% | 100% | 100% |
| PortScan (1,673) | 6.10% | 5.50% | 69.28% | **69.46%** | 12.73% |
| BruteForce (6,953) | 0.00% | 0.03% | 99.61% | **99.61%** | 6.56% |
| WebAttack (190) | 0.00% | 0.53% | 47.37% | 47.37% | **99.47%** |
| Bot (738) | 0.00% | 0.00% | 5.96% | 5.96% | **14.50%** |
| Infiltration (32) | 0.00% | 0.00% | 96.88% | **96.88%** | 90.62% |
| Heartbleed (11) | 0.00% | 0.00% | 100% | 100% | 100% |
| **Unweighted mean over the 8 families** | 13.3% | — | 75.0% | **75.0%** | 65.5% |

(Means computed from `results.json`. Figure: `results/summary/e2_unseen_family_heatmap.png`.)

**H2: supervised detection of an unseen family.** All four supervised models
essentially fail on an unseen family, except for DDoS. DDoS flows look like the DoS
flows seen in training. Supervised NIDS results from random splits, such as those in
§2.1, therefore do **not** carry over to new attack types.

**H3: benign-trained anomaly detection.**
- k-NN distance detects five families at ≥ 69% that every supervised model misses.
- It fails on Bot (6%). Bot's command-and-control flows look like normal benign
  traffic.
- Isolation Forest stays at ≤ 37.5%. The autoencoder is only useful on the two tiny
  families.

**H4: the cascade against LightGBM alone.**
- Unseen-family detection rises from 13.3% to 75.0% (unweighted mean) at test FPR
  1.00–1.02%.
- Known-family detection stays at ≥ 99.87% (tables.md, "remaining KNOWN families").
- The cascade's unseen-family results are almost exactly k-NN's. What the cascade adds
  is the classifier's known-attack accuracy: on known families, k-NN alone catches only
  62–99%.

**H5: cascade against the matched-FPR control.** The result is mixed and depends on the
family.

- **The cascade wins clearly on 3 families:**
  - PortScan: +56.7 pp;
  - BruteForce: +93.1 pp;
  - Infiltration: +6.3 pp, but that is only 2 of 32 flows.
- **The control wins clearly on 3 families:**
  - DoS: +18.9 pp;
  - WebAttack: +52.1 pp;
  - Bot: +8.5 pp.
- **Two ties.**

The control's results show that LightGBM's *ranking* often generalises to new families
even though its 0.5 threshold does not. Lowering the threshold to 1% FPR recovers 99.9%
of unseen DoS. On average the cascade is ahead (75.0% against 65.5%), but this rests on
a single seed and is driven by two families, so the claim we can support is narrower:
**the anomaly stage helps on families whose flows look unlike any attack seen in
training (scans, brute force). It loses to a lower classifier threshold on families
whose flows look like known attacks (DoS, web attacks).**

## 4. RQ3: later traffic and distribution shift (E3: train Mon–Wed, test Thu–Fri)

### 4.1 Benign shift relative to Monday

**Benign traffic shifts in a way a model can detect.** A domain classifier separates
each day's benign flows from Monday's with ROC-AUC 0.70–0.73.

**The shift is spread thinly across features.** The mean PSI is ≤ 0.016, and no feature
has PSI > 0.25. The shift is not larger on the test days (Thu/Fri 0.726) than on
Tue/Wed (0.70).

### 4.2 Detection on Thursday and Friday

Every attack family on Thursday and Friday is absent from Monday–Wednesday training.

| Detector | F1 | Recall | FPR | PR-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.9687 ± 0.0013 | 0.9735 | 0.70% | 0.9835 |
| Random Forest | 0.9647 ± 0.0161 | 0.9321 ± 0.0299 | 0.00% | 0.9934 |
| LightGBM | **0.0009** ± 0.0005 | 0.0005 | 0.00% | **0.9961** |
| XGBoost | 0.6171 ± **0.5066** | 0.5615 ± 0.4723 | 0.00% | 0.9964 |
| k-NN distance | 0.9316 ± 0.0013 | 0.9916 | 2.63% | 0.8601 |
| Cascade | 0.9317 ± 0.0013 | 0.9917 | **2.63%** | 0.8650 |
| Control | **0.9492** ± 0.0010 | 0.9856 | 1.75% | 0.9961 |

**Ranking holds, threshold doesn't.**
- LightGBM's PR-AUC is 0.996, but its recall at the default threshold is 0.05%.
- From the saved scores (seed 0), unseen DDoS has a median LightGBM score of 0.011. That
  is far above benign (≈ 0.0000) but far below 0.5.
- XGBoost (median 0.72) and RF (0.60) happen to land near 0.5. This is why their recall
  swings from one seed to the next.
- Under temporal shift, the default probability threshold is not a reliable operating
  point.
- Logistic regression is the most *stable* supervised model here. Its smoother decision
  function extrapolates to unseen DDoS (99.95% flagged).

**Calibration does not transfer.** τ_a was calibrated to add 1.0% FPR on Mon–Wed
validation flows, but the test FPR was 2.61–2.70% on Thu–Fri. The control drifted less,
to 1.75%. **The anomaly stage's FPR guarantee holds only when benign traffic matches
the calibration period.** This is the cascade's main weakness.

**Cascade against control, per family.**

| Family | Cascade | Control |
|---|---|---|
| PortScan | **98.7%** | 60.0% |
| Infiltration | **96.9%** | 86.5% |
| Bot | **6.1%** | 0.0% |
| WebAttack | 47.9% | **100%** |
| DDoS | 100% | 100% |

Overall F1 and PR-AUC favour the control. The cascade's extra FPR outweighs its gains
on the small families.

## 5. RQ4: adaptive retraining (E4, day-by-day replay, one-day label delay; seed 0)

Recall (FPR in brackets).

| Test day (new families that day) | Strategy | LightGBM | Cascade | Control |
|---|---|---|---|---|
| Wed (DoS, Heartbleed) | static Mon+Tue | 0.00% (0.00%) | **81.16%** (1.59%) | 4.51% (3.09%) |
| | sliding Tue | 0.00% (0.00%) | **94.26%** (2.43%) | 2.82% (1.69%) |
| Thu (WebAttack, Infiltration; 222 attack flows) | static | 0.00% | 54.50% (3.54%) | 39.64% (1.98%) |
| | cumulative Mon–Wed | 0.45% | 54.95% (3.41%) | **96.40%** (2.17%) |
| | sliding Wed | 1.80% | 57.21% (3.74%) | 65.32% (0.86%) |
| Fri (DDoS, PortScan, Bot) | static | 0.00% | **99.26%** (1.84%) | 1.02% (1.26%) |
| | cumulative Mon–Thu | 0.02% | 98.76% (1.48%) | 98.47% (1.33%) |
| | sliding Thu | 0.00% | 98.23% (1.96%) | 95.28% (1.57%) |

**Findings.**

1. **Retraining alone does not help the classifier at its default threshold.** In this
   dataset, each day brings attack families that were never seen before. A one-day
   label delay means the classifier is never trained on the attacks it is tested on.
   LightGBM recall stays at ≤ 1.8% under every strategy.
   - RF is the exception: its cumulative Friday recall is 88.75%, because DDoS
     resembles Wednesday's DoS.
   - This is the time × attack-type confound described in the dataset audit (§5). It
     limits what E4 can say about drift adaptation in general.
2. **The cascade is the most robust to *which* data it was trained on.** Its recall
   hardly depends on the strategy, because the k-NN stage needs only benign data.
   - On the first day each new family appears (Wednesday; Friday static), it is the
     only detector that works: 81–99% against ≤ 5% for the control.
3. **The control profits most from retraining.** On Thursday, cumulative retraining
   raises its recall from 39.6% to 96.4%; on Friday, from 1.0% to 98.5%. Once enough
   attack diversity has been seen, a lowered classifier threshold catches up with the
   cascade or beats it.
4. **FPR is above the 1% calibration in most cells (0.9–3.7%).** This confirms the
   drift-calibration finding of E3.
5. **Thursday's F1 is low for every detector (≤ 0.11).** There are only 222 attack
   flows against a full day of benign traffic, so even a 1–3% FPR produces far more
   false alerts than true ones. The base-rate problem is what limits deployment here.

## 6. RQ6: data-handling decisions (E5, LightGBM, seed 0)

| Variant | Test rows | Train∩test vectors | F1 | FPR | Cascade F1 |
|---|---|---|---|---|---|
| reference (dedup + grouped split) | 342,719 | 0 | 0.9995 | 0.01% | 0.9741 |
| naive: no dedup, row-level split | 420,157 | 25,738 | 0.9877 | 0.40% | 0.9699 |
| dedup, row-level split | 342,715 | 18 | 0.9996 | 0.01% | 0.9742 |
| Attempted → dropped | 341,176 | 0 | 0.9995 | 0.01% | 0.9747 |
| Attempted → parent attack | 342,837 | 0 | 0.9976 | 0.05% | 0.9728 |
| with Dst Port (dedup includes port) | 368,066 | 0 | 0.9889 | 0.34% | 0.9688 |

**The naive protocol scored lower, not higher.** This contradicts the usual expectation
that skipping deduplication inflates results. The cause is in `results.json`:

- Without deduplication, the test set contains **31,830 PortScan flows instead of 335**.
- Most of these are repeated copies of probe vectors that also occur as BENIGN (audit
  §3.4).
- They produce most of the 1,327 false positives and 814 missed attacks, against 25 and
  25 for the reference.

So on this dataset, skipping deduplication mainly **changes the test population**. It
weights the score towards ambiguous scans that no model can separate. The variants are
**not evaluated on the same test set**, so their F1 values are not directly comparable.

**Grouped splitting adds little once the data is deduplicated.** Only 18 vectors (the
label-conflict ones) can cross a row-level split.

**Attempted flows.** Labelling them as their parent attack costs a little (FPR 0.01% →
0.05%). This is consistent with them having no attack content.

**Dst Port.** Adding the port did not improve results. Part of the reason is that
deduplication with port included keeps 18,142 PortScan probes that differ only by port.
Because the test sets differ, this variant does not isolate the port's own predictive
effect.

## 7. Secondary benchmark: UNSW-NB15 (U1, U2)

The second dataset was run with the models, hyperparameters, preprocessing rules,
cascade design and FPR budget fixed on CIC-IDS2017 (`configs/unsw_nb15.yaml`). Nothing
was tuned on UNSW-NB15. The dataset audit is in `02_dataset_audit.md`, Part B. Values
are mean ± SD over seeds 0–2.

### 7.1 U1: official training/testing files

**Binary results.**

| Detector | As published: F1 | FPR | Leakage-controlled: F1 | FPR | PR-AUC | Leakage-controlled, no TTL: F1 | FPR |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.7750 | 33.99% | 0.7664 ± 0.0005 | 33.70% | 0.9041 | 0.7264 | 34.95% |
| Random Forest | 0.8168 | 26.33% | 0.8099 ± 0.0006 | 26.05% | 0.9458 | 0.8065 | 26.45% |
| LightGBM | 0.8199 | 25.39% | 0.8138 ± 0.0010 | 24.97% | 0.9589 | 0.8104 | 25.07% |
| XGBoost | 0.8141 | 25.54% | 0.8076 ± 0.0017 | 25.13% | 0.9515 | 0.8034 | 25.56% |
| Isolation Forest | 0.0157 | 0.96% | 0.0166 ± 0.0280 | 0.70% | 0.5797 | 0.0961 | 0.69% |
| Autoencoder | 0.5143 | 2.23% | 0.4762 ± 0.0209 | 2.25% | 0.8041 | 0.4427 | 1.94% |
| k-NN distance | 0.6134 | 4.33% | 0.5898 ± 0.0178 | 4.39% | 0.8198 | 0.5423 | 4.22% |
| Cascade | 0.8027 | 28.85% | 0.7957 ± 0.0013 | 28.48% | 0.9008 | 0.7941 | 28.47% |
| Control | 0.8114 | 27.37% | 0.8050 ± 0.0014 | 26.96% | 0.9589 | 0.8017 | 27.25% |

(Values from `results/u1_unsw_official/20261126T140652Z/results.json`; full tables in
`tables.md`.)

**Multiclass macro-F1** (`attack_cat`, 10 classes):

| Model | As published | Leakage-controlled | No TTL |
|---|---|---|---|
| Logistic Regression | 0.373 | 0.385 | 0.371 |
| Random Forest | 0.537 | 0.556 | 0.536 |
| LightGBM | 0.555 | 0.574 | 0.561 |
| XGBoost | 0.559 | 0.578 | 0.560 |

**Findings.**

1. **The official test file is a distribution-shift test.** The classifiers' benign FPR
   is 25–34% on the testing file, against about 8–9% on the validation split drawn
   from the training file. The validation figure comes from the cascade calibration
   (`val_fpr` 0.089–0.094 in `results.json`).
   - A domain classifier separates benign training-file flows from benign testing-file
     flows with **ROC-AUC 0.925–0.928** (3 seeds; `results/u_shift_unsw/`). For
     comparison, CIC-IDS2017 day-to-day shift was 0.70–0.73.
   - 6 of about 57 features have PSI > 0.25. The most shifted are `ackdat` (0.42) and
     the three TTL features (0.31–0.33), followed by destination byte and load counts.
   - Benign traffic in the testing file has more `service = "-"` flows (72% against
     63%) and fewer DNS flows (9% against 14%).
   - Attack recall stays at 96–98%, so it is the benign side that does not generalise.
2. **The official split leaks, but only a little.** Removing the 2,031 test rows whose
   feature vector also occurs in the training file lowers F1 by about 0.006 for every
   classifier. That is consistent with the audit: only 10% of test rows (raw) appear
   in training.
3. **The TTL artefact matters only for the linear model.**
   - Dropping `sttl`, `dttl` and `ct_state_ttl` lowers tree-model F1 by 0.003–0.004.
   - Logistic regression drops from 0.766 to 0.726 (recall 0.97 → 0.90).
   - So the tree models do not depend on the TTL shortcut, while the linear model
     partly does.
4. **Multiclass performance is limited by label quality.**
   - Macro-F1 is 0.56–0.58.
   - Per-class F1 is lowest for Analysis (0.08), Backdoor (0.31), Fuzzers (0.39),
     Shellcode (0.43) and DoS (0.45).
   - Analysis, Backdoor and DoS are among the classes with most label conflicts in the
     audit: 40,400 rows share a feature vector with a different class, mostly DoS and
     Exploits.
   - Shellcode has almost no conflicts. Its low F1 reflects confusion with the larger
     classes.
5. **The cascade does not help on UNSW-NB15.** On every variant it has lower F1 and
   higher FPR than the control: about 1.5 pp more FPR for the same recall. The cascade
   was calibrated on validation flows from the training file, so its anomaly threshold
   is miscalibrated on the shifted testing file. k-NN alone reaches 4.4% FPR against a
   1.0% target. This repeats the calibration-drift weakness seen in E3/E4.

### 7.2 U2: leave one attack category out (grouped split over both files, seeds 0–2)

| Held-out category (n) | LightGBM | k-NN | Cascade | Control | Cascade − control (pp) |
|---|---|---|---|---|---|
| Analysis (2,032) | 82.27% | 68.03% | 83.86% | 82.38% | +1.48 |
| Backdoor (1,880) | 99.91% | 74.50% | 99.91% | 99.95% | −0.04 |
| DoS (5,500) | 98.39% | 53.01% | 98.52% | 98.60% | −0.08 |
| Exploits (27,434) | 95.86% | 51.46% | 96.22% | 96.17% | +0.05 |
| Fuzzers (20,960) | 18.01% | 11.09% | 20.56% | 22.07% | −1.50 |
| Generic (7,599) | 99.74% | 89.69% | 99.82% | 99.79% | +0.03 |
| Reconnaissance (9,991) | 94.94% | 18.72% | 95.05% | 96.13% | −1.08 |
| Shellcode (1,456) | 94.05% | 1.95% | 94.25% | 94.71% | −0.46 |
| Worms (171) | 99.81% | 37.82% | 99.81% | 99.81% | 0.00 |
| **Mean** | **87.0%** | 45.1% | 87.6% | **87.7%** | −0.18 |
| Benign FPR (mean) | 5.6% | 1.0% | 6.7% | 6.6% | |

(Means computed from `summary.json`. Seed SD of the cascade's detection rate is ≤ 1.2 pp
for every category; figure `results/summary/u2_unseen_family_heatmap.png`.)

**Overlap check.** Train ∩ test identical vectors are non-zero, at 7–1,343 per run.
Rebuilding the split (DoS and Generic, seed 0) shows **no same-label pairs**: every
shared vector is a label-conflict vector, labelled with another category in training.
By construction, pooled deduplication on (vector, class) plus grouped splitting allows
no other kind of overlap.

**Findings.**

1. **H2 does not replicate.** A supervised classifier trained without a category still
   detects that category at 82–100%, except Fuzzers.
   - UNSW-NB15 categories share flow-level traits (e.g. `state = INT`, specific TTLs,
     `proto` levels used only by attacks) that separate *any* attack from benign.
   - CIC-IDS2017 families, by contrast, are distinct in feature space.
   - So "unseen attack" difficulty is a property of the dataset, not of the models.
2. **Fuzzers is the hard case, and it also drives the false positives.**
   - Held-out Fuzzers is detected at only 18–22%.
   - When Fuzzers is *excluded* from training, the classifiers' benign FPR falls from
     about 6% to about 1%.
   - So Fuzzers flows resemble benign flows. Learning them makes the classifier flag
     benign traffic.
3. **H3 does not replicate.** k-NN (mean 45%) is weaker than the supervised models on
   every category. Isolation Forest is again near zero, apart from Generic, where its
   results are unstable across seeds (19 ± 18%).
4. **H5 is rejected on this dataset.** The cascade and the control are within ±1.5 pp
   on every category, which is comparable to the seed SD. The control is ahead on
   average.

### 7.3 What the two datasets say together

| Question | CIC-IDS2017 | UNSW-NB15 |
|---|---|---|
| Known-attack performance (tree ensembles) | F1 0.9996, FPR 0.01% | F1 0.81 at FPR 25% on the official test file; about 90% known-category detection at about 6% FPR on grouped splits (U2) |
| Supervised detection of an unseen family | 0–6% for 7 of 8 families | 82–100% for 8 of 9 categories |
| Benign k-NN as a detector of unseen families | Strong (mean 75%) | Weak (mean 45%) |
| Cascade − matched-FPR control | Depends on the family: −52 to +93 pp; mean +9.5 pp (single seed) | −1.5 to +1.5 pp; mean −0.2 pp (3 seeds) |
| Benign shift between partitions | Domain AUC 0.70–0.73 (days) | Domain AUC 0.93 (official files) |
| Anomaly-threshold calibration under shift | Breaks (1% → 2.6%) | Breaks (1% → 4.4%) |

The cascade's benefit is **conditional on the dataset**. It helps when unseen attacks lie
outside the classifier's learned attack region but far from benign traffic, as in
CIC-IDS2017 scans and brute force. It gives nothing when the classifier's attack region
already generalises (UNSW-NB15), or when the new attack looks benign (Bot; Fuzzers). The
two findings that hold on both datasets are:

- **the calibration of the anomaly threshold does not survive benign drift;**
- **Isolation Forest is not a useful detector at an operational FPR.**

## 8. Negative findings (reported deliberately)

1. **Isolation Forest, the most common anomaly baseline in NIDS papers, failed.**
   - Recall at 1% FPR: 0.4% in E1; ≤ 37.5% for every unseen family.
   - The first cascade design, with IF as the anomaly stage, lost to the matched-FPR
     control (unseen DoS: 2.1% against 99.9%; `results/_superseded/`).
   - This led to the validation-only selection of k-NN.
2. **The proposed cascade is not uniformly better than a simpler alternative.** The
   matched-FPR control:
   - matches it on known attacks;
   - beats it on 3 of 8 unseen families;
   - has better overall F1 and PR-AUC on Thursday/Friday.
3. **The cascade's FPR guarantee breaks under benign drift.** FPR was 2.6× the
   calibrated level in E3, and up to 3.7% in E4.
4. **High offline scores ≠ deployable thresholds.** LightGBM had PR-AUC 0.996 and recall
   0.05% on the same E3 test set.
5. **LightGBM multiclass silently diverged** under balanced class weights (§2.2). It was
   caught only because the per-class results were implausible.
6. **The naive split did not inflate scores** in E5, contrary to expectation (§6).
7. **The proposed cascade gives no benefit on UNSW-NB15** (§7).
   - On the official split it is worse than the control.
   - In the family holdout it is within ±1.5 pp of the control.
   - The CIC-IDS2017 gains on unseen families did not transfer to a second dataset.
8. **Official UNSW-NB15 test results reflect distribution shift as much as detection
   skill.** The benign FPR is 25% because benign traffic differs between the two
   official files (domain AUC 0.93), not because attacks are missed.

## 9. Limitations

- **Seeds.**
  - E2, E4 and E5 use one seed, so there are no confidence intervals. Differences of a
    few points between the cascade and the control (e.g. Infiltration, Bot) are within
    plausible seed noise.
  - E1 and E3 use 3 seeds. That is enough to detect instability (XGBoost in E3), but
    not to estimate tight intervals.
- **Tiny families.** Infiltration (32 flows), Heartbleed (11) and WebAttack (190)
  results rest on a handful of flows. One flow of Heartbleed is 9 pp.
- **One testbed, one week, scripted attacks.**
  - Each day has different attack types, so the temporal (E3) and adaptive (E4) results
    confound *time* with *attack novelty*.
  - The benign traffic is synthetic (B-Profile).
- **Two datasets, both from lab testbeds.**
  - CIC-IDS2017 and UNSW-NB15 were both generated with scripted attacks and synthetic
    or emulated benign traffic. Neither is real production traffic.
  - UNSW-NB15 used the official partitioned files only. The full 2.54 M-record CSVs,
    which carry timestamps, were not used, so no temporal evaluation was done on
    UNSW-NB15.
  - Its attack share (55–68%) is unrealistic, so its precision figures do not reflect a
    deployment.
- **Design transferred, not re-tuned.** The cascade components (k-NN, 1% budget) were
  chosen on CIC-IDS2017 and applied unchanged to UNSW-NB15. A detector selected on
  UNSW-NB15 validation data might behave differently. This was a deliberate choice, to
  test transfer.
- **No hyperparameter tuning** (decision D5), apart from the LightGBM multiclass
  stability fix. Tuned models could change the size, but probably not the direction, of
  the unseen-family results: ranking generalises while thresholds don't.
- **The label delay is idealised.** E4 assumes perfect labels one day later.
- **Latency and flow assembly.**
  - Latency excludes flow assembly.
  - k-NN cost was measured with brute-force search only.
  - Timings come from one 8-core host shared with other applications.
- **Flow-feature ceiling.** Label-conflicting vectors (91,181 raw rows) set an error
  floor that no flow-feature model can get past.

## 10. Conclusions

1. On known attacks, with leakage controlled, gradient-boosted trees are essentially
   perfect on CIC-IDS2017 (F1 0.9996, FPR 0.01%). This does **not** tell us how they
   behave on new attacks, nor on other data.
   - On UNSW-NB15's official split the same models reach F1 0.81 at 25% FPR, mainly
     because benign traffic shifts between the two official files.
2. How well a supervised classifier detects an **unseen** attack family depends on the
   dataset.
   - On CIC-IDS2017 it detects almost nothing, except families similar to ones it was
     trained on.
   - On UNSW-NB15 it detects 82–100% of 8 of 9 unseen categories, because those
     categories share traits that separate attack from benign.
   - Conclusions about zero-day detection drawn from a single dataset are therefore not
     safe.
3. On CIC-IDS2017, a benign-trained k-NN anomaly stage cascaded after the classifier
   raises average unseen-family detection from 13% to 75% for a 1-point FPR cost, while
   keeping known-attack accuracy. Where the training data lacks similar attacks, it is
   the only method that detected a new family on its first day.
   - **This benefit did not replicate on UNSW-NB15** (+0.6 pp over the classifier;
     −0.2 pp against the control).
4. The proposed cascade **does not dominate** a properly matched baseline. Lowering the
   classifier's threshold to the same FPR is as good or better for families that
   resemble known attacks.
   - The cascade's FPR calibration degrades under benign drift on **both** datasets.
5. **Recommendation:** use both mechanisms.
   - Use the cascade for novelty coverage.
   - Re-calibrate its threshold regularly on recent benign traffic.
   - Report every hybrid NIDS against a matched-FPR control. Without one, this study
     would have credited the anomaly stage with gains that a lower threshold also
     achieves.
