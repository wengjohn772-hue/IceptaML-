# Methodology: Research Questions, Experimental Design and Protocol

## 1. Research questions

| RQ | Question | Experiment |
|---|---|---|
| RQ1 | How well do standard supervised classifiers detect and classify **known** attack families when leakage is controlled? | E1 |
| RQ2 | How well do supervised, anomaly-based and hybrid detectors detect an attack family **never seen in training**? | E2 |
| RQ3 | How much does benign traffic shift over time, and how do detectors perform on **later** traffic? | E3 |
| RQ4 | Does adaptive retraining with delayed labels keep detection reliable as the traffic distribution changes? | E4 |
| RQ5 | Does a classifier + anomaly-detector **cascade** give a measurable benefit over (a) the classifier alone and (b) the classifier with its threshold lowered to the same false-positive rate? | E1–E4 (cascade vs control) |
| RQ6 | How sensitive are results to data-handling decisions (deduplication, split grouping, "Attempted" labels, Dst Port)? | E5 |

**Hypotheses** (stated before the experiments were run; they are confirmed or rejected
in `05_results.md`):

- **H1:** On known attacks, tree ensembles reach very high F1. Logistic regression does
  worse.
- **H2:** Supervised detection of an unseen family is much lower than of known families,
  and varies widely between families.
- **H3:** A benign-trained anomaly detector detects some unseen families that a
  supervised classifier misses.
- **H4:** The cascade raises unseen-family detection over the classifier alone, for a
  bounded increase in FPR (budget: 1 percentage point).
- **H5 (the stricter test):** The cascade beats the **matched-FPR control**. If it does
  not, the benefit comes only from accepting more false positives, not from the anomaly
  component.

## 2. Data protocol

The data protocol is described in `02_dataset_audit.md`. In summary:

- corrected CIC-IDS2017; "Attempted" flows relabelled as BENIGN;
- 31 rows with negative duration dropped;
- deduplication on (feature vector, family): 1,713,571 flows;
- 77 candidate features; identifiers and Dst Port excluded.

## 3. Split strategies

| Strategy | Used in | Construction | What it measures |
|---|---|---|---|
| Grouped stratified random 60/20/20 | E1, E5 | Groups = identical feature vectors; stratified by family | Known-attack performance. **It is not evidence of zero-day detection.** |
| Family holdout | E2 | Family F removed from train and validation; test = grouped test partition plus every F flow | Detection of an attack family never seen in training |
| Temporal | E3, E4 | Train/validation from earlier days (grouped 80/20); test = strictly later days | Generalisation to later traffic: new attack families plus benign drift |
| Naive row-level random | E5 only | Ordinary stratified split, no grouping | How much leakage inflates results under a common published protocol |

The validation partition is used **only** for calibration:

- the anomaly-detector thresholds;
- the cascade threshold τ_a;
- the matched-FPR control threshold;
- choosing the anomaly detector.

The test partition is never used to make any choice.

## 4. Models

### 4.1 Supervised baselines

Each baseline stands for a different kind of model, so each comparison means something:

| Model | Why it's included | Key settings (fixed beforehand, not tuned) |
|---|---|---|
| Logistic Regression | Linear reference; shows how much non-linearity is needed | L2 regularisation, C = 1, lbfgs, inputs: signed-log + standardised |
| Random Forest | Bagged trees, a strong standard NIDS baseline | 200 trees, √d features per split, fully grown |
| LightGBM | Gradient boosting, leaf-wise growth | 400 rounds, learning rate 0.05, 63 leaves, 0.8 row/column subsampling |
| XGBoost | Gradient boosting, depth-wise growth; checks that results hold across GBDT implementations | 400 rounds, learning rate 0.1, depth 8, 0.8 subsampling, `hist` |

Class weighting:

- **Binary task:** unweighted. Benign outnumbers attack by about 3:1 after cleaning,
  and threshold-free metrics are reported.
- **Multiclass task:** balanced sample weights, because family ratios reach about
  10⁵:1.

No resampling is used.

### 4.2 Anomaly-detection baselines (trained on benign training flows only)

| Model | Score | Settings |
|---|---|---|
| Isolation Forest | −score_samples | 200 trees, 256 samples per tree |
| Autoencoder | Per-flow reconstruction MSE | MLP d-64-32-16-32-64-d, ReLU, Adam (learning rate 10⁻³), batch 1024, ≤ 30 epochs, early stopping on 10% of benign *training* rows |
| k-NN distance | Mean Euclidean distance to the 5 nearest of 100,000 benign reference flows | Brute-force search; inputs: signed-log + standardised |

**Selecting the anomaly detector** (`scripts/run_anomaly_selection.py`). Isolation
Forest was the first choice. In a first E2 trial, it flagged only about 1% of attacks at
a 1% FPR. All three candidates were therefore compared on the **E1 validation
partition**. The criterion was fixed in advance: recall at 1% benign FPR, with PR-AUC as
the tie-breaker.

| Candidate | Validation recall at 1% FPR | Validation ROC-AUC | Validation PR-AUC |
|---|---|---|---|
| Isolation Forest | 0.72% | 0.868 | 0.377 |
| Autoencoder | 12.29% | 0.949 | 0.679 |
| **k-NN distance** | **73.98%** | **0.993** | **0.933** |

k-NN was selected. The held-out-family and temporal test sets were not consulted. The
superseded Isolation Forest trial is kept in `results/_superseded/` for transparency.

### 4.3 Proposed method: classifier → anomaly-detector cascade

Two stages, implemented in `hybrid.py`:

1. **Stage 1 (known attacks):** LightGBM P(attack) ≥ 0.5 raises an alert.
2. **Stage 2 (unknown attacks):** for flows that Stage 1 accepts as benign, the k-NN
   anomaly score is compared with a threshold τ_a. τ_a is set on **validation benign
   flows** so that Stage 2 adds at most 1 percentage point of FPR.

There is also a continuous score for ROC and PR curves:
max(P(attack), F_benign(anomaly score)), where F_benign is the empirical CDF of the
anomaly scores of validation benign flows.

**Control (the key comparison, matched-FPR LightGBM).** This is the same LightGBM with
one threshold, chosen on validation so that its validation FPR equals the cascade's. The
cascade can only add alerts, so it always costs some FPR. The control asks whether
spending that FPR budget on the anomaly detector catches more attacks than spending it
on a more permissive classifier. A hybrid only shows real benefit if it beats the
control (H5).

## 5. Adaptive protocol (E4)

The week is replayed day by day: Wednesday, Thursday, Friday. Three strategies:

- **static:** trained once on Monday + Tuesday;
- **cumulative:** retrained before each day on all earlier days;
- **sliding:** retrained only on the previous day.

Each strategy is run with the classifier alone and with the cascade, whose anomaly
reference set and τ_a are refreshed at each retraining.

**Assumption:** labels arrive with a one-day delay. Analyst labelling is not modelled.

## 6. Metrics

- **Threshold-dependent:**
  - precision, recall (= detection rate), F1;
  - macro-F1 (two-class average in binary; family average in multiclass);
  - false-positive rate FP/(FP+TN);
  - per-family flagged rate;
  - confusion matrices.
- **Threshold-free:** ROC-AUC, and PR-AUC (average precision). PR-AUC matters more under
  imbalance.
- **Accuracy is not reported.** About 84% of flows are benign, so accuracy says little.
- **Detection latency:**
  - batch throughput (µs per flow, all threads);
  - single-flow latency (batch size 1, one thread, median and p95 over 300 flows).

  This is model inference time on a *completed* flow record. It excludes flow assembly,
  which in CICFlowMeter waits for the flow to end or time out.
- **Resources:**
  - training wall time;
  - peak increase in process RSS during training (sampled every 50 ms);
  - serialised model size.
- **Variability:**
  - E1 and E3 use 3 seeds (0, 1, 2) and report mean ± sample SD;
  - E2, E4 and E5 use seed 0 because of compute cost. This limitation is stated
    wherever those results appear.

## 7. Secondary benchmark: UNSW-NB15 (U1, U2)

The second dataset tests whether the CIC-IDS2017 findings depend on that dataset.

**Transferred unchanged from CIC-IDS2017:** the models, hyperparameters, preprocessing
rules, the cascade design and the choice of k-NN, and the 1% FPR budget
(`configs/unsw_nb15.yaml`). Nothing was re-selected on UNSW-NB15.

| Experiment | Split | Purpose |
|---|---|---|
| **U1** official split | Train/validation grouped 80/20 inside the official training file; test = the official testing file. Three variants: (a) **as published**; (b) **leakage-controlled**, with test rows whose feature vector occurs in the training file removed; (c) leakage-controlled **without the TTL features** | Comparison with published UNSW-NB15 results; size of the train/test leak; dependence on the TTL artefact. Binary (with cascade and control) and multiclass (`attack_cat`), seeds 0–2 |
| **U2** family holdout | Both files pooled and deduplicated; grouped stratified 60/20/20; one attack category removed from train and validation | Replication of E2 (RQ2, RQ5) on a second dataset, **seeds 0–2** |
| Shift analysis | Benign training-file flows against benign testing-file flows: domain classifier, PSI, category shares | Explains differences between validation and test performance |

The official split is not a temporal split. The two files are documented samples of the
same capture. Their benign traffic nonetheless differs (see `05_results.md`), so U1 is
read as a **distribution-shift** test, not as known-attack performance.

## 8. Leakage controls (checklist)

| Guardrail from the brief | Implementation |
|---|---|
| Fit preprocessing on training data only | `Preprocessor.fit(train)` only. A unit test checks that the scaler is unchanged by `transform` |
| Prevent train/test leakage | Deduplication + splits grouped by feature vector. Train ∩ test vector overlap is recorded at run time and is 0 for vectors with the same label. Non-zero values in E2–E4 are BENIGN↔PortScan label conflicts (`05_results.md` §0.1) |
| Duplicates and correlated records | Audited (§3.4, §3.6 of the dataset audit); r > 0.99 pruning fitted on train |
| No labels or post-event information as features | Identifiers, IPs, ports and timestamp excluded; label columns kept separate from features |
| No oversampling before splitting | No oversampling at all |
| Genuinely held-out evaluation set | Test partitions are never used for any choice; thresholds are set on validation |
| Separate demonstrated results from hypotheses | §1 hypotheses vs `05_results.md` findings |
| Document limitations and negative findings | `05_results.md` §Limitations |
