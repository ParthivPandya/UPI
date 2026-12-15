# Competitive Benchmark Report (`veripattern v0.6.1`)

**Generated From Artifact:** [`benchmarks/results/latest_seed42.json`](https://github.com/ParthivPandya/VeriPattern/blob/main/benchmarks/results/latest_seed42.json)  
**Environment:** `Python 3.14.3` · `Windows-11-10.0.26300-SP0` · `numpy 2.4.4` · `pandas 3.0.5` · `scipy 1.17.1` · `scikit-learn 1.8.0` · `seed=42`

---

## 1. Executive Honest Findings

1. **Where VeriPattern Wins Decisively:**
   - **Temporal Motif Cross-Plant Transfer (Unaligned Phase Shifts):** On `walk_forward` CV across 140 unaligned windows (`Synthetic Plant A → B → C`), adding a validated `TemporalPatternDetector` motif lifted `LogisticRegression` accuracy from **`0.6957` → `0.9739`** (`+0.2783`, `95% CI [+0.0572, +0.4993]`, Nadeau–Bengio `p = 0.025021`, `positive_transfer`), improved `PR-AUC` (`0.8501 → 0.9942`), and cut calibration `Brier` error (`0.1917 → 0.0301`). Meanwhile, unvalidated per-row noise augmentation slightly hurt (`0.6957 → 0.6696`, `inconclusive`).
   - **Pre-Flight ML Leakage Catch Rate:** `LeakageAuditor` (`audit_leakage`) caught **5/5** planted traps (`target_proxy`, `future_col`, `train_test_row_overlap`, `group_overlap`, `prefitted_scaler`) while passing uncontaminated data (`clean_dataset_passes: true`).
   - **Multi-Hypothesis Suppression:** Across `23` diabetes candidate transfers (`UCI Diabetes`) and `552` bivariate Gaussian null tests (`24` columns), Benjamini–Hochberg gating suppressed spurious promotions cleanly (`FDR = 0.0`, `Precision = 1.0`, `Recall = 1.0`).
2. **Where Standard Estimators Are Already Optimal (Honest Non-Superiority):**
   - On clean tabular UCI Wine (`5-fold Stratified CV`), plain **`LogisticRegression`** reaches **`0.9833`** accuracy (`Macro-F1: 0.9829`) in **`143.02 ms`** using **`90.48 KB`** peak heap memory.
   - Adding fold-isolated pattern discovery (`veripattern_logreg_assisted`) yields essentially equivalent predictive score (**`0.9833`** accuracy, **`0.9834`** Macro-F1) while incurring discovery overhead (`16,483 ms`, `1,126.59 KB`).
   - Similarly, on `UCI Breast Cancer` partitioned reuse (`Brier: 0.0417 → 0.0409`) and `UCI Digits` 5-class subset (`PR-AUC: 0.9993 → 0.9997`), VeriPattern honestly classifies transfer gain as **`neutral`** rather than inflating insignificant noise into claims.

---

## 2. Head-to-Head Model Baseline Comparison (`UCI Wine`, 5-Fold Stratified CV, `seed=42`)

| Model / Workflow | Mean Accuracy | Mean Macro-F1 | Total CV Time (ms) | Peak Traced Memory (KB) | Notes |
|---|---:|---:|---:|---:|---|
| `LogisticRegression` (Baseline) | **0.9833** | 0.9829 | **143.02** | **90.48** | Fastest lightweight baseline on linearly separable tabular Wine features |
| **`VeriPattern + LogisticRegression`** (Fold-Isolated Discovery) | **0.9833** | **0.9834** | 16,483.08 | 1,126.59 | Full discovery + validation inside every fold; best Macro-F1 (`+0.0005`), higher latency |
| `RandomForestClassifier` (`n_estimators=40`) | 0.9775 | 0.9784 | 3,115.45 | 182.27 | Competitive tree ensemble baseline |
| `PyTorchTabularClassifier` (`MLP, 25 epochs`) | 0.9721 | 0.9726 | 38,041.77 | 143,272.32 | Highest latency & ~140 MB torch tensor overhead on CPU |
| `LightGBM` (`LGBMClassifier, n_estimators=50`) | 0.9606 | 0.9622 | 734.54 | 1,422.45 | Fast gradient boosting tree baseline |
| `XGBoost` (`XGBClassifier, n_estimators=50`) | 0.9549 | 0.9568 | 2,270.43 | 155.81 | Gradient boosting baseline on un-tuned depth-4 defaults |

---

## 3. Multi-Dataset & External Replication Summary (`seed=42`)

| Benchmark Track | Evidence Tier | Key Observed Metric | Honest Verdict |
|---|---|---|---|
| **Industrial Time-Series Walk-Forward (`Plant A→B→C`)** | `synthetic_ablation` | `0.6957 → 0.9739` (`+0.2783`, `p=0.025021`, `Brier 0.1917 → 0.0301`) | **`positive_transfer`** (vs noise ablation `-0.0261`) |
| **External Cross-Repo Python AST (`asyncio → email → src/veripattern/`)** | `external_replication` | `replication_status="INDEPENDENCE_VERIFIED"`, `2` matches across `15` modules | Verified external structural reuse |
| **UCI Breast Cancer Partitioned Reuse (`RandomForestClassifier`)** | `project_reuse` | `baseline_brier=0.0417 → assisted_brier=0.0409` | **`neutral`** |
| **UCI Digits 5-Class (`RandomForestClassifier`)** | `dataset_replication` | `baseline_pr_auc=0.9993 → assisted_pr_auc=0.9997` | **`neutral`** |
| **UCI Diabetes Batch-FDR Transfer (`Ridge`)** | `dataset_replication` | `23` candidates evaluated under BH FDR → `0` promoted (`poly_rmse=57.8634`) | Zero spurious transfers promoted |
| **Wine → Breast Cancer Cross-Domain Transfer** | `dataset_replication` | `cross_domain_delta = -0.007` | Honestly flagged **`inconclusive`** |
| **24-Col Null Noise (`552` Pearson+Spearman hypotheses)** | `synthetic_ablation` | `Precision = 1.0`, `Recall = 1.0`, `F1 = 1.0`, `FDR = 0.0` | Spurious correlations suppressed |
| **25,000 Decoupled Occurrences Store (`SQLite WAL`)** | Systems benchmark | Batch insert `1,283.3 ms`, 4 concurrent queries `25.691 ms` | Decoupled schema validated |
