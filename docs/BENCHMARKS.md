# UPI Reproducible Benchmarks

Run the standard suite or full environment + ablation manifest runner anytime:

```bash
upi benchmark
python scripts/run_reproducible_benchmarks.py --seed 42
```

Dataset provenance, licenses, and split definitions live in [benchmarks/manifest.json](../benchmarks/manifest.json).

## Observed Baseline Results (`upi-engine v0.5.0`, `seed=42`)

1. **Industrial Time Series (`industrial_time_series`, Synthetic Deterministic):**
   - Discovered 4 patterns (`motif_found: true`), independently replicated via non-overlapping moving-block/block-permutation validation to `verification_state: "verified"` (`eval_effect_size: 0.386`, `eval_adjusted_p_value: 0.049505`).
   - Walk-forward cross-plant transfer (`Plant A → Plant C`, unaligned motif vs. energy-matched distractor): accuracy improved `0.6957 → 0.9739` (`performance_delta: +0.2783`, `95% CI: [+0.0572, +0.4993]`, Nadeau–Bengio corrected `p = 0.025021`, `verdict: "positive_transfer"`, `PR-AUC: 0.8501 → 0.9942`, `Brier: 0.1917 → 0.0301`).
2. **Walk-Forward Ablation (`scripts/run_reproducible_benchmarks.py`, `seed=42`):**
   - Baseline Linear Classifier: `0.6957`
   - Unvalidated Per-Row Noise Features: `0.6696` (`delta: -0.0261`, `verdict: "inconclusive"`)
   - UPI-Validated Motif Transfer: `0.9739` (`delta: +0.2783`, `verdict: "positive_transfer"`)
3. **Real-World Multi-Dataset & External Cross-Repo Suite (`real_world_multidataset`):**
   - **External Cross-Repository AST Reuse (`external_replication`):** Discovered `ast_nested_loop` in `cpython_stdlib_asyncio`, externally replicated on `cpython_stdlib_email` (`replication_status: "INDEPENDENCE_VERIFIED"`), and found `3` structural occurrences across `15` modules in `src/upi/`.
   - **UCI Wine (3 seeds: `42/43/44`, `dataset_replication`):** `seed=42` LogisticRegression `0.9833` vs. `0.9833` (`F1: 0.9829 → 0.9834`), RandomForestClassifier `0.9717 → 0.9773` (`seed=43`: `0.9944`/`0.9833`, `seed=44`: `0.9776`/`0.9776`).
   - **UCI Breast Cancer Partitioned Project Reuse (`partitioned_project_reuse`, `UCI_Breast_Cancer_Project_A_Subset -> UCI_Breast_Cancer_Project_B_Subset`, `RandomForestClassifier`):** `baseline_brier: 0.0417 → assisted_brier: 0.0409` (`verdict: "neutral"`).
   - **UCI Diabetes Regression Batch-FDR Transfer (`dataset_replication`):** Evaluated `23` candidate patterns with Benjamini–Hochberg FDR + independent holdout (`0` false positives promoted / `23` suppressed vs. polynomial engineered baseline `RMSE: 57.8634`).
   - **UCI Digits 10-Class (`RandomForestClassifier`, Multiclass Macro `pr_auc`):** `0.9993 → 0.9997` (`verdict: "neutral"`).
4. **Software & Event Sequences (`software_and_event_sequences`):**
   - Discovered 15 sequential + 2 Python AST patterns, cryptographically HMAC-validated `top_sequence_verified: "verified"` (`eval_support: 0.6667`), runtime `24.27 ms`.
5. **Structured Tabular & Graph (`structured_tabular_and_graph`):**
   - Discovered 5 tabular + 2 graph motifs; association replicated to `verification_state: "verified"` (`association_adjusted_p_value: 0.02985`), SQL-ranked search `2.646 ms`.
6. **Leakage-Free Public UCI Comparison (`public_uci_comparison_leakage_free`, Real Public Data, seeds `42, 43, 44`):**
   - Fold-isolated CV on UCI Wine: Baseline `0.9851 ± 0.0139`, PCA `0.9833`, Vector Cosine `0.9851`, UPI Pattern-Assisted `0.9814 ± 0.0166`.
   - Cross-domain Wine → Breast Cancer honestly flagged `cross_domain_transfer_verdict: "inconclusive"` (`delta: -0.007`).
7. **Quality, Full-Family FDR & Lifecycle (`quality_and_lifecycle`):**
   - 24-column / `552` Pearson+Spearman hypotheses BH FDR benchmark: Precision `1.0`, Recall `1.0`, F1 `1.0`, FDR `0.0`.
   - Supervised vs. semi-supervised few-shot: `0.9259` vs. `0.9259`, Drift Detection Delay `0` samples, Peak Memory `1556.69 KB`.
8. **Scale (`scale_and_occurrences`):**
   - Batch-inserted `25,000` decoupled occurrences in `312.13 ms`; `4` concurrent paginated queries in `4.542 ms`.
