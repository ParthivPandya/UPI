# UPI Reproducible Benchmarks

Run the standard suite or full environment + ablation manifest runner anytime:

```bash
upi benchmark
python scripts/run_reproducible_benchmarks.py --seed 42
```

Dataset provenance, licenses, and split definitions live in [benchmarks/manifest.json](../benchmarks/manifest.json).

## Observed Baseline Results (`upi-engine v0.4.0`, `seed=42`)

1. **Industrial Time Series (`industrial_time_series`, Synthetic Deterministic):**
   - Discovered 4 patterns (`motif_found: true`), independently replicated via non-overlapping moving-block/block-permutation validation to `verification_state: "verified"` (`eval_effect_size: 0.386`, `eval_adjusted_p_value: 0.049505`).
   - Walk-forward cross-plant transfer (`Plant A → Plant C`, unaligned motif vs. energy-matched distractor): accuracy improved `0.6957 → 0.9739` (`performance_delta: +0.2783`, `95% CI: [+0.0572, +0.4993]`, Nadeau–Bengio corrected `p = 0.025021`, `verdict: "positive_transfer"`, `PR-AUC: 0.8501 → 0.9942`, `Brier: 0.1917 → 0.0301`).
2. **Walk-Forward Ablation (`scripts/run_reproducible_benchmarks.py`, `seed=42`):**
   - Baseline Linear Classifier: `0.6957`
   - Unvalidated Per-Row Noise Features: `0.6696` (`delta: -0.0261`, `verdict: "inconclusive"`)
   - UPI-Validated Motif Transfer: `0.9739` (`delta: +0.2783`, `verdict: "positive_transfer"`)
3. **Real-World Multi-Dataset & Arbitrary Estimator Suite (`real_world_multidataset`):**
   - **UCI Wine (3 seeds: `42/43/44`):** `seed=42` LogisticRegression `0.9833` vs. `0.9833`, RandomForestClassifier `0.9717` vs. `0.9773` (`seed=43`: `0.9944`/`0.9833`, `seed=44`: `0.9776`/`0.9776`).
   - **UCI Breast Cancer Cohort A → Cohort B (`RandomForestClassifier`):** `baseline_brier: 0.0417 → assisted_brier: 0.0409` (`verdict: "neutral"`, confirming equivalence without inflating false positive-transfer claims).
   - **UCI Digits 10-Class (`RandomForestClassifier`, Multiclass Macro `pr_auc`):** `0.9993 → 0.9997` (`verdict: "neutral"`).
   - **UPI Real Python Source AST Audit:** Scanned `15` repository files and discovered `1` `ast_nested_loop` structural pattern.
4. **Software & Event Sequences (`software_and_event_sequences`):**
   - Discovered 15 sequential + 2 Python AST patterns, independently validated `top_sequence_verified: "verified"` (`eval_support: 0.6667`), runtime `35.72 ms`.
5. **Structured Tabular & Graph (`structured_tabular_and_graph`):**
   - Discovered 5 tabular + 2 graph motifs; association replicated to `verification_state: "verified"` (`association_adjusted_p_value: 0.02985`), SQL-ranked search `1.878 ms`.
6. **Leakage-Free Public UCI Comparison (`public_uci_comparison_leakage_free`, Real Public Data, seeds `42, 43, 44`):**
   - Fold-isolated CV on UCI Wine: Baseline `0.9851 ± 0.0139`, PCA `0.9833`, Vector Cosine `0.9851`, UPI Pattern-Assisted `0.9814 ± 0.0166`.
   - Cross-domain Wine → Breast Cancer honestly flagged `cross_domain_transfer_verdict: "inconclusive"` (`delta: -0.007`).
7. **Quality, Full-Family FDR & Lifecycle (`quality_and_lifecycle`):**
   - 24-column / `552` Pearson+Spearman hypotheses BH FDR benchmark: Precision `1.0`, Recall `1.0`, F1 `1.0`, FDR `0.0`.
   - Supervised vs. semi-supervised few-shot: `0.9259` vs. `0.9259`, Drift Detection Delay `0` samples, Peak Memory `1551.45 KB`.
8. **Scale (`scale_and_occurrences`):**
   - Batch-inserted `25,000` decoupled occurrences in `544.56 ms`; `4` concurrent paginated queries in `9.422 ms`.
