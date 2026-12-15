# VeriPattern Reproducible Benchmarks (`BENCHMARKS.md`)

Run the CLI quick suite or the full competitive + multi-dataset + ablation suite anytime:

```bash
veripattern benchmark
python scripts/run_reproducible_benchmarks.py --seed 42 --output benchmarks/results/latest_seed42.json
```

Dataset provenance, licenses, and split definitions live in [`benchmarks/manifest.json`](https://github.com/ParthivPandya/VeriPattern/blob/main/benchmarks/manifest.json), with archived JSON outputs in [`benchmarks/results/latest_seed42.json`](https://github.com/ParthivPandya/VeriPattern/blob/main/benchmarks/results/latest_seed42.json). Full comparative methodology and tables are in [COMPETITIVE_BENCHMARK_REPORT.md](COMPETITIVE_BENCHMARK_REPORT.md) and [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md).

## Observed Baseline Results (`veripattern v0.7.0`, `seed=42`, `Python 3.14.3`)

1. **Industrial Time Series (`industrial_time_series`, Synthetic Deterministic):**
   - Discovered `4` patterns (`motif_found: true`), independently replicated via non-overlapping moving-block/block-permutation validation (`verification_state: "verified"`, `eval_effect_size: 0.386`, `eval_adjusted_p_value: 0.049505`).
   - Walk-forward transfer (`Plant A → Plant C`, `preprocessor_consistent: true`): accuracy `0.6957 → 0.9739` (`+0.2783`, `95% CI: [+0.0572, +0.4993]`, Nadeau–Bengio `p = 0.025021`, `positive_transfer`, `PR-AUC: 0.8501 → 0.9942`, `Brier: 0.1917 → 0.0301`).
   - Unvalidated per-row noise ablation: `0.6696` (`delta: -0.0261`, `inconclusive`).
2. **Competitive Head-to-Head Model Baselines (`UCI Wine`, 5-Fold Stratified CV):**
   - `LogisticRegression`: `0.9833` acc / `0.9829` F1 (`143.02 ms`, `90.48 KB`)
   - `VeriPattern + LogisticRegression`: `0.9833` acc / `0.9834` F1 (`16483.08 ms`, `1126.59 KB`)
   - `RandomForestClassifier`: `0.9775` acc / `0.9784` F1 (`3115.45 ms`, `182.27 KB`)
   - `PyTorchTabularClassifier (MLP)`: `0.9721` acc / `0.9726` F1 (`38041.77 ms`, `143272.32 KB`)
   - `LightGBM`: `0.9606` acc / `0.9622` F1 (`734.54 ms`, `1422.45 KB`)
   - `XGBoost`: `0.9549` acc / `0.9568` F1 (`2270.43 ms`, `155.81 KB`)
3. **Planted Leakage Trap Detection:**
   - Caught **`5/5`** planted leakage traps (`target_proxy`, `future_col`, `row_overlap`, `group_overlap`, `prefit_scaler`) while passing clean data.
4. **Real Multi-Dataset & External Cross-Repo Suites:**
   - **External Cross-Repo AST Reuse (`asyncio → email → src/veripattern/`):** `INDEPENDENCE_VERIFIED`, `2` occurrences across `15` modules.
   - **UCI Breast Cancer Partitioned Reuse (`RandomForestClassifier`):** `Brier: 0.0417 → 0.0409` (`neutral`).
   - **UCI Digits 5-Class (`RandomForestClassifier`):** Macro `PR-AUC: 0.9993 → 0.9997` (`neutral`).
   - **UCI Diabetes Regression Batch-FDR:** `23` candidates tested, `0` false promotions (`poly_rmse: 57.8634`).
   - **Cross-Domain Wine → Breast Cancer:** Honestly flagged `inconclusive` (`delta: -0.007`).
5. **Null-Noise FDR, Drift & Scale:**
   - `552` Pearson+Spearman tests: `Precision = 1.0`, `Recall = 1.0`, `F1 = 1.0`, `FDR = 0.0`, Peak Memory `1557.19 KB`, Drift Delay `0` samples.
   - Decoupled SQLite WAL occurrence store: `25,000` inserts in `1283.3 ms`; `4` concurrent paginated reads in `25.691 ms`.
6. **`LeakageAuditor` Calibration & 100k Streaming Scale (`veripattern v0.7.0`, `seed=42`):**
   - `14` labeled traps + clean negative controls: **`TPR = 1.0` (`10/10`), `FPR = 0.0` (`0/4`), `Precision = 1.0`, `Recall = 1.0`** in `599.35 ms` (`477.25 KB` peak traced heap).
   - Streaming chunked ingestion (`chunk_size = 10,000`): `10,000` rows in `792.13 ms` (`12,624.2 rows/s`, `1,720.27 KB`); **`100,000` rows in `4,822.23 ms` (`20,737.3 rows/s`, `2,115.49 KB` peak heap)**.
