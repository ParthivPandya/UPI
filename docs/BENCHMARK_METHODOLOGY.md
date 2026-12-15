# Benchmark Methodology (`BENCHMARK_METHODOLOGY.md`)

All VeriPattern benchmarks obey strict scientific hygiene so published metrics are reproducible, comparable, and never inflated by leakage or cherry-picking.

---

## 1. Evidence Level Taxonomy

Every benchmark entry in [`benchmarks/manifest.json`](https://github.com/ParthivPandya/VeriPattern/blob/main/benchmarks/manifest.json) declares its exact evidence classification:

1. **`dataset_replication`:** Disjoint or stratified fold-isolated evaluation on an established public benchmark dataset (`UCI Wine`, `UCI Diabetes`, `UCI Digits`), executing pattern discovery and preprocessing **exclusively inside each training fold**.
2. **`project_reuse`:** Partitioned split reuse simulating two pipelines consuming different slices of one public cohort (`UCI Breast Cancer`: even indices → odd indices), explicitly labeled as partitioned reuse rather than external population replication.
3. **`external_replication`:** Discovery, validation, and downstream scanning performed across **independently authored public repositories/populations** (`cpython stdlib asyncio` → `cpython stdlib email` → `src/veripattern/`).
4. **`synthetic_ablation`:** Deterministic simulations crafted specifically to test null-hypothesis FDR suppression (`24-column` Gaussian noise under BH control), walk-forward temporal isolation, and planted leakage trap detection rates.

---

## 2. Mandatory Leakage-Prevention Rules

- **Zero Test-Fold Contamination:** Imputers (`SimpleImputer`), scalers (`StandardScaler`), pattern discovery algorithms, and `VeriPatternPatternFeatureTransformer` are fit **exclusively on `train_idx`** inside each CV iteration.
- **Chronological Ordering & Boundary Isolation:** Time-series transfer runs use expanding or sliding `walk_forward` / `purged_walk_forward` splits that reject non-monotonic timestamps and prevent shared boundary timestamps from crossing splits.
- **Null-Noise Ablation:** Pattern-assisted transfer is explicitly pitted against per-sample deterministic random noise features (`_per_sample_deterministic_noise`) verifying that random/unvalidated features do not get misclassified as `positive_transfer`.
- **Multiple-Testing Control:** Batch evaluations (`evaluate_transfer_batch`, `StatisticalDiscoveryAlgorithm`) enforce Benjamini-Hochberg or Bonferroni adjustment across the full hypothesis family and record raw vs. adjusted p-values.

---

## 3. Reported Metrics & Hardware Transparency

- **Classification Metrics:** Accuracy, Macro-F1, Balanced Accuracy, Macro PR-AUC (`ovr`), Calibration Brier Score (`brier`).
- **Regression Metrics:** $R^2$, MAE, RMSE.
- **Systems Metrics:** Wall-clock execution latency (ms) and peak traced heap allocation via Python `tracemalloc` (KB).
- **Safety Metrics:** Planted leakage trap detection rate across target proxies, future columns, train/test row overlap, group overlap, and pre-fitted scalers.
- **Reproduction Command:**
  ```bash
  python scripts/run_reproducible_benchmarks.py --seed 42 --output benchmarks/results/latest_seed42.json
  ```
