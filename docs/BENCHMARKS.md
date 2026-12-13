# UPI Reproducible Benchmarks

Run the benchmark suite anytime via:

```bash
upi benchmark
```

or in Python:

```python
from upi.benchmarks import run_all_benchmarks
report = run_all_benchmarks(seed=42)
```

## Observed Baseline Results (`upi-engine v0.2.0`, `seed=42`)

1. **Industrial Time Series (`industrial_time_series`):**
   - Discovered 4 patterns (`motif_found: true`), independently replicated via non-overlapping moving-block/block-permutation validation to `verification_state: "verified"` (`eval_effect_size: 0.386`, `eval_adjusted_p_value: 0.049505`), runtime `295.08 ms`.
   - Unaligned Plant A → Plant C motif transfer improved classification accuracy `0.8875 → 0.9500` (`delta: +0.0625`, `PR-AUC: 0.9380 → 0.9837`, `Brier: 0.0972 → 0.0397`, Nadeau-Bengio corrected t-test).
2. **Software & Event Sequences (`software_and_event_sequences`):**
   - Discovered 15 sequential patterns and 2 Python AST patterns, independently validated `top_sequence_verified: "verified"` (`eval_support: 0.6667`), runtime `26.73 ms`.
3. **Structured Tabular & Graph (`structured_tabular_and_graph`):**
   - Discovered 5 tabular patterns and 2 graph motifs; association replicated to `verification_state: "verified"` (`association_adjusted_p_value: 0.014925`), SQL-ranked lexical/hybrid search latency `2.591 ms`, runtime `2019.2 ms`.
4. **Leakage-Free Public UCI Comparison (`public_uci_comparison_leakage_free`, seeds `42, 43, 44`):**
   - Fold-isolated pattern discovery inside each CV training split: Baseline `0.9851 ± 0.0139`, PCA `0.9833`, Vector Cosine `0.9851`, UPI Pattern-Assisted `0.9814 ± 0.0166`.
   - Cross-domain Wine → Breast Cancer honestly detected `cross_domain_transfer_verdict: "neutral"` (`delta: -0.007`).
5. **Quality, FDR & Lifecycle (`quality_and_lifecycle`):**
   - 22-column / 231-hypothesis BH FDR benchmark: Precision `1.0`, Recall `1.0`, F1 `1.0`, FDR `0.0`.
   - Strictly supervised vs. semi-supervised few-shot: `0.9259` vs. `0.9259` (vs. `0.9259` baseline), Drift Detection Delay `0` samples, Peak Memory `1401.99 KB`.
6. **Scale (`scale_and_occurrences`):**
   - Batch-inserted `25,000` decoupled occurrences in `348.0 ms`; `4` concurrent paginated queries completed in `6.819 ms`.
