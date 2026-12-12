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

## Observed Baseline Results (`seed=42`)

1. **Industrial Time Series (`industrial_time_series`):**
   - Discovered 2 patterns (`motif_found: true`), independently replicated to `verification_state: "verified"` (`eval_effect_size: 0.7635`), runtime `319.5 ms`.
2. **Software & Event Sequences (`software_and_event_sequences`):**
   - Discovered 15 sequential patterns and 2 Python AST patterns, runtime `43.75 ms`.
   - Validation gate honestly kept `top_sequence_verified: "unverified"` on a 3-sequence validation split because `SEQUENTIAL` policy requires `min_samples >= 5` (demonstrating anti-false-discovery enforcement).
3. **Structured Tabular & Graph (`structured_tabular_and_graph`):**
   - Discovered 5 tabular patterns and 2 graph motifs; association replicated to `verification_state: "verified"` (`p_value: 0.004975`), hybrid search latency `4.98 ms`.
