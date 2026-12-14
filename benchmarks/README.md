# VeriPattern Reproducible Benchmarks (`benchmarks/`)

## 1. Execution Commands

```bash
# Quick multi-domain suite via CLI
veripattern benchmark

# Full reproducible suite + XGBoost/LightGBM/PyTorch baselines + ablations
python scripts/run_reproducible_benchmarks.py --seed 42 --output benchmarks/results/latest_seed42.json
```

## 2. Contents
- [`manifest.json`](manifest.json) — Dataset provenance, public licenses, evidence taxonomy (`project_reuse`, `dataset_replication`, `external_replication`, `synthetic_ablation`), and split protocols.
- `results/` — Machine-generated benchmark JSON artifacts produced cleanly by `scripts/run_reproducible_benchmarks.py`.

See [Benchmark Methodology](../docs/BENCHMARK_METHODOLOGY.md) and [Competitive Benchmark Report](../docs/COMPETITIVE_BENCHMARK_REPORT.md) for detailed results and limitations.
