# VeriPattern *(formerly UPI)*

**Leakage-Free ML Validation, Independent Replication & Reusable Machine-Discovered Knowledge Infrastructure**

VeriPattern audits ML pipelines for data leakage, verifies independent replications with Ed25519 dataset attestations, tests cross-dataset transferability inside isolated folds, and exchanges validated patterns cleanly—without requiring an LLM, GPU, or hosted vector database.

---

## Quick Install

```bash
# Minimal local-first core
pip install veripattern

# Modular optional extras
pip install "veripattern[cli]"       # Typer + Rich CLI
pip install "veripattern[api]"       # FastAPI REST API + httpx registry client
pip install "veripattern[gbdt]"      # XGBoost & LightGBM fold adapters (macOS: `brew install libomp`)
pip install "veripattern[ml]"        # PyTorch MLP fold adapter
pip install "veripattern[postgres]"  # PostgreSQL + pgvector backend
pip install "veripattern[duckdb]"    # DuckDB occurrence analytics backend
pip install "veripattern[mcp]"       # FastMCP server for AI agents
pip install "veripattern[s3]"        # S3-compatible artifact storage
pip install "veripattern[all]"       # All optional extras
```

## Five-Second Validation Example

```python
import numpy as np
import pandas as pd
import veripattern

rng = np.random.default_rng(42)
t_idx = pd.date_range("2026-01-01", periods=80, freq="5min")
signal = np.sin(np.linspace(0, 8 * np.pi, 80)) + rng.normal(0, 0.15, 80)

df = pd.DataFrame({
    "timestamp": t_idx,
    "temperature": 50.0 + signal * 5.0,
    "vibration": signal,
    "failure": (signal > 0.5).astype(int),
})

report = veripattern.analyze(
    df,
    target="failure",
    task="classification",
    timestamp="timestamp",
    validation="walk_forward",
    forecast_horizon=1,
    domain="plant_maintenance",
)
assert report.leakage_report.passed
```

## Explore the Documentation

- **[API Reference](API_REFERENCE.md):** `veripattern.analyze`, `PatternEngine`, `LeakageAuditor`, `ExperimentRegistry`, REST endpoints, CLI commands, and TypeScript SDK.
- **[Competitive Benchmarks](COMPETITIVE_BENCHMARK_REPORT.md) & [Case Studies](CASE_STUDIES.md):** Honest multi-domain benchmarks (`UCI Wine`, `UCI Breast Cancer`, `UCI Digits`, `UCI Diabetes`, external CPython AST reuse, and synthetic `Plant A → B → C` walk-forward transfer).
- **[Architecture Gap Analysis](ARCHITECTURE_GAP_ANALYSIS.md) & [Feature Support Matrix](FEATURE_SUPPORT_MATRIX.md):** Transparent implementation status distinguishing tested beta features, experimental descriptors, and future ecosystem milestones.
- **[Migration Guide](MIGRATION_GUIDE.md):** Upgrading smoothly from `upi-engine` (`UPI`) to `veripattern` (`VeriPattern`).
