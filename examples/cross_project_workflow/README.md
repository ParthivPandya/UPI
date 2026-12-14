# Cross-Project Workflow: Project A → VeriPattern → Project B

This directory demonstrates **VeriPattern's** (formerly *UPI*) core promise across **two independent project setups** with separate `pyproject.toml` packages, separate SQLite registries, and zero shared raw training data or internal model weights:

1. **`project_a_publisher/`** (Plant A — Bearing Telemetry Engineering):
   - Ingests Plant A time-series sensor data (`Modality.TIME_SERIES`)
   - Discovers candidate motif patterns automatically
   - Runs strict non-overlapping moving-block / block-permutation replication validation (`ReplicationEvidence`)
   - Exports an **Ed25519-signed `.vpack.json` Pattern Pack** + public verification key into an exchange directory

2. **`project_b_consumer/`** (Plant B — Independent Pump Fleet Team):
   - Runs in a completely separate process and separate SQLite database (`project_b_registry.db`)
   - Verifies publisher keys via `TrustedKeyStore` (rejecting tampered or untrusted packs)
   - Evaluates **Detector Compatibility** and **Target Applicability** on Plant B pump sensor windows
   - Runs leakage-free **`walk_forward` CV** transfer evaluation (`PatternEngine.evaluate_transfer`) against from-scratch baselines (`positive_transfer` / `inconclusive` / `negative_transfer`)

## Run Locally

```bash
# Terminal 1 / Repo A
python examples/cross_project_workflow/project_a_publisher/publish_patterns.py --exchange-dir ./tmp_exchange

# Terminal 2 / Repo B
python examples/cross_project_workflow/project_b_consumer/consume_and_validate.py --exchange-dir ./tmp_exchange
```
