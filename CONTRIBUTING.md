# Contributing to VeriPattern *(formerly UPI)*

Thank you for contributing to **VeriPattern**!

## Development Setup

```bash
pip install -e ".[dev]"
ruff check src tests && bandit -r src -q && pytest -v
```

## Requirements for Pull Requests

1. All new engines or discovery algorithms must implement `DiscoveryAlgorithm` metadata (`algorithm_id`, `complexity`, `license`, `known_limitations`).
2. Never add mandatory LLM, GPU, or external broker dependencies to core `veripattern`.
3. Include unit, negative, leakage-prevention, and reproducibility tests for every new feature.
4. Keep Python `>=3.11` compatibility and update relevant documentation in `docs/` when changing public schemas or APIs.
