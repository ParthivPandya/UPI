# Contributing to UPI

Thank you for contributing to Universal Pattern Intelligence (UPI)!

## Development Setup

```bash
pip install -e ".[dev]"
pytest -v
ruff check src tests
```

## Requirements for Pull Requests

1. All new engines or discovery algorithms must implement `DiscoveryAlgorithm` metadata (`algorithm_id`, `complexity`, `license`, `known_limitations`).
2. Never add mandatory LLM, GPU, or external broker dependencies to core `upi`.
3. Include unit, negative, and reproducibility tests for every new feature.
4. Update relevant specification docs in `docs/` when changing schemas or public APIs.
