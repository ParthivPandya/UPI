# API Reference

## Python SDK
- `upi.PatternEngine` (sync) and `upi.AsyncPatternEngine` (async): `ingest`, `discover`, `evaluate`, `register`, `search`, `evaluate_applicability`, `analyze_contradiction`, `compose`, `assess_transfer_compatibility`, `evaluate_transfer`, `explain`, `check_input_drift`, `export_pack`, `install_pack`, `export_json_ld`, `export_prov_o`.

## REST API (FastAPI + OpenAPI)
Run `upi serve --port 8000` and open `/docs` for interactive OpenAPI documentation:
- `GET /health`, `GET /schema/envelope`
- `GET /patterns`, `POST /patterns`, `GET /patterns/{id}`, `GET /patterns/{id}/versions`, `GET /patterns/{id}/explain`, `GET /patterns/{id}/jsonld`, `GET /patterns/{id}/provo`
- `POST /discover`, `POST /evaluate/{id}`, `POST /search`, `POST /contradictions`, `POST /compose`, `GET /audit-logs`

## CLI (`upi`)
`discover`, `search`, `inspect`, `validate`, `compare`, `export`, `install`, `publish`, `uninstall`, `benchmark`, `serve`.
