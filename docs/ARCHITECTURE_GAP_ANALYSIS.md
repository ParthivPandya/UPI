# Architecture Gap Analysis (`v0.5.0`)

## 1. Closed Fourth-Audit Gaps (`v0.4.0` → `v0.5.0`)
- **Feature/Target Separation Contract & Raw Evaluation Mode:** Forwarded `target_column`, `exclude_columns`, and `forecast_horizon` through `_normalize_timeseries` & `_normalize_tabular`; added `evaluation_mode=True` (preserving missing values for fold-only imputation) and `UPITabularPreprocessor`.
- **Key-Scoped 256-Bit HMAC Fingerprints & Centralized Replication Policy:** Upgraded tags to 256 bits with `FingerprintKeyring`, `fingerprint_key_id`, `fingerprint_key_scope`, and rotation tracking; guaranteed cross-process, rotated, missing, or cross-tenant keys always return `UNKNOWN` (never `0.0`); extracted centralized `evaluate_replication_policy()`.
- **Strict Key-to-Publisher Trust, Real SemVer & Full-Pack Anti-Exec Security:** Required BOTH `TrustedKeyStore` publisher binding AND matching `pack.publisher_id` (`verify_pack` + `create_app(..., trusted_publishers=...)`); adopted `packaging.version.Version` + `SpecifierSet`; scanned full serialized packs (top-level metadata + patterns + relationships + manifest); rejected embedded executable Python code.
- **Universal Pattern Execution Contract & Layered Detector Checks:** Implemented 6-layer compatibility checks (modality, schema, units, sampling interval, version, applicability), explicit `UnsupportedDetectorError` (no silent fallback), 1D/multi-D/windowed `TemporalPatternDetector`, genuine subsequence/Markov `SequentialPatternDetector`, lexical-vs-embedding attribution in `SemanticPatternDetector`, `PatternExecutionContract`, and strict `config_hash` gating (`INCOMPATIBLE_SIGNATURE`) in `PatternDNAEngine`.
- **Batch Transfer Multiple-Testing FDR & Live Container CI:** Added `evaluate_transfer_batch()` (BH/Bonferroni correction + untouched holdout verification + rejected registry); added genuine 3-repo external AST reuse benchmarks (`asyncio -> email -> src/upi/`) alongside honestly labeled `partitioned_project_reuse`; upgraded `.github/workflows/ci.yml` (`v7` Node-24 actions, thread-safe live DuckDB tests, live `pgvector/pgvector:pg16` + S3Mock S3 service integration job, plus local `docker-compose.backends.yml`).

## 2. Remaining Architecture Gaps (External Infrastructure & P2 Roadmap)
- **Hosted Public Community Hub:** Web registry UI & hosted multi-tenant API beyond self-hosted/local/S3 `TrustedKeyStore` registries.
- **External 128-Dataset UCR & OpenML-CC18 Suites:** Large-scale external archive benchmark automation requiring external data mirrors.
- **Native Multi-Language SDKs:** `.NET`, `Java`, and `Rust` implementations sharing `PatternExecutionContract` conformance tests.
- **Neural Multimodal Encoders:** Optional transformer/CNN encoders replacing lightweight FFT/spatial signal descriptors.
