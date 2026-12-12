# Storage Backends Tutorial

All persistence goes through `upi.storage.base.StorageBackend`:

1. **`SQLiteStorageBackend` (Default, Thread-Safe, Local-First):**
   - Uses `threading.RLock()` across all reads/writes and enables `PRAGMA journal_mode = WAL;` for file databases.
   - Optional `encryption_key="..."` connects via `sqlcipher3` when installed.
2. **`PostgreSQLStorageBackend` (Optional Production Backend):**
   - Full parity across all 9 entities + audit logs.
   - Pass `enable_pgvector=True` to enable `upi_pattern_vectors`, `upsert_embedding()`, and cosine `search_by_embedding()`.
3. **`DuckDBAnalyticalStorageBackend` (Optional Analytical Occurrence Store):**
   - Hybrid backend routing transactional metadata to SQLite and high-volume `PatternOccurrence` queries to DuckDB (`pip install duckdb`).
4. **`S3ObjectStorageAdapter` (Optional Artifact Store):**
   - Stores and loads `.upipack.json` packs on S3 / MinIO via `boto3`.
