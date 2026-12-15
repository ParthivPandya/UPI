"""Live persistence, recovery, and service integration tests for DuckDB, PostgreSQL+pgvector, and MinIO S3."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from veripattern.core.models import (
    PatternDefinition,
    PatternFamily,
    PatternOccurrence,
    PatternPack,
    RepresentationBundle,
)
from veripattern.storage.duckdb_backend import DuckDBAnalyticalStorageBackend
from veripattern.storage.postgres_backend import PostgreSQLStorageBackend
from veripattern.storage.s3_adapter import S3ObjectStorageAdapter


def test_duckdb_live_disk_persistence_recovery_and_concurrent_queries(tmp_path):
    """Test real embedded DuckDB analytical backend persistence, close/reopen recovery, and concurrent reads."""
    pytest.importorskip("duckdb")
    sqlite_path = tmp_path / "duck_meta.db"
    duck_path = tmp_path / "duck_occ.duckdb"
    backend = DuckDBAnalyticalStorageBackend(sqlite_path=sqlite_path, duckdb_path=duck_path)

    pat = PatternDefinition(
        pattern_id="P-DUCK-1",
        name="DuckDB Bearing Motif",
        pattern_family=PatternFamily.TEMPORAL,
        pattern_type="time_series_motif",
    )
    backend.save_pattern(pat)
    occs = [
        PatternOccurrence(
            pattern_id="P-DUCK-1",
            dataset_id="duck-ds",
            location={"idx": i},
            match_score=0.5 + 0.01 * (i % 40),
        )
        for i in range(250)
    ]
    assert backend.add_occurrences(occs) == 250
    assert backend.count_occurrences("P-DUCK-1") == 250

    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(
            pool.map(lambda off: backend.list_occurrences("P-DUCK-1", limit=25, offset=off), [0, 25, 50, 75])
        )
    assert all(len(p) == 25 for p in pages)
    backend.close()

    # Reopen from disk to prove durability / crash recovery across processes
    reopened = DuckDBAnalyticalStorageBackend(sqlite_path=sqlite_path, duckdb_path=duck_path)
    assert reopened.get_pattern("P-DUCK-1") is not None
    assert reopened.count_occurrences("P-DUCK-1") == 250
    reopened.close()


@pytest.mark.skipif(
    not (os.environ.get("VERIPATTERN_TEST_POSTGRES_DSN") or os.environ.get("UPI_TEST_POSTGRES_DSN")),
    reason="Live PostgreSQL+pgvector service not configured (set VERIPATTERN_TEST_POSTGRES_DSN or run docker-compose.backends.yml).",
)
def test_postgres_pgvector_live_service_crud_vector_and_recovery():
    """Verify PostgreSQL+pgvector CRUD, migration/schema init, vector search, and reconnect recovery."""
    dsn = os.environ.get("VERIPATTERN_TEST_POSTGRES_DSN") or os.environ["UPI_TEST_POSTGRES_DSN"]
    pg = PostgreSQLStorageBackend(dsn, enable_pgvector=True, embedding_dim=4)
    p1 = PatternDefinition(
        pattern_id="P-PG-VEC-1",
        name="PGVector Association",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        representations=RepresentationBundle(embedding=[0.9, 0.1, 0.0, 0.0]),
    )
    p2 = PatternDefinition(
        pattern_id="P-PG-VEC-2",
        name="PGVector Orthog",
        pattern_family=PatternFamily.STATISTICAL,
        pattern_type="bivariate_association",
        representations=RepresentationBundle(embedding=[0.0, 0.0, 1.0, 0.0]),
    )
    pg.save_pattern(p1)
    pg.save_pattern(p2)
    pg.upsert_embedding(p1.pattern_id, [0.9, 0.1, 0.0, 0.0])
    pg.upsert_embedding(p2.pattern_id, [0.0, 0.0, 1.0, 0.0])
    nn = pg.search_by_embedding([1.0, 0.0, 0.0, 0.0], limit=1)
    assert nn and nn[0][0] == "P-PG-VEC-1"
    pg.close()

    # Reconnect and verify persistence
    pg2 = PostgreSQLStorageBackend(dsn, enable_pgvector=True, embedding_dim=4)
    assert pg2.get_pattern("P-PG-VEC-1") is not None
    assert len(pg2.list_versions("P-PG-VEC-1")) >= 1
    pg2.close()


@pytest.mark.skipif(
    not (os.environ.get("VERIPATTERN_TEST_S3_ENDPOINT") or os.environ.get("VERIPATTERN_TEST_MINIO_ENDPOINT") or os.environ.get("UPI_TEST_S3_ENDPOINT") or os.environ.get("UPI_TEST_MINIO_ENDPOINT")),
    reason="Live S3 service not configured (set VERIPATTERN_TEST_S3_ENDPOINT or run docker-compose.backends.yml).",
)
def test_live_s3_upload_download_and_missing_recovery():
    """Verify S3ObjectStorageAdapter against live S3-compatible HTTP container + missing-key error handling."""
    import boto3
    from botocore.client import Config
    from botocore.exceptions import ClientError

    endpoint = os.environ.get("VERIPATTERN_TEST_S3_ENDPOINT") or os.environ.get("VERIPATTERN_TEST_MINIO_ENDPOINT") or os.environ.get("UPI_TEST_S3_ENDPOINT") or os.environ["UPI_TEST_MINIO_ENDPOINT"]
    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=os.environ.get("VERIPATTERN_TEST_S3_ACCESS_KEY", "veripatternadmin"),
        aws_secret_access_key=os.environ.get("VERIPATTERN_TEST_S3_SECRET_KEY", "upiadmin_password"),
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        region_name="us-east-1",
    )
    bucket = os.environ.get("VERIPATTERN_TEST_S3_BUCKET", "veripattern-test-bucket")
    s3_store = S3ObjectStorageAdapter(bucket=bucket, client=client)

    pat = PatternDefinition(
        pattern_id="P-S3LIVE-1",
        name="Live S3 Persisted Pattern",
        pattern_family=PatternFamily.SEMANTIC,
        pattern_type="concept",
    )
    pack = PatternPack(pack_id="live.s3.pack", name="Live S3 Pack", version="1.0.0", patterns=[pat])
    key = s3_store.put_pack(pack)
    assert key.endswith("pack.vpack.json")
    loaded = s3_store.get_pack("live.s3.pack", "1.0.0")
    assert loaded.patterns[0].pattern_id == "P-S3LIVE-1"

    with pytest.raises(ClientError):
        s3_store.get_pack("missing.pack", "9.9.9")
