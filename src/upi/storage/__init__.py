"""Replaceable persistent storage backends for the UPI Pattern Registry."""

from upi.storage.base import StorageBackend
from upi.storage.duckdb_backend import DuckDBAnalyticalStorageBackend
from upi.storage.postgres_backend import PostgreSQLStorageBackend
from upi.storage.sqlite_backend import SQLiteStorageBackend

__all__ = [
    "DuckDBAnalyticalStorageBackend",
    "PostgreSQLStorageBackend",
    "SQLiteStorageBackend",
    "StorageBackend",
]
