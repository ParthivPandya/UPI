"""Replaceable persistent storage backends for the UPI Pattern Registry."""

from veripattern.storage.base import StorageBackend
from veripattern.storage.duckdb_backend import DuckDBAnalyticalStorageBackend
from veripattern.storage.postgres_backend import PostgreSQLStorageBackend
from veripattern.storage.sqlite_backend import SQLiteStorageBackend

__all__ = [
    "DuckDBAnalyticalStorageBackend",
    "PostgreSQLStorageBackend",
    "SQLiteStorageBackend",
    "StorageBackend",
]
