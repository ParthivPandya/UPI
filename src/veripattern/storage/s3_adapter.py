"""S3-compatible object storage adapter for Pattern Packs and large artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from veripattern.core.models import PatternPack


class S3ObjectStorageAdapter:
    """Uploads and downloads JSON Pattern Packs to/from S3-compatible object storage (MinIO/AWS S3)."""

    def __init__(self, bucket: str, prefix: str = "veripattern-packs/", endpoint_url: str | None = None, client: Any = None) -> None:
        self.bucket = bucket
        self.prefix = prefix.rstrip("/") + "/"
        if client is not None:
            self._s3 = client
        else:
            try:
                import boto3
            except ImportError as exc:
                raise ImportError(
                    'S3ObjectStorageAdapter requires optional dependencies. Install with `pip install "veripattern[s3]"`.'
                ) from exc

            self._s3 = boto3.client("s3", endpoint_url=endpoint_url)

    def put_pack(self, pack: PatternPack) -> str:
        key = f"{self.prefix}{pack.pack_id}/{pack.version}/pack.vpack.json"
        self._s3.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=pack.model_dump_json(indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        return key

    def get_pack(self, pack_id: str, version: str) -> PatternPack:
        try:
            from botocore.exceptions import ClientError

            client_errors: tuple[type[BaseException], ...] = (ClientError,)
        except ImportError:
            client_errors = ()

        key = f"{self.prefix}{pack_id}/{version}/pack.vpack.json"
        try:
            resp = self._s3.get_object(Bucket=self.bucket, Key=key)
        except client_errors as exc:
            err_code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
            if err_code not in ("NoSuchKey", "404", "NotFound"):
                raise
            legacy_key = f"{self.prefix}{pack_id}/{version}/pack.upipack.json"
            resp = self._s3.get_object(Bucket=self.bucket, Key=legacy_key)
        raw = resp["Body"].read().decode("utf-8")
        return PatternPack.model_validate_json(raw)

    def upload_file(self, local_path: str | Path, remote_key: str) -> str:
        key = f"{self.prefix}{remote_key}"
        self._s3.upload_file(str(local_path), self.bucket, key)
        return key
