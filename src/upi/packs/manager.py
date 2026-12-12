"""Safe, signed Pattern Pack creation, Ed25519/HMAC verification, dependency resolution, and registry publishing."""

from __future__ import annotations

import base64
import hashlib
import hmac
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
    load_pem_private_key,
    load_pem_public_key,
)

from upi.core.models import PatternDefinition, PatternPack, PatternRelationship
from upi.core.serialization import canonical_json_hash
from upi.storage.base import StorageBackend


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Generate a PEM-encoded (private_key_pem, public_key_pem) Ed25519 keypair."""
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    pub_pem = priv.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    return priv_pem, pub_pem


class PatternPackManager:
    """Creates, signs (HMAC-SHA256 or Ed25519), verifies, publishes, installs, and uninstalls JSON-only Pattern Packs."""

    def create_pack(
        self,
        pack_id: str,
        name: str,
        patterns: list[PatternDefinition],
        *,
        version: str = "1.0.0",
        description: str = "",
        author: str = "UPI Community",
        license_name: str = "Apache-2.0",
        dependencies: list[str] | None = None,
        relationships: list[PatternRelationship] | None = None,
        signing_secret: str | None = None,
        ed25519_private_pem: bytes | None = None,
    ) -> PatternPack:
        pack = PatternPack(
            pack_id=pack_id,
            name=name,
            version=version,
            description=description,
            author=author,
            license=license_name,
            dependencies=dependencies or [],
            patterns=patterns,
            relationships=relationships or [],
        )
        pack.content_sha256 = self.compute_digest(pack)
        if ed25519_private_pem is not None:
            key = load_pem_private_key(ed25519_private_pem, password=None)
            if not isinstance(key, Ed25519PrivateKey):
                raise TypeError("Expected Ed25519 private key.")
            sig_bytes = key.sign(pack.content_sha256.encode("utf-8"))
            pack.signature_algorithm = "Ed25519"
            pack.signature = base64.b64encode(sig_bytes).decode("ascii")
        elif signing_secret:
            pack.signature_algorithm = "HMAC-SHA256"
            pack.signature = hmac.new(
                signing_secret.encode("utf-8"),
                pack.content_sha256.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
        return pack

    @staticmethod
    def compute_digest(pack: PatternPack) -> str:
        payload = {
            "pack_id": pack.pack_id,
            "version": pack.version,
            "patterns": [p.model_dump(mode="json") for p in pack.patterns],
            "relationships": [r.model_dump(mode="json") for r in pack.relationships],
        }
        return canonical_json_hash(payload)

    def verify_pack(
        self,
        pack: PatternPack,
        *,
        signing_secret: str | None = None,
        ed25519_public_pem: bytes | None = None,
    ) -> tuple[bool, str]:
        expected_digest = self.compute_digest(pack)
        if pack.content_sha256 and pack.content_sha256 != expected_digest:
            return False, "Content SHA-256 mismatch (pack tampered or corrupted)."
        if pack.signature:
            if pack.signature_algorithm == "Ed25519":
                if ed25519_public_pem is None:
                    return False, "Pack is Ed25519-signed, but no public key was provided."
                pub = load_pem_public_key(ed25519_public_pem)
                if not isinstance(pub, Ed25519PublicKey):
                    return False, "Invalid Ed25519 public key."
                try:
                    pub.verify(base64.b64decode(pack.signature), expected_digest.encode("utf-8"))
                except (InvalidSignature, ValueError, TypeError, KeyError):
                    return False, "Invalid Ed25519 signature."
            else:
                if not signing_secret:
                    return False, "Pack is signed, but no signing_secret was provided for verification."
                expected_sig = hmac.new(
                    signing_secret.encode("utf-8"),
                    expected_digest.encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()
                if not hmac.compare_digest(pack.signature, expected_sig):
                    return False, "Invalid HMAC-SHA256 signature."
        return True, "Pack integrity and signature verified."

    def export_pack(self, pack: PatternPack, output_path: str | Path) -> Path:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(pack.model_dump_json(indent=2), encoding="utf-8")
        return p

    def load_pack(self, input_path: str | Path) -> PatternPack:
        raw = Path(input_path).read_text(encoding="utf-8")
        return PatternPack.model_validate_json(raw)

    def install_pack(
        self,
        pack: PatternPack,
        storage: StorageBackend,
        *,
        signing_secret: str | None = None,
        ed25519_public_pem: bytes | None = None,
        require_signature: bool = False,
    ) -> int:
        if require_signature and not pack.signature:
            raise ValueError("Pack installation rejected: signature required.")
        ok, msg = self.verify_pack(pack, signing_secret=signing_secret, ed25519_public_pem=ed25519_public_pem)
        if not ok:
            raise ValueError(f"Pack verification failed: {msg}")
        # Check dependencies
        installed_ids = {p.pack_id for p in storage.list_packs()}
        missing_deps = [dep for dep in pack.dependencies if dep not in installed_ids]
        if missing_deps:
            raise ValueError(f"Missing pack dependencies: {', '.join(missing_deps)}")

        storage.save_pack(pack)
        for pat in pack.patterns:
            storage.save_pattern(pat, operation="pack_install", rationale=f"Installed from {pack.pack_id}@{pack.version}")
        for rel in pack.relationships:
            storage.add_relationship(rel)
        storage.append_audit_log(
            "pack_manager", "install_pack", pack.pack_id, {"version": pack.version, "count": len(pack.patterns)}
        )
        return len(pack.patterns)

    def uninstall_pack(self, pack_id: str, storage: StorageBackend) -> int:
        pack = storage.get_pack(pack_id)
        if not pack:
            return 0
        archived = 0
        for pat in pack.patterns:
            if storage.archive_pattern(pat.pattern_id, reason=f"Uninstalled pack {pack_id}"):
                archived += 1
        storage.append_audit_log("pack_manager", "uninstall_pack", pack_id, {"archived_patterns": archived})
        return archived

    def publish_to_directory(self, pack: PatternPack, registry_dir: str | Path) -> Path:
        """Publish a verified pack into a local or shared filesystem registry directory."""
        ok, msg = self.verify_pack(pack) if not pack.signature else (True, "signed")
        if not ok:
            raise ValueError(f"Cannot publish invalid pack: {msg}")
        dest = Path(registry_dir) / f"{pack.pack_id}@{pack.version}.upipack.json"
        return self.export_pack(pack, dest)

    def search_directory(self, registry_dir: str | Path, query: str = "") -> list[dict[str, Any]]:
        """Search packs in a local or shared filesystem registry directory."""
        root = Path(registry_dir)
        if not root.exists():
            return []
        results: list[dict[str, Any]] = []
        q = query.lower()
        for f in sorted(root.glob("*.upipack.json")):
            pack = self.load_pack(f)
            if not q or q in pack.pack_id.lower() or q in pack.name.lower() or q in pack.description.lower():
                results.append(
                    {
                        "pack_id": pack.pack_id,
                        "name": pack.name,
                        "version": pack.version,
                        "pattern_count": len(pack.patterns),
                        "signed": bool(pack.signature),
                        "path": str(f),
                    }
                )
        return results

    def update_pack(
        self,
        pack_id: str,
        registry_dir: str | Path,
        storage: StorageBackend,
        *,
        ed25519_public_pem: bytes | None = None,
    ) -> tuple[bool, str]:
        """Update an installed pack from a registry directory if a newer version is available."""
        installed = storage.get_pack(pack_id)
        candidates = [c for c in self.search_directory(registry_dir, pack_id) if c["pack_id"] == pack_id]
        if not candidates:
            return False, f"No pack named '{pack_id}' found in {registry_dir}."
        candidates.sort(key=lambda c: tuple(int(x) if x.isdigit() else 0 for x in c["version"].split(".")), reverse=True)
        latest_meta = candidates[0]
        if installed and installed.version == latest_meta["version"]:
            return False, f"Pack '{pack_id}' is already at latest version {installed.version}."
        latest_pack = self.load_pack(latest_meta["path"])
        cnt = self.install_pack(latest_pack, storage, ed25519_public_pem=ed25519_public_pem)
        return True, f"Updated '{pack_id}' to v{latest_pack.version} ({cnt} patterns)."


class RemoteRegistryClient:
    """HTTP client for publishing/fetching Pattern Packs from a remote UPI registry server."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"X-API-Key": api_key} if api_key else {}
        self.timeout = timeout

    def fetch_pack(self, pack_id: str, version: str = "latest") -> PatternPack:
        import httpx

        resp = httpx.get(
            f"{self.base_url}/packs/{pack_id}/{version}",
            headers=self.headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return PatternPack.model_validate_json(resp.text)

    def publish_pack(self, pack: PatternPack) -> dict[str, Any]:
        import httpx

        resp = httpx.post(
            f"{self.base_url}/packs",
            headers={**self.headers, "Content-Type": "application/json"},
            content=pack.model_dump_json(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return dict(resp.json())
