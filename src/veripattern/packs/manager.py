"""Safe, signed Pattern Pack creation, Ed25519/HMAC verification, TrustedKeyStore, dependency resolution, and anti-rollback."""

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
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from veripattern.core.models import PatternDefinition, PatternPack, PatternRelationship, VisibilityTier
from veripattern.core.serialization import canonical_json_hash
from veripattern.privacy.policy import PrivacyPolicy, inspect_full_pack_payload, scan_for_executable_code
from veripattern.storage.base import StorageBackend


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Generate a PEM-encoded (private_key_pem, public_key_pem) Ed25519 keypair."""
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    pub_pem = priv.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    return priv_pem, pub_pem


def compute_key_id(public_pem: bytes) -> str:
    """Compute a deterministic key identifier from an Ed25519 public key PEM (line-ending normalized)."""
    canonical_pem = public_pem.replace(b"\r\n", b"\n").replace(b"\r", b"\n").rstrip(b"\n") + b"\n"
    return f"ed25519-{hashlib.sha256(canonical_pem).hexdigest()[:16]}"


def _parse_semver(ver: str) -> Version:
    """Parse strict SemVer/PEP 440 version including prerelease tags cleanly (strips +build metadata)."""
    base = ver.split("+", 1)[0].strip()
    try:
        return Version(base)
    except InvalidVersion as exc:
        raise ValueError(f"Invalid semantic version string '{ver}'.") from exc


class TrustedKeyStore:
    """Stores pinned publisher and independent-auditor public keys with expiry, role separation, rotation, and revocation."""

    def __init__(self, initial_keys: dict[str, bytes] | None = None) -> None:
        self._keys: dict[str, bytes] = dict(initial_keys or {})
        self._publishers: dict[str, str] = {}
        self._roles: dict[str, str] = {kid: "publisher" for kid in self._keys}
        self._expires_at: dict[str, Any] = {}
        self._revoked: dict[str, str] = {}
        self._audit_history: list[dict[str, Any]] = []

    def register_key(
        self,
        public_pem: bytes,
        key_id: str | None = None,
        *,
        publisher_id: str = "",
        key_role: str = "publisher",
        expires_at: Any | None = None,
    ) -> str:
        from datetime import UTC, datetime

        kid = key_id or compute_key_id(public_pem)
        if kid in self._revoked:
            raise ValueError(f"Key '{kid}' is revoked ({self._revoked[kid]}) and cannot be re-registered.")
        self._keys[kid] = public_pem
        self._roles[kid] = key_role
        self._expires_at[kid] = expires_at
        if publisher_id:
            self._publishers[kid] = publisher_id
        self._audit_history.append(
            {
                "event": "register_key",
                "key_id": kid,
                "actor_id": publisher_id,
                "key_role": key_role,
                "expires_at": expires_at.isoformat() if expires_at is not None else None,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )
        return kid

    def register_publisher(
        self,
        publisher_id: str,
        public_pem: bytes,
        *,
        expected_fingerprint: str | None = None,
        expires_at: Any | None = None,
    ) -> str:
        """Pin a publisher's public key fingerprint explicitly (fails if PEM does not match pinned fingerprint)."""
        kid = compute_key_id(public_pem)
        if expected_fingerprint and kid != expected_fingerprint:
            raise ValueError(
                f"Publisher '{publisher_id}' key fingerprint mismatch: expected '{expected_fingerprint}', got '{kid}'."
            )
        return self.register_key(
            public_pem,
            key_id=kid,
            publisher_id=publisher_id,
            key_role="publisher",
            expires_at=expires_at,
        )

    def register_auditor(
        self,
        auditor_id: str,
        public_pem: bytes,
        *,
        expected_fingerprint: str | None = None,
        expires_at: Any | None = None,
        credential_ref: str = "",
    ) -> str:
        """Pin an explicitly trusted third-party independent auditor's Ed25519 public key."""
        from datetime import UTC, datetime

        kid = compute_key_id(public_pem)
        if expected_fingerprint and kid != expected_fingerprint:
            raise ValueError(
                f"Auditor '{auditor_id}' key fingerprint mismatch: expected '{expected_fingerprint}', got '{kid}'."
            )
        registered = self.register_key(
            public_pem,
            key_id=kid,
            publisher_id=auditor_id,
            key_role="independent_auditor",
            expires_at=expires_at,
        )
        if credential_ref:
            self._audit_history.append(
                {
                    "event": "auditor_credential_bound",
                    "key_id": registered,
                    "auditor_id": auditor_id,
                    "credential_ref": credential_ref,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )
        return registered

    def revoke_key(self, key_id: str, reason: str = "revoked_by_policy") -> None:
        from datetime import UTC, datetime

        self._revoked[key_id] = reason
        self._keys.pop(key_id, None)
        self._audit_history.append(
            {
                "event": "revoke_key",
                "key_id": key_id,
                "reason": reason,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )

    def rotate_publisher_key(self, publisher_id: str, old_key_id: str, new_public_pem: bytes) -> str:
        role = self._roles.get(old_key_id, "publisher")
        self.revoke_key(old_key_id, reason=f"rotated_for_{publisher_id}")
        return self.register_key(new_public_pem, publisher_id=publisher_id, key_role=role)

    def is_revoked(self, key_id: str) -> bool:
        return key_id in self._revoked

    def is_expired(self, key_id: str) -> bool:
        from datetime import UTC, datetime

        exp = self._expires_at.get(key_id)
        if exp is None:
            return False
        now = datetime.now(UTC)
        exp_cmp = exp if exp.tzinfo is not None else exp.replace(tzinfo=UTC)
        return now >= exp_cmp

    def get_key_role(self, key_id: str) -> str:
        return self._roles.get(key_id, "unknown")

    def get_audit_history(self) -> list[dict[str, Any]]:
        return list(self._audit_history)

    def get_publisher(self, key_id: str) -> str | None:
        return self._publishers.get(key_id)

    def get_key(self, key_id: str) -> bytes | None:
        if key_id in self._revoked or self.is_expired(key_id):
            return None
        return self._keys.get(key_id)

    def list_key_ids(self) -> list[str]:
        return sorted(kid for kid in self._keys if not self.is_expired(kid))


class PatternPackManager:
    """Creates, signs (HMAC-SHA256 or Ed25519), verifies, publishes, installs, updates, and uninstalls JSON-only Pattern Packs."""

    def __init__(self, trusted_keys: TrustedKeyStore | None = None) -> None:
        self.trusted_keys = trusted_keys or TrustedKeyStore()

    def create_pack(
        self,
        pack_id: str,
        name: str,
        patterns: list[PatternDefinition],
        *,
        version: str = "1.0.0",
        description: str = "",
        author: str = "VeriPattern Community",
        license_name: str = "Apache-2.0",
        dependencies: list[str] | None = None,
        relationships: list[PatternRelationship] | None = None,
        benchmark_summary: dict[str, Any] | None = None,
        detector_manifest: dict[str, Any] | None = None,
        publisher_id: str = "",
        privacy_policy: PrivacyPolicy | None = None,
        signing_secret: str | None = None,
        ed25519_private_pem: bytes | None = None,
        signing_key_id: str | None = None,
    ) -> PatternPack:
        _parse_semver(version)
        pol = privacy_policy or PrivacyPolicy(data_license=license_name)
        is_public = all(p.visibility == VisibilityTier.PUBLIC for p in patterns)

        candidate_pack = PatternPack(
            pack_id=pack_id,
            name=name,
            version=version,
            description=description,
            author=author,
            license=license_name,
            publisher_id=publisher_id or author,
            dependencies=dependencies or [],
            patterns=patterns,
            relationships=relationships or [],
            benchmark_summary=benchmark_summary or {},
            detector_manifest=detector_manifest or {},
            governance={
                "data_license": pol.data_license,
                "consent_scope": pol.consent_scope,
                "retention_days": pol.retention_days,
                "pii_checked": True,
                "declarative_detectors_only": True,
            },
        )
        sanitized_dict, scan = inspect_full_pack_payload(
            candidate_pack.model_dump(mode="json"),
            policy=pol,
            is_public=is_public,
        )
        if not scan.passed:
            raise ValueError(
                f"Pack privacy/safety check blocked export due to sensitive data or unsafe code: {', '.join(scan.findings)}"
            )
        sanitized_dict["governance"]["stripped_fields"] = scan.stripped_fields
        pack = PatternPack.model_validate(sanitized_dict)
        if ed25519_private_pem is not None:
            key = load_pem_private_key(ed25519_private_pem, password=None)
            if not isinstance(key, Ed25519PrivateKey):
                raise TypeError("Expected Ed25519 private key.")
            pub_pem = key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
            pack.signing_key_id = signing_key_id or compute_key_id(pub_pem)
            pack.signature_algorithm = "Ed25519"
            pack.content_sha256 = self.compute_digest(pack)
            sig_bytes = key.sign(pack.content_sha256.encode("utf-8"))
            pack.signature = base64.b64encode(sig_bytes).decode("ascii")
        elif signing_secret:
            pack.signing_key_id = signing_key_id or "hmac-shared"
            pack.signature_algorithm = "HMAC-SHA256"
            pack.content_sha256 = self.compute_digest(pack)
            pack.signature = hmac.new(
                signing_secret.encode("utf-8"),
                pack.content_sha256.encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
        else:
            pack.content_sha256 = self.compute_digest(pack)
        return pack

    @staticmethod
    def compute_digest(pack: PatternPack) -> str:
        """Canonicalize and hash ALL security-relevant pack fields including author, license, dependencies, and metadata."""
        payload = {
            "pack_format_version": pack.pack_format_version,
            "pack_id": pack.pack_id,
            "name": pack.name,
            "version": pack.version,
            "description": pack.description,
            "author": pack.author,
            "license": pack.license,
            "publisher_id": pack.publisher_id,
            "governance": pack.governance,
            "detector_manifest": pack.detector_manifest,
            "dependencies": list(pack.dependencies),
            "patterns": [p.model_dump(mode="json") for p in pack.patterns],
            "relationships": [r.model_dump(mode="json") for r in pack.relationships],
            "benchmark_summary": pack.benchmark_summary,
            "signing_key_id": pack.signing_key_id,
            "signature_algorithm": pack.signature_algorithm,
        }
        return canonical_json_hash(payload)

    def verify_pack(
        self,
        pack: PatternPack,
        *,
        signing_secret: str | None = None,
        ed25519_public_pem: bytes | None = None,
        trusted_keys: TrustedKeyStore | None = None,
        pinned_key_fingerprint: str | None = None,
        expected_publisher_id: str | None = None,
    ) -> tuple[bool, str]:
        expected_digest = self.compute_digest(pack)
        if not pack.content_sha256 or pack.content_sha256 != expected_digest:
            return False, "Content SHA-256 missing or mismatch (pack or metadata tampered/corrupted)."
        code_hits = scan_for_executable_code(pack.model_dump(mode="json"))
        if code_hits:
            return False, f"Disallowed executable code in Pattern Pack: {', '.join(code_hits)}."
        store = trusted_keys or self.trusted_keys
        if pack.signature:
            if pack.signature_algorithm == "Ed25519":
                if pack.signing_key_id and store.is_revoked(pack.signing_key_id):
                    return False, f"Signing key '{pack.signing_key_id}' has been revoked."
                pub_pem = ed25519_public_pem
                if pub_pem is None and pack.signing_key_id:
                    pub_pem = store.get_key(pack.signing_key_id)
                if pub_pem is None:
                    return False, f"Pack is Ed25519-signed (key_id={pack.signing_key_id}), but no trusted public key was provided."
                pub = load_pem_public_key(pub_pem)
                if not isinstance(pub, Ed25519PublicKey):
                    return False, "Invalid Ed25519 public key."
                actual_kid = compute_key_id(pub_pem)
                if pack.signing_key_id and actual_kid != pack.signing_key_id:
                    return False, f"Signing key_id mismatch (expected {actual_kid}, got {pack.signing_key_id})."
                if pinned_key_fingerprint and actual_kid != pinned_key_fingerprint:
                    return False, f"Key fingerprint mismatch against pinned publisher trust ({pinned_key_fingerprint} != {actual_kid})."
                bound_pub = store.get_publisher(actual_kid)
                if expected_publisher_id:
                    # Strictly require BOTH trusted key-store binding AND matching pack publisher identity (zero self-declared trust!)
                    if bound_pub != expected_publisher_id:
                        return False, (
                            f"Trusted key binding mismatch: key '{actual_kid}' is bound to '{bound_pub}', "
                            f"expected publisher '{expected_publisher_id}'."
                        )
                    if pack.publisher_id != expected_publisher_id:
                        return False, (
                            f"Pack metadata publisher_id mismatch: expected '{expected_publisher_id}', got '{pack.publisher_id}'."
                        )
                elif bound_pub and pack.publisher_id and bound_pub != pack.publisher_id:
                    return False, (
                        f"Publisher impersonation rejected: key '{actual_kid}' belongs to '{bound_pub}', not '{pack.publisher_id}'."
                    )
                try:
                    pub.verify(base64.b64decode(pack.signature), expected_digest.encode("utf-8"))
                except (InvalidSignature, ValueError, TypeError, KeyError):
                    return False, "Invalid Ed25519 signature."
            elif pack.signature_algorithm == "HMAC-SHA256":
                if not signing_secret:
                    return False, "Pack is HMAC-signed, but no signing_secret was provided for verification."
                expected_sig = hmac.new(
                    signing_secret.encode("utf-8"),
                    expected_digest.encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest()
                if not hmac.compare_digest(pack.signature, expected_sig):
                    return False, "Invalid HMAC-SHA256 signature."
            else:
                return False, f"Unsupported or missing signature_algorithm: {pack.signature_algorithm}"
        return True, "Pack integrity and signature verified."

    def export_pack(self, pack: PatternPack, output_path: str | Path) -> Path:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(pack.model_dump_json(indent=2), encoding="utf-8")
        return p

    def load_pack(self, input_path: str | Path) -> PatternPack:
        raw = Path(input_path).read_text(encoding="utf-8")
        return PatternPack.model_validate_json(raw)

    @staticmethod
    def _check_dependencies(pack: PatternPack, storage: StorageBackend) -> None:
        installed: dict[str, Version] = {}
        for p in storage.list_packs():
            parsed = _parse_semver(p.version)
            if p.pack_id not in installed or parsed > installed[p.pack_id]:
                installed[p.pack_id] = parsed
        for dep in pack.dependencies:
            m_idx = next((i for i, ch in enumerate(dep) if ch in "<>=!~"), -1)
            if m_idx != -1:
                dep_id = dep[:m_idx].strip()
                spec_str = dep[m_idx:].strip()
                if dep_id not in installed:
                    raise ValueError(f"Missing dependency '{dep_id}' (requires {spec_str}).")
                try:
                    spec = SpecifierSet(spec_str, prereleases=True)
                except InvalidSpecifier as exc:
                    raise ValueError(f"Invalid version specifier in dependency '{dep}'.") from exc
                if not spec.contains(installed[dep_id]):
                    raise ValueError(
                        f"Dependency '{dep_id}' version {installed[dep_id]} does not satisfy '{spec_str}'."
                    )
            else:
                if dep not in installed:
                    raise ValueError(f"Missing pack dependency: {dep}")

    def install_pack(
        self,
        pack: PatternPack,
        storage: StorageBackend,
        *,
        signing_secret: str | None = None,
        ed25519_public_pem: bytes | None = None,
        trusted_keys: TrustedKeyStore | None = None,
        require_signature: bool = True,
        allow_unsigned_local: bool = False,
        allow_downgrade: bool = False,
        pinned_key_fingerprint: str | None = None,
        expected_publisher_id: str | None = None,
    ) -> int:
        enforce_sig = require_signature and not allow_unsigned_local
        if enforce_sig and not pack.signature:
            raise ValueError(
                "Pack installation rejected: cryptographic signature required "
                "(pass allow_unsigned_local=True only for trusted local development)."
            )
        ok, msg = self.verify_pack(
            pack,
            signing_secret=signing_secret,
            ed25519_public_pem=ed25519_public_pem,
            trusted_keys=trusted_keys,
            pinned_key_fingerprint=pinned_key_fingerprint,
            expected_publisher_id=expected_publisher_id,
        )
        if not ok:
            raise ValueError(f"Pack verification failed: {msg}")

        # Anti-rollback check against highest installed semver for this pack_id
        same_packs = [p for p in storage.list_packs() if p.pack_id == pack.pack_id]
        if same_packs and not allow_downgrade:
            latest_installed = max(same_packs, key=lambda p: _parse_semver(p.version))
            if _parse_semver(pack.version) < _parse_semver(latest_installed.version):
                raise ValueError(
                    f"Rollback rejected for '{pack.pack_id}': installed {latest_installed.version} > incoming {pack.version}."
                )

        self._check_dependencies(pack, storage)

        storage.save_pack(pack)
        for pat in pack.patterns:
            storage.save_pattern(pat, operation="pack_install", rationale=f"Installed from {pack.pack_id}@{pack.version}")
        for rel in pack.relationships:
            storage.add_relationship(rel)
        storage.append_audit_log(
            "pack_manager",
            "install_pack",
            pack.pack_id,
            {"version": pack.version, "count": len(pack.patterns), "signed": bool(pack.signature)},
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

    def publish_to_directory(
        self,
        pack: PatternPack,
        registry_dir: str | Path,
        *,
        signing_secret: str | None = None,
        ed25519_public_pem: bytes | None = None,
        trusted_keys: TrustedKeyStore | None = None,
        require_signature: bool = True,
        allow_unsigned_local: bool = False,
    ) -> Path:
        """Cryptographically verify and publish a pack into a local or shared filesystem registry directory."""
        enforce_sig = require_signature and not allow_unsigned_local
        if enforce_sig and not pack.signature:
            raise ValueError("Publishing rejected: signature required (or pass allow_unsigned_local=True).")
        ok, msg = self.verify_pack(
            pack,
            signing_secret=signing_secret,
            ed25519_public_pem=ed25519_public_pem,
            trusted_keys=trusted_keys,
        )
        if not ok:
            raise ValueError(f"Cannot publish invalid pack: {msg}")
        dest = Path(registry_dir) / f"{pack.pack_id}@{pack.version}.vpack.json"
        return self.export_pack(pack, dest)

    def search_directory(self, registry_dir: str | Path, query: str = "") -> list[dict[str, Any]]:
        """Search packs in a local or shared filesystem registry directory."""
        root = Path(registry_dir)
        if not root.exists():
            return []
        results: list[dict[str, Any]] = []
        q = query.lower()
        for f in sorted(list(root.glob("*.vpack.json")) + list(root.glob("*.upipack.json"))):
            pack = self.load_pack(f)
            if not q or q in pack.pack_id.lower() or q in pack.name.lower() or q in pack.description.lower():
                results.append(
                    {
                        "pack_id": pack.pack_id,
                        "name": pack.name,
                        "version": pack.version,
                        "pattern_count": len(pack.patterns),
                        "signed": bool(pack.signature),
                        "signing_key_id": pack.signing_key_id,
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
        signing_secret: str | None = None,
        ed25519_public_pem: bytes | None = None,
        trusted_keys: TrustedKeyStore | None = None,
        require_signature: bool = True,
        allow_unsigned_local: bool = False,
    ) -> tuple[bool, str]:
        """Update an installed pack from a registry directory if a newer verified version is available."""
        installed = storage.get_pack(pack_id)
        candidates = [c for c in self.search_directory(registry_dir, pack_id) if c["pack_id"] == pack_id]
        if not candidates:
            return False, f"No pack named '{pack_id}' found in {registry_dir}."
        candidates.sort(key=lambda c: _parse_semver(c["version"]), reverse=True)
        latest_meta = candidates[0]
        if installed and _parse_semver(latest_meta["version"]) <= _parse_semver(installed.version):
            return False, f"Pack '{pack_id}' is already at latest version {installed.version}."
        latest_pack = self.load_pack(latest_meta["path"])
        cnt = self.install_pack(
            latest_pack,
            storage,
            signing_secret=signing_secret,
            ed25519_public_pem=ed25519_public_pem,
            trusted_keys=trusted_keys,
            require_signature=require_signature,
            allow_unsigned_local=allow_unsigned_local,
        )
        return True, f"Updated '{pack_id}' to v{latest_pack.version} ({cnt} patterns)."


class RemoteRegistryClient:
    """HTTP client for publishing/fetching Pattern Packs from a remote UPI registry server."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"X-API-Key": api_key} if api_key else {}
        self.timeout = timeout

    def fetch_pack(self, pack_id: str, version: str = "latest") -> PatternPack:
        try:
            import httpx
        except ImportError as exc:
            raise ImportError(
                'RemoteRegistryClient requires optional HTTP dependencies. Install with `pip install "veripattern[api]"`.'
            ) from exc

        resp = httpx.get(
            f"{self.base_url}/packs/{pack_id}/{version}",
            headers=self.headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return PatternPack.model_validate_json(resp.text)

    def publish_pack(self, pack: PatternPack) -> dict[str, Any]:
        try:
            import httpx
        except ImportError as exc:
            raise ImportError(
                'RemoteRegistryClient requires optional HTTP dependencies. Install with `pip install "veripattern[api]"`.'
            ) from exc

        resp = httpx.post(
            f"{self.base_url}/packs",
            headers={**self.headers, "Content-Type": "application/json"},
            content=pack.model_dump_json(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return dict(resp.json())
