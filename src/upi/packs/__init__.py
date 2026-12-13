"""Pattern Pack & Marketplace Manager (safe JSON-only serialization + HMAC/Ed25519 signing)."""

from upi.packs.manager import (
    PatternPackManager,
    RemoteRegistryClient,
    TrustedKeyStore,
    compute_key_id,
    generate_ed25519_keypair,
)

__all__ = [
    "PatternPackManager",
    "RemoteRegistryClient",
    "TrustedKeyStore",
    "compute_key_id",
    "generate_ed25519_keypair",
]
