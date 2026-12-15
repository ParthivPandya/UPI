"""Pattern Hub moderation & trust-state machine (draft -> scanned -> verified / quarantined / revoked)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from veripattern.core.models import PatternPack
from veripattern.packs.manager import PatternPackManager, TrustedKeyStore
from veripattern.privacy.policy import inspect_full_pack_payload
from veripattern.storage.base import StorageBackend


class HubListingStatus(str, Enum):
    DRAFT = "draft"
    SUBMITTED = "submitted"
    SECURITY_SCANNED = "security_scanned"
    REVIEWED = "reviewed"
    VERIFIED = "verified"
    VERIFIED_FOR_SPECIFIC_CONTEXT = "verified_for_specific_context"
    FLAGGED = "flagged"
    QUARANTINED = "quarantined"
    DEPRECATED = "deprecated"
    REVOKED = "revoked"


class ContextVerificationStatus(str, Enum):
    UNREVIEWED = "unreviewed"
    AUTOMATICALLY_CHECKED = "automatically_checked"
    REVIEWED = "reviewed"
    VERIFIED_FOR_SPECIFIC_CONTEXT = "verified_for_specific_context"


class ModerationEvent(BaseModel):
    """Append-only moderation & review audit entry."""

    actor: str
    from_status: HubListingStatus
    to_status: HubListingStatus
    reason: str = ""
    findings: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class HubListing(BaseModel):
    """Moderation metadata wrapping a signed PatternPack inside a registry/hub."""

    pack_id: str
    version: str
    publisher_id: str
    status: HubListingStatus = HubListingStatus.DRAFT
    security_scan_passed: bool = False
    signature_verified: bool = False
    moderation_history: list[ModerationEvent] = Field(default_factory=list)
    pack: PatternPack


class PatternHubCatalog:
    """In-memory / registry-backed Hub moderation state machine enforcing security scans before publication."""

    _INSTALL_BLOCKED = frozenset({HubListingStatus.QUARANTINED, HubListingStatus.REVOKED})

    def __init__(self, manager: PatternPackManager | None = None) -> None:
        self.manager = manager or PatternPackManager()
        self._listings: dict[tuple[str, str], HubListing] = {}

    def submit(self, pack: PatternPack) -> HubListing:
        key = (pack.pack_id, pack.version)
        listing = HubListing(
            pack_id=pack.pack_id,
            version=pack.version,
            publisher_id=pack.publisher_id,
            status=HubListingStatus.SUBMITTED,
            pack=pack,
        )
        listing.moderation_history.append(
            ModerationEvent(
                actor=pack.publisher_id or "anonymous",
                from_status=HubListingStatus.DRAFT,
                to_status=HubListingStatus.SUBMITTED,
                reason="submitted_for_hub_security_and_trust_review",
            )
        )
        self._listings[key] = listing
        return listing

    def scan_and_verify(
        self,
        pack_id: str,
        version: str,
        *,
        trusted_keys: TrustedKeyStore | None = None,
        ed25519_public_pem: bytes | None = None,
        actor: str = "hub-automated-scanner",
    ) -> HubListing:
        listing = self._get(pack_id, version)
        if listing.status in self._INSTALL_BLOCKED:
            raise ValueError(f"Pack '{pack_id}@{version}' is '{listing.status.value}' and cannot pass automated scan.")

        _, scan = inspect_full_pack_payload(listing.pack.model_dump(mode="json"), is_public=True)
        if not scan.passed:
            self._transition(
                listing,
                HubListingStatus.QUARANTINED,
                actor=actor,
                reason="privacy_or_code_exec_policy_violation",
                findings=scan.findings,
            )
            listing.security_scan_passed = False
            return listing

        ok_sig, sig_msg = self.manager.verify_pack(
            listing.pack,
            trusted_keys=trusted_keys,
            ed25519_public_pem=ed25519_public_pem,
            expected_publisher_id=listing.publisher_id or None,
        )
        listing.security_scan_passed = True
        listing.signature_verified = ok_sig
        listing.pack.context_verification_status = ContextVerificationStatus.AUTOMATICALLY_CHECKED.value
        self._transition(
            listing,
            HubListingStatus.SECURITY_SCANNED,
            actor=actor,
            reason=f"privacy_clean; signature_check={sig_msg}",
        )
        return listing

    def approve_verified(
        self,
        pack_id: str,
        version: str,
        *,
        reviewer: str,
        rationale: str = "independent_review_passed",
        verified_contexts: list[str] | None = None,
        applicability_limitations: list[str] | None = None,
        known_counterexamples: list[str] | None = None,
        validation_datasets: list[str] | None = None,
        independent_replication_count: int = 0,
    ) -> HubListing:
        listing = self._get(pack_id, version)
        if listing.status not in (HubListingStatus.SECURITY_SCANNED, HubListingStatus.REVIEWED):
            raise ValueError(f"Pack must be SECURITY_SCANNED before VERIFIED (current='{listing.status.value}').")
        if not (listing.security_scan_passed and listing.signature_verified):
            raise ValueError("Pack failed security scan or cryptographic signature check; cannot mark VERIFIED.")
        if verified_contexts:
            listing.pack.context_verification_status = ContextVerificationStatus.VERIFIED_FOR_SPECIFIC_CONTEXT.value
            listing.pack.verified_contexts = list(verified_contexts)
            target_state = HubListingStatus.VERIFIED_FOR_SPECIFIC_CONTEXT
        else:
            listing.pack.context_verification_status = ContextVerificationStatus.REVIEWED.value
            target_state = HubListingStatus.VERIFIED
        if applicability_limitations:
            listing.pack.applicability_limitations = list(applicability_limitations)
        if known_counterexamples:
            listing.pack.known_counterexamples = list(known_counterexamples)
        if validation_datasets:
            listing.pack.validation_datasets = list(validation_datasets)
        listing.pack.independent_replication_count = max(
            listing.pack.independent_replication_count, int(independent_replication_count)
        )
        listing.pack.last_validated_at = datetime.now(UTC)
        self._transition(listing, target_state, actor=reviewer, reason=rationale)
        return listing

    def flag_pack(self, pack_id: str, version: str, *, reporter: str, reason: str) -> HubListing:
        listing = self._get(pack_id, version)
        if listing.status in self._INSTALL_BLOCKED:
            return listing
        self._transition(listing, HubListingStatus.FLAGGED, actor=reporter, reason=reason)
        return listing

    def quarantine_pack(self, pack_id: str, version: str, *, moderator: str, reason: str) -> HubListing:
        listing = self._get(pack_id, version)
        self._transition(listing, HubListingStatus.QUARANTINED, actor=moderator, reason=reason)
        return listing

    def deprecate_pack(self, pack_id: str, version: str, *, maintainer: str, reason: str) -> HubListing:
        listing = self._get(pack_id, version)
        self._transition(listing, HubListingStatus.DEPRECATED, actor=maintainer, reason=reason)
        return listing

    def revoke_pack(self, pack_id: str, version: str, *, moderator: str, reason: str) -> HubListing:
        listing = self._get(pack_id, version)
        self._transition(listing, HubListingStatus.REVOKED, actor=moderator, reason=reason)
        return listing

    def install_verified(
        self,
        pack_id: str,
        version: str,
        storage: StorageBackend,
        *,
        trusted_keys: TrustedKeyStore | None = None,
        ed25519_public_pem: bytes | None = None,
    ) -> int:
        listing = self._get(pack_id, version)
        if listing.status in self._INSTALL_BLOCKED:
            raise ValueError(f"Installation blocked: pack '{pack_id}@{version}' is '{listing.status.value}'.")
        return self.manager.install_pack(
            listing.pack,
            storage,
            trusted_keys=trusted_keys,
            ed25519_public_pem=ed25519_public_pem,
            expected_publisher_id=listing.publisher_id or None,
            require_signature=True,
        )

    def get_listing(self, pack_id: str, version: str) -> HubListing | None:
        return self._listings.get((pack_id, version))

    def list_by_status(self, status: HubListingStatus | None = None) -> list[dict[str, Any]]:
        out = []
        for item in self._listings.values():
            if status is None or item.status == status:
                out.append(
                    {
                        "pack_id": item.pack_id,
                        "version": item.version,
                        "publisher_id": item.publisher_id,
                        "status": item.status.value,
                        "security_scan_passed": item.security_scan_passed,
                        "signature_verified": item.signature_verified,
                    }
                )
        return out

    def _get(self, pack_id: str, version: str) -> HubListing:
        listing = self._listings.get((pack_id, version))
        if listing is None:
            raise KeyError(f"Hub listing not found: {pack_id}@{version}")
        return listing

    @staticmethod
    def _transition(
        listing: HubListing,
        target: HubListingStatus,
        *,
        actor: str,
        reason: str,
        findings: list[str] | None = None,
    ) -> None:
        prev = listing.status
        listing.status = target
        listing.moderation_history.append(
            ModerationEvent(
                actor=actor,
                from_status=prev,
                to_status=target,
                reason=reason,
                findings=findings or [],
            )
        )
