"""First-class Evidence & Validation Engine with FDR control, independent replication, causal guards, and time-series stats."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_pem_private_key,
    load_pem_public_key,
)
from scipy import stats

from veripattern.core.models import (
    ConfidenceDimensions,
    EvaluationRecord,
    EvaluationState,
    EvidenceBundle,
    EvidenceClassification,
    EvidencePolarity,
    PatternDefinition,
    PatternFamily,
    ReplicationEvidence,
    ReplicationTrustTier,
    VerificationState,
)
from veripattern.ingestion.engine import DatasetBundle, assess_sample_overlap


def benjamini_hochberg_adjust(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [1.0] * m
    running_min = 1.0
    for rev_idx in range(m - 1, -1, -1):
        orig_idx, p = indexed[rev_idx]
        rank = rev_idx + 1
        val = min(1.0, (p * m) / rank)
        running_min = min(running_min, val)
        adj[orig_idx] = round(running_min, 8)
    return adj


def bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Compute conservative Bonferroni-adjusted p-values."""
    m = max(1, len(p_values))
    return [round(min(1.0, p * m), 8) for p in p_values]


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [1.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank_idx))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 8)
    return adj


def deflated_performance_probability(
    fold_deltas_or_returns: np.ndarray | list[float],
    *,
    n_trials: int = 1,
    trial_variance: float | None = None,
) -> dict[str, float]:
    """
    Bailey & Lopez de Prado style Deflated Sharpe / Overfitting-Corrected Test Statistic
    accounting for `n_trials` searched rules/hyperparameters, non-Gaussian skewness & kurtosis.
    Works strictly offline with numpy & scipy.
    """
    x = np.asarray(fold_deltas_or_returns, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    k_trials = max(1, int(n_trials))
    if n < 3:
        return {
            "observed_sr": 0.0,
            "benchmark_sr": 0.0,
            "deflated_probability": 0.0,
            "overfit_p_value": 1.0,
            "n_trials": float(k_trials),
            "sample_count": float(n),
        }
    std = float(np.std(x, ddof=1))
    sr = float(np.mean(x) / max(1e-12, std))
    skew = float(stats.skew(x, bias=False)) if n >= 3 else 0.0
    kurt = float(stats.kurtosis(x, fisher=False, bias=False)) if n >= 4 else 3.0
    t_var = float(trial_variance) if trial_variance is not None else max(1e-4, float(np.var(x, ddof=1)) or 0.01)

    euler_gamma = 0.5772156649015329
    if k_trials <= 1:
        sr_bench = 0.0
    else:
        z1 = float(stats.norm.ppf(1.0 - 1.0 / k_trials))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (k_trials * np.e)))
        sr_bench = float(np.sqrt(t_var) * ((1.0 - euler_gamma) * z1 + euler_gamma * z2))

    denom_inner = max(1e-8, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr**2))
    z_dsr = float(((sr - sr_bench) * np.sqrt(max(1, n - 1))) / np.sqrt(denom_inner))
    prob = float(stats.norm.cdf(z_dsr))
    return {
        "observed_sr": round(sr, 4),
        "benchmark_sr": round(sr_bench, 4),
        "deflated_probability": round(prob, 4),
        "overfit_p_value": round(1.0 - prob, 6),
        "n_trials": float(k_trials),
        "sample_count": float(n),
    }


def white_reality_check(
    strategy_scores: np.ndarray,
    *,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """
    White's Reality Check / max-t bootstrap p-value across `m` tested strategies (`n_samples x m_trials`),
    evaluating whether the best trial beats random data snooping offline.
    """
    mat = np.asarray(strategy_scores, dtype=float)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    n_obs, m_trials = mat.shape
    if n_obs < 3 or m_trials < 1:
        return {"max_mean_gain": 0.0, "reality_check_p_value": 1.0, "m_trials": float(m_trials)}
    means = np.mean(mat, axis=0)
    obs_max = float(np.max(means))
    centered = mat - means[None, :]
    rng = np.random.default_rng(seed)
    boot_ge = 0
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_obs, size=n_obs)
        boot_max = float(np.max(np.mean(centered[idx], axis=0)))
        if boot_max >= obs_max - 1e-12:
            boot_ge += 1
    p_val = (boot_ge + 1) / (n_bootstrap + 1)
    return {
        "max_mean_gain": round(obs_max, 6),
        "reality_check_p_value": round(float(p_val), 6),
        "m_trials": float(m_trials),
    }


def benjamini_hochberg(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg FDR multiple-testing correction. Returns list of reject-null booleans."""
    adj = benjamini_hochberg_adjust(p_values)
    return [p <= alpha for p in adj]


def canonical_replication_manifest(replication: ReplicationEvidence) -> bytes:
    """Serialize canonical dataset, cohort, protocol, and audit-report claims for cryptographic signing."""
    exp = replication.attestation_expires_at.isoformat() if replication.attestation_expires_at is not None else ""
    payload = {
        "dataset_id": replication.dataset_id,
        "dataset_hash": replication.dataset_hash,
        "source_id": replication.source_id,
        "cohort_id": replication.cohort_id,
        "collection_period": replication.collection_period,
        "independence_method": replication.independence_method,
        "issuer_id": replication.issuer_id,
        "auditor_id": replication.auditor_id,
        "reviewer_identity": replication.reviewer_identity,
        "audit_report_hash": replication.audit_report_hash,
        "methodology": replication.methodology,
        "split_protocol": replication.split_protocol,
        "attestation_expires_at": exp,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_replication_manifest(
    replication: ReplicationEvidence,
    *,
    private_pem: bytes,
    issuer_id: str,
    auditor_id: str = "",
    reviewer_identity: str = "",
    audit_report_hash: str = "",
    methodology: str = "",
    split_protocol: str = "",
    expires_at: datetime | None = None,
) -> ReplicationEvidence:
    """
    Cryptographically sign ReplicationEvidence with an Ed25519 private key.

    Note: Signing never self-grants `INDEPENDENTLY_AUDITED` at creation time; elevation
    requires verifying the key against an explicit external auditor trust root
    (`TrustedKeyStore.register_auditor`) in `verify_replication_manifest`.
    """
    priv = load_pem_private_key(private_pem, password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise TypeError("Only Ed25519 private keys are supported for replication manifest attestation.")
    pub_pem = priv.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
    key_id = f"ed25519-{hashlib.sha256(pub_pem).hexdigest()[:16]}"
    rep_signed = replication.model_copy(
        update={
            "issuer_id": issuer_id,
            "auditor_id": auditor_id,
            "reviewer_identity": reviewer_identity or auditor_id,
            "audit_report_hash": audit_report_hash,
            "methodology": methodology,
            "split_protocol": split_protocol,
            "attestation_expires_at": expires_at,
            "manifest_key_id": key_id,
            "attestation_timestamp": datetime.now(UTC),
        }
    )
    sig = base64.b64encode(priv.sign(canonical_replication_manifest(rep_signed))).decode("ascii")
    initial_tier = (
        ReplicationTrustTier.CALLER_ASSERTED
        if (auditor_id and auditor_id != issuer_id)
        else ReplicationTrustTier.CRYPTOGRAPHICALLY_ATTESTED
    )
    return rep_signed.model_copy(
        update={
            "manifest_signature": sig,
            "trust_tier": initial_tier,
            "trust_note": (
                "Manifest carries an Ed25519 signature; external auditor independence requires "
                "TrustedKeyStore.register_auditor verification."
            ),
        }
    )


def verify_replication_manifest(
    replication: ReplicationEvidence,
    *,
    trusted_keys: Any | None = None,
    expected_contributor: str = "",
) -> tuple[bool, ReplicationTrustTier, str]:
    """
    Verify 4-tier replication provenance trust against explicit trust configuration:
      - INDEPENDENTLY_AUDITED: valid non-expired Ed25519 signature from a key explicitly
        registered with role 'independent_auditor' (register_auditor) != issuer/contributor
      - CRYPTOGRAPHICALLY_ATTESTED: valid non-expired Ed25519 signature bound to pinned issuer/publisher
      - ISSUER_IDENTIFIED: unsigned, but explicit source_id + cohort/period + non-self-declared method
      - CALLER_ASSERTED: self-declared or incomplete provenance
    """
    if replication.manifest_signature:
        if trusted_keys is None:
            return False, ReplicationTrustTier.CALLER_ASSERTED, "manifest_signature_requires_trusted_keys"
        if replication.attestation_expires_at is not None:
            exp_dt = replication.attestation_expires_at
            exp_cmp = exp_dt if exp_dt.tzinfo is not None else exp_dt.replace(tzinfo=UTC)
            if datetime.now(UTC) >= exp_cmp:
                return False, ReplicationTrustTier.CALLER_ASSERTED, "manifest_attestation_expired"
        kid = replication.manifest_key_id or ""
        if hasattr(trusted_keys, "is_revoked") and trusted_keys.is_revoked(kid):
            return False, ReplicationTrustTier.CALLER_ASSERTED, f"attestation_key_revoked:{kid}"
        if hasattr(trusted_keys, "is_expired") and trusted_keys.is_expired(kid):
            return False, ReplicationTrustTier.CALLER_ASSERTED, f"attestation_key_expired:{kid}"
        pub_pem = trusted_keys.get_key(kid)
        if pub_pem is None:
            return False, ReplicationTrustTier.CALLER_ASSERTED, f"untrusted_attestation_key:{kid}"
        bound_pub = trusted_keys.get_publisher(kid) if hasattr(trusted_keys, "get_publisher") else None
        claimed_actor = replication.auditor_id or replication.issuer_id
        if bound_pub and claimed_actor and bound_pub != claimed_actor:
            return False, ReplicationTrustTier.CALLER_ASSERTED, f"attestation_publisher_mismatch:{bound_pub}!={claimed_actor}"
        if not claimed_actor:
            return False, ReplicationTrustTier.CALLER_ASSERTED, "attestation_missing_actor_identity"
        pub_obj = load_pem_public_key(pub_pem)
        if not isinstance(pub_obj, Ed25519PublicKey):
            return False, ReplicationTrustTier.CALLER_ASSERTED, "unsupported_public_key_type"
        try:
            pub_obj.verify(base64.b64decode(replication.manifest_signature), canonical_replication_manifest(replication))
        except (InvalidSignature, ValueError):
            return False, ReplicationTrustTier.CALLER_ASSERTED, "invalid_replication_manifest_signature"

        key_role = trusted_keys.get_key_role(kid) if hasattr(trusted_keys, "get_key_role") else "publisher"
        has_distinct_auditor = bool(
            replication.auditor_id
            and replication.auditor_id != replication.issuer_id
            and (not expected_contributor or replication.auditor_id != expected_contributor)
        )
        if has_distinct_auditor and key_role == "independent_auditor":
            return True, ReplicationTrustTier.INDEPENDENTLY_AUDITED, "verified_external_auditor_signature"
        if has_distinct_auditor and key_role != "independent_auditor":
            return (
                True,
                ReplicationTrustTier.CRYPTOGRAPHICALLY_ATTESTED,
                "verified_issuer_signature_missing_independent_auditor_root",
            )
        return True, ReplicationTrustTier.CRYPTOGRAPHICALLY_ATTESTED, "verified_signature"

    if (
        replication.source_id
        and (replication.cohort_id or replication.collection_period)
        and replication.independence_method in ("verified_cohort", "verified_split_archive", "external_audit")
    ):
        return True, ReplicationTrustTier.ISSUER_IDENTIFIED, "issuer_identified_without_signature"

    return True, ReplicationTrustTier.CALLER_ASSERTED, "caller_asserted_only"


def evaluate_replication_policy(
    *,
    pattern: PatternDefinition,
    dataset: DatasetBundle | None,
    evidences: list[EvidenceBundle],
    replication: ReplicationEvidence | None,
    is_independent_replication: bool | None,
    shared_sample_overlap_ratio: float | None,
    source_id: str,
    cohort_id: str,
    collection_period: str,
    independence_method: str,
    verified_methods: frozenset[str],
    trusted_keys: Any | None = None,
    require_cryptographic_attestation: bool = False,
) -> dict[str, Any]:
    """
    Single centralized replication & sample-overlap decision policy shared across SDK, API, and CLI.
    Guarantees:
      - Missing, rotated, ephemeral, or mismatched HMAC keys ALWAYS yield overlap_status='UNKNOWN' (never 0.0).
      - UNKNOWN overlap cannot silently become INDEPENDENCE_VERIFIED via verified_cohort alone.
      - Self-declared independence stays ASSERTED_INDEPENDENT (PRELIMINARY), never INDEPENDENCE_VERIFIED.
    """
    fp_method = "none"
    fp_key_id = "none"
    fp_key_scope = "none"
    fp_coverage = 0.0
    computed_overlap: float | None = None
    overlap_status = "UNKNOWN"
    overlap_detail = "no_overlap_evidence_available"

    if dataset is not None and dataset.row_fingerprints:
        target_fps = dataset.row_fingerprints
        target_method = dataset.fingerprint_method
        target_key_id = dataset.fingerprint_key_id
        target_key_scope = dataset.fingerprint_key_scope
        target_cov = dataset.fingerprint_coverage
    elif replication is not None and replication.row_fingerprints:
        target_fps = replication.row_fingerprints
        target_method = "hmac_sha256"
        target_key_id = replication.fingerprint_key_id
        target_key_scope = replication.fingerprint_key_scope
        target_cov = 1.0
    else:
        target_fps = []
        target_method = "none"
        target_key_id = dataset.fingerprint_key_id if dataset is not None else "none"
        target_key_scope = dataset.fingerprint_key_scope if dataset is not None else "none"
        target_cov = 0.0

    key_incompatible = False
    if pattern.evidence.row_fingerprints and target_fps:
        computed_overlap, overlap_status, fp_coverage = assess_sample_overlap(
            pattern.evidence.row_fingerprints,
            target_fps,
            method_a=pattern.evidence.fingerprint_method,
            method_b=target_method,
            key_id_a=pattern.evidence.fingerprint_key_id,
            key_id_b=target_key_id,
            key_scope_a=pattern.evidence.fingerprint_key_scope,
            key_scope_b=target_key_scope,
            coverage_a=pattern.evidence.fingerprint_coverage or 1.0,
            coverage_b=target_cov,
        )
        if overlap_status == "UNKNOWN":
            key_incompatible = True
            overlap_detail = (
                f"incompatible_or_ephemeral_fingerprint_keys("
                f"{pattern.evidence.fingerprint_key_id}/{pattern.evidence.fingerprint_key_scope}"
                f" vs {target_key_id}/{target_key_scope})"
            )
        else:
            fp_method = pattern.evidence.fingerprint_method
            fp_key_id = target_key_id
            fp_key_scope = target_key_scope
            overlap_detail = "no_overlap_verified" if overlap_status == "VERIFIED" else "overlap_assessed"
    elif dataset is not None:
        fp_key_id = dataset.fingerprint_key_id
        fp_key_scope = dataset.fingerprint_key_scope

    # Manual ratio cannot disguise incompatible HMAC keys if fingerprints conflicted
    overlap_candidates = [v for v in (shared_sample_overlap_ratio, computed_overlap) if v is not None]
    effective_overlap: float | None = max(overlap_candidates) if overlap_candidates else None
    if shared_sample_overlap_ratio is not None and computed_overlap is None and not key_incompatible:
        overlap_status = (
            "ESTIMATED_HIGH"
            if shared_sample_overlap_ratio >= 0.05
            else ("VERIFIED" if independence_method in ("verified_split_archive", "external_audit") else "ESTIMATED_LOW")
        )
    elif effective_overlap is not None and effective_overlap >= 0.05:
        overlap_status = "ESTIMATED_HIGH"

    no_high_overlap = effective_overlap is None or effective_overlap < 0.05
    unique_datasets = set(pattern.evidence.dataset_refs)
    unique_hashes = {h for h in pattern.evidence.dataset_hashes if h}
    verified_ev = any(
        e.is_independent_replication
        and (e.shared_sample_overlap_ratio is None or e.shared_sample_overlap_ratio < 0.05)
        and e.independence_method in verified_methods
        and bool(e.source_id or e.cohort_id)
        for e in evidences
    )
    asserted_ev = any(
        e.is_independent_replication and (e.shared_sample_overlap_ratio is None or e.shared_sample_overlap_ratio < 0.05)
        for e in evidences
    )

    no_same_dataset = True
    no_dup_hash = True
    if dataset is not None:
        unique_datasets.add(dataset.dataset_id)
        if dataset.dataset_hash:
            unique_hashes.add(dataset.dataset_hash)
        if dataset.dataset_id in pattern.evidence.dataset_refs and len(pattern.evidence.dataset_refs) <= 1:
            no_same_dataset = False
        if dataset.dataset_hash and dataset.dataset_hash in pattern.evidence.dataset_hashes:
            no_dup_hash = False
    elif replication is not None:
        unique_datasets.add(replication.dataset_id)
        if replication.dataset_hash:
            unique_hashes.add(replication.dataset_hash)

    for e in evidences:
        unique_datasets.add(e.dataset_id)
        if e.dataset_hash:
            unique_hashes.add(e.dataset_hash)

    has_provenance_source = bool(source_id)
    has_provenance_cohort = bool(cohort_id or collection_period)
    method_is_verified = independence_method in verified_methods
    verified_policy_ok = False
    explicit_rep_ok = True

    manifest_ok = True
    attestation_detail = "unattested"
    if replication is not None:
        manifest_ok, trust_tier, attestation_detail = verify_replication_manifest(
            replication,
            trusted_keys=trusted_keys,
            expected_contributor=pattern.contributor,
        )
    elif has_provenance_source and has_provenance_cohort and method_is_verified:
        trust_tier = ReplicationTrustTier.ISSUER_IDENTIFIED
        attestation_detail = "issuer_identified_without_signature"
    else:
        trust_tier = ReplicationTrustTier.CALLER_ASSERTED
        attestation_detail = "caller_asserted_only"

    crypto_satisfied = (not require_cryptographic_attestation) or trust_tier in (
        ReplicationTrustTier.CRYPTOGRAPHICALLY_ATTESTED,
        ReplicationTrustTier.INDEPENDENTLY_AUDITED,
    )

    if is_independent_replication is False or not manifest_ok:
        explicit_rep_ok = False
        replication_status = "UNKNOWN"
    elif not no_same_dataset or not no_dup_hash:
        replication_status = "SAME_DATASET"
    elif not no_high_overlap or overlap_status == "ESTIMATED_HIGH":
        replication_status = "OVERLAPPING"
    elif (is_independent_replication is True and len(unique_datasets) >= 2) or (verified_ev and len(unique_datasets) >= 2):
        if verified_ev and len(unique_datasets) >= 2 and not key_incompatible and crypto_satisfied:
            replication_status = "INDEPENDENCE_VERIFIED"
            verified_policy_ok = True
        elif method_is_verified and has_provenance_source and has_provenance_cohort:
            if not crypto_satisfied or (
                overlap_status == "UNKNOWN"
                and (
                    key_incompatible
                    or (
                        independence_method != "verified_split_archive"
                        and not (
                            independence_method == "external_audit"
                            and trust_tier in (
                                ReplicationTrustTier.ISSUER_IDENTIFIED,
                                ReplicationTrustTier.CRYPTOGRAPHICALLY_ATTESTED,
                                ReplicationTrustTier.INDEPENDENTLY_AUDITED,
                            )
                        )
                    )
                )
            ):
                replication_status = "INDEPENDENCE_REVIEW_REQUIRED"
            else:
                replication_status = "INDEPENDENCE_VERIFIED"
                verified_policy_ok = True
        elif method_is_verified:
            replication_status = "INDEPENDENCE_REVIEW_REQUIRED"
        else:
            replication_status = "ASSERTED_INDEPENDENT"
    elif asserted_ev and len(unique_datasets) >= 2:
        replication_status = "ASSERTED_INDEPENDENT"
    else:
        if dataset is not None and is_independent_replication is None:
            explicit_rep_ok = False
        replication_status = "UNKNOWN"

    return {
        "overlap_status": overlap_status,
        "overlap_detail": overlap_detail,
        "key_incompatible": key_incompatible,
        "effective_overlap": effective_overlap,
        "fp_method": fp_method,
        "fp_key_id": fp_key_id,
        "fp_key_scope": fp_key_scope,
        "fp_coverage": fp_coverage,
        "unique_datasets": unique_datasets,
        "unique_hashes": unique_hashes,
        "replication_status": replication_status,
        "trust_tier": trust_tier,
        "manifest_ok": manifest_ok,
        "crypto_satisfied": crypto_satisfied,
        "attestation_detail": attestation_detail,
        "verified_policy_ok": verified_policy_ok,
        "no_same_dataset_only": no_same_dataset,
        "no_duplicate_dataset_hash": no_dup_hash,
        "no_high_sample_overlap": no_high_overlap,
        "explicit_replication_declared": explicit_rep_ok,
    }


class ValidationEngine:
    """
    Validates candidate patterns with positive/negative/boundary/contradictory evidence,
    FDR multiple-testing gates, explicit independent replication checks, causal-claim protection,
    and dependence-aware time-series statistics.
    """

    DEFAULT_POLICIES: dict[PatternFamily, dict[str, Any]] = {
        PatternFamily.STATISTICAL: {"min_samples": 20, "max_p": 0.05, "min_effect": 0.2, "min_replications": 1},
        PatternFamily.TEMPORAL: {"min_samples": 15, "max_p": 0.05, "min_effect": 0.2, "min_replications": 1},
        PatternFamily.SEQUENTIAL: {"min_samples": 5, "max_p": 0.1, "min_effect": 0.15, "min_replications": 1},
        PatternFamily.STRUCTURAL: {"min_samples": 4, "max_p": 0.1, "min_effect": 0.1, "min_replications": 1},
        PatternFamily.SEMANTIC: {"min_samples": 5, "max_p": 0.1, "min_effect": 0.2, "min_replications": 1},
        PatternFamily.SOFTWARE: {"min_samples": 1, "max_p": 1.0, "min_effect": 0.0, "min_replications": 1},
    }
    EXPERIMENTAL_METHODOLOGIES = frozenset({"controlled_experiment", "randomized_intervention", "ab_test"})
    VERIFIED_INDEPENDENCE_METHODS = frozenset({"verified_cohort", "verified_split_archive", "external_audit"})

    def evaluate(
        self,
        pattern: PatternDefinition,
        *,
        dataset: DatasetBundle | None = None,
        existing_evidence: list[EvidenceBundle] | None = None,
        replication: ReplicationEvidence | None = None,
        is_independent_replication: bool | None = None,
        shared_sample_overlap_ratio: float | None = None,
        source_id: str = "",
        cohort_id: str = "",
        collection_period: str = "",
        independence_method: str = "none",
        independence_justification: str = "",
        group_column: str | None = None,
        correction_method: str = "benjamini_hochberg",
        hypothesis_count: int | None = None,
        family_p_values: list[float] | None = None,
        p_value_aggregation: str = "fisher",
        alpha: float = 0.05,
        seed: int = 42,
        n_bootstrap: int = 200,
        n_permutations: int = 200,
        trusted_keys: Any | None = None,
        require_cryptographic_attestation: bool = False,
        _precomputed_eval_metrics: dict[str, float] | None = None,
    ) -> EvaluationRecord:
        rng = np.random.default_rng(seed)
        policy = self.DEFAULT_POLICIES.get(
            pattern.pattern_family, {"min_samples": 20, "max_p": 0.05, "min_effect": 0.2, "min_replications": 1}
        )

        if replication is not None:
            if is_independent_replication is None:
                is_independent_replication = replication.is_independent_replication
            if shared_sample_overlap_ratio is None:
                shared_sample_overlap_ratio = replication.sample_overlap_ratio
            source_id = source_id or replication.source_id
            cohort_id = cohort_id or replication.cohort_id
            collection_period = collection_period or replication.collection_period
            if independence_method == "none":
                independence_method = replication.independence_method
            independence_justification = independence_justification or replication.independence_justification

        if dataset is not None:
            source_id = source_id or dataset.source_id

        evidences = list(existing_evidence or [])
        metrics: dict[str, float] = {}
        passed_gates: list[str] = []
        failed_gates: list[str] = []
        meta_analysis: dict[str, Any] = {}

        rep_pol = evaluate_replication_policy(
            pattern=pattern,
            dataset=dataset,
            evidences=evidences,
            replication=replication,
            is_independent_replication=is_independent_replication,
            shared_sample_overlap_ratio=shared_sample_overlap_ratio,
            source_id=source_id,
            cohort_id=cohort_id,
            collection_period=collection_period,
            independence_method=independence_method,
            verified_methods=self.VERIFIED_INDEPENDENCE_METHODS,
            trusted_keys=trusted_keys,
            require_cryptographic_attestation=require_cryptographic_attestation,
        )
        overlap_status = rep_pol["overlap_status"]
        fp_method = rep_pol["fp_method"]
        fp_key_id = rep_pol["fp_key_id"]
        fp_key_scope = rep_pol["fp_key_scope"]
        fp_coverage = rep_pol["fp_coverage"]
        effective_overlap = rep_pol["effective_overlap"]
        replication_status = rep_pol["replication_status"]
        trust_tier = rep_pol["trust_tier"]
        unique_datasets = rep_pol["unique_datasets"]
        unique_hashes = rep_pol["unique_hashes"]

        if effective_overlap is not None:
            metrics["sample_overlap_ratio"] = effective_overlap

        leakage_checks: dict[str, bool] = {
            "no_same_dataset_only": rep_pol["no_same_dataset_only"],
            "no_duplicate_dataset_hash": rep_pol["no_duplicate_dataset_hash"],
            "no_excessive_duplicates": True,
            "no_high_sample_overlap": rep_pol["no_high_sample_overlap"],
            "temporal_order_respected": True,
            "causation_not_assumed": True,
            "explicit_replication_declared": rep_pol["explicit_replication_declared"],
            "verified_independence_policy": rep_pol["verified_policy_ok"],
            "compatible_fingerprint_keys": not rep_pol["key_incompatible"],
            "manifest_attestation_valid": rep_pol["manifest_ok"],
        }

        if not rep_pol["manifest_ok"]:
            failed_gates.append(rep_pol["attestation_detail"])
        if not rep_pol["crypto_satisfied"]:
            failed_gates.append("requires_cryptographic_attestation")
        if not rep_pol["no_same_dataset_only"]:
            failed_gates.append("requires_independent_replication_dataset")
        if not rep_pol["no_duplicate_dataset_hash"]:
            failed_gates.append("duplicate_dataset_hash_detected")
        if effective_overlap is not None and effective_overlap >= 0.05:
            failed_gates.append(f"sample_overlap_too_high:{effective_overlap:.2f}")
        if is_independent_replication is False:
            failed_gates.append("explicitly_non_independent_replication")

        # Explicit causal-claim protection
        has_experimental_support = any(
            e.polarity == EvidencePolarity.POSITIVE
            and (
                e.evidence_classification == EvidenceClassification.EXPERIMENTALLY_SUPPORTED_CAUSAL
                or e.methodology in self.EXPERIMENTAL_METHODOLOGIES
            )
            for e in evidences
        )
        claims_causation = pattern.outcomes.is_causal_claim or pattern.outcomes.evidence_classification in (
            EvidenceClassification.CAUSAL_HYPOTHESIS,
            EvidenceClassification.EXPERIMENTALLY_SUPPORTED_CAUSAL,
        )
        if claims_causation and not has_experimental_support:
            leakage_checks["causation_not_assumed"] = False
            failed_gates.append("causal_claim_requires_experimental_evidence")
        else:
            passed_gates.append("causal_classification_ok")

        # Run empirical evaluation on provided dataset if available
        if dataset is not None:
            dup_ratio = dataset.quality.duplicate_rows / max(1, dataset.quality.sample_count)
            if dup_ratio > 0.25:
                leakage_checks["no_excessive_duplicates"] = False
                failed_gates.append("excessive_duplicate_rows")
            else:
                passed_gates.append("duplicate_ratio_ok")

            # Chronological / temporal leakage guard across both NumPy time series and DataFrames
            if not dataset.timestamps_monotonic:
                leakage_checks["temporal_order_respected"] = False
                failed_gates.append("non_monotonic_temporal_order")
            elif isinstance(dataset.data, pd.DataFrame):
                for ts_col in ("timestamp", "created_at", "event_time", "time", "date"):
                    if ts_col in dataset.data.columns:
                        ts_vals = pd.to_datetime(dataset.data[ts_col], errors="coerce").dropna()
                        if len(ts_vals) >= 2 and not ts_vals.is_monotonic_increasing:
                            leakage_checks["temporal_order_respected"] = False
                            failed_gates.append("non_monotonic_temporal_order")
                        break

            eval_metrics = (
                dict(_precomputed_eval_metrics)
                if _precomputed_eval_metrics is not None
                else self._evaluate_on_dataset(
                    pattern, dataset, rng, n_bootstrap, n_permutations, group_column=group_column
                )
            )
            metrics.update(eval_metrics)
        else:
            if evidences:
                pos = sum(e.positive_matches for e in evidences if e.polarity == EvidencePolarity.POSITIVE)
                neg = sum(e.negative_matches for e in evidences if e.polarity == EvidencePolarity.NEGATIVE)
                tot = sum(e.sample_count for e in evidences)
                eff_pairs = [
                    (float(e.effect_size), max(4, int(e.sample_count)))
                    for e in evidences
                    if e.effect_size is not None
                ]
                # Combine ONLY raw unadjusted study p-values (never mix adjusted_p_value into Fisher/Stouffer!)
                raw_study_evidences = [
                    e for e in evidences if (e.raw_p_value is not None or e.p_value is not None)
                ]
                raw_pvals = [
                    float(e.raw_p_value if e.raw_p_value is not None else e.p_value)  # type: ignore[arg-type]
                    for e in raw_study_evidences
                ]
                metrics["sample_count"] = float(tot)
                metrics["positive_rate"] = round(pos / max(1, tot), 4)
                metrics["negative_rate"] = round(neg / max(1, tot), 4)

                if eff_pairs:
                    effs_vals = np.asarray([x[0] for x in eff_pairs], dtype=float)
                    # Check directional contradictions across studies
                    if np.any(effs_vals > 0.1) and np.any(effs_vals < -0.1):
                        failed_gates.append("contradictory_effect_directions")

                    # DerSimonian-Laird random-effects meta-analysis
                    if len(eff_pairs) >= 2:
                        vi = np.asarray([1.0 / max(4, x[1] - 3) for x in eff_pairs], dtype=float)
                        wi = 1.0 / vi
                        mu_fe = float(np.sum(wi * effs_vals) / np.sum(wi))
                        Q = float(np.sum(wi * (effs_vals - mu_fe) ** 2))
                        df_q = len(eff_pairs) - 1
                        C = float(np.sum(wi) - np.sum(wi**2) / np.sum(wi))
                        tau2 = max(0.0, (Q - df_q) / max(1e-12, C))
                        wi_re = 1.0 / (vi + tau2)
                        mu_re = float(np.sum(wi_re * effs_vals) / np.sum(wi_re))
                        se_re = float(np.sqrt(1.0 / np.sum(wi_re)))
                        i2 = max(0.0, (Q - df_q) / Q) if Q > 0 else 0.0
                        metrics["effect_size"] = round(mu_re, 4)
                        meta_analysis.update(
                            {
                                "study_effect_sizes": [round(float(x), 4) for x in effs_vals],
                                "study_sample_counts": [x[1] for x in eff_pairs],
                                "random_effects_mean": round(mu_re, 4),
                                "random_effects_se": round(se_re, 4),
                                "random_effects_ci_lower": round(mu_re - 1.96 * se_re, 4),
                                "random_effects_ci_upper": round(mu_re + 1.96 * se_re, 4),
                                "heterogeneity_i2": round(i2, 4),
                            }
                        )
                    else:
                        metrics["effect_size"] = round(float(effs_vals[0]), 4)

                if raw_pvals:
                    clipped = [min(1.0, max(1e-12, pv)) for pv in raw_pvals]
                    if len(clipped) == 1:
                        metrics["p_value"] = round(clipped[0], 6)
                    else:
                        # Check potential positive dependence if multiple evidences share the same source_id
                        src_list = [e.source_id or e.dataset_id for e in raw_study_evidences]
                        unique_sources = len(set(src_list))
                        dep_detected = unique_sources < len(src_list)
                        method = "stouffer" if p_value_aggregation == "stouffer" else "fisher"
                        stouffer_weights = [np.sqrt(max(1, e.sample_count)) for e in raw_study_evidences]
                        _, fisher_p = stats.combine_pvalues(clipped, method="fisher")
                        _, stouffer_p = stats.combine_pvalues(clipped, method="stouffer", weights=stouffer_weights)
                        combined_p = float(stouffer_p if method == "stouffer" else fisher_p)
                        if dep_detected:
                            # Inflate variance penalty proportionally for repeated-source dependence (effective independent studies N_eff)
                            dep_factor = len(src_list) / max(1, unique_sources)
                            combined_p = min(1.0, combined_p * dep_factor)
                        metrics["combined_p_value"] = round(combined_p, 6)
                        metrics["p_value"] = round(combined_p, 6)
                        meta_analysis.update(
                            {
                                "study_raw_p_values": [round(pv, 6) for pv in raw_pvals],
                                "fisher_combined_p": round(float(fisher_p), 6),
                                "stouffer_combined_p": round(float(stouffer_p), 6),
                                "dependent_studies_detected": dep_detected,
                                "unique_study_sources": unique_sources,
                            }
                        )
                        consistent_cnt = sum(1 for pv in clipped if pv <= 0.1)
                        if consistent_cnt / len(clipped) < 0.5:
                            failed_gates.append("inconsistent_replication_evidence")

        # Multiple-testing / FDR adjustment with exact correction labeling
        raw_p = metrics.get("p_value")
        m_hyp = hypothesis_count or int(pattern.evidence.statistical_assessments.get("hypothesis_count", 1))
        correction_applied = correction_method
        correction_note: str | None = None
        if raw_p is not None:
            metrics["raw_p_value"] = raw_p
            if family_p_values:
                all_p = [float(pv) for pv in family_p_values] + [float(raw_p)]
                eff_m = max(len(all_p), m_hyp)
                if eff_m > len(all_p):
                    all_p = all_p + [1.0] * (eff_m - len(all_p))
                m_hyp = len(all_p)
                adj_p = (
                    bonferroni_adjust(all_p)[-len(all_p) + len(family_p_values)]
                    if correction_method == "bonferroni"
                    else benjamini_hochberg_adjust(all_p)[len(family_p_values)]
                )
            elif m_hyp > 1:
                disc_adj = pattern.evidence.statistical_assessments.get("adjusted_p_value")
                if correction_method == "benjamini_hochberg" and isinstance(disc_adj, (int, float)) and dataset is None:
                    adj_p = float(disc_adj)
                elif correction_method == "bonferroni":
                    adj_p = bonferroni_adjust([raw_p] * m_hyp)[0]
                else:
                    adj_p = min(1.0, raw_p * m_hyp)
                    correction_applied = "bonferroni_single_hypothesis_bound"
                    correction_note = (
                        "Benjamini-Hochberg requires sibling p-values (family_p_values or evaluate_batch); "
                        "applied conservative Bonferroni upper bound (m * p)."
                    )
            else:
                adj_p = raw_p
            metrics["adjusted_p_value"] = round(adj_p, 8)
            metrics["hypothesis_count"] = float(m_hyp)
        else:
            adj_p = None

        # Check discovery-stage FDR rejection if pattern was flagged fdr_accepted=False
        if pattern.evidence.statistical_assessments.get("fdr_accepted") is False:
            failed_gates.append("discovery_fdr_rejected")

        sample_count = int(metrics.get("sample_count", pattern.evidence.sample_count))
        effect_size = metrics.get("effect_size")

        # Gate 1: Sample size
        if sample_count >= policy["min_samples"]:
            passed_gates.append("min_sample_size")
        else:
            failed_gates.append(f"min_sample_size<{policy['min_samples']}")

        # Gate 2: Statistical significance using ADJUSTED p-value
        if adj_p is not None:
            if adj_p <= policy["max_p"]:
                passed_gates.append("statistical_significance_fdr")
            else:
                failed_gates.append(f"adjusted_p_value>{policy['max_p']}")

        # Gate 3: Effect size
        if effect_size is not None:
            if abs(effect_size) >= policy["min_effect"]:
                passed_gates.append("effect_size")
            else:
                failed_gates.append(f"effect_size<{policy['min_effect']}")

        # Gate 4: Contradiction / Negative evidence check
        neg_cnt = pattern.evidence.negative_count + sum(
            1 for e in evidences if e.polarity == EvidencePolarity.NEGATIVE
        )
        contra_cnt = pattern.evidence.contradictory_count + sum(
            1 for e in evidences if e.polarity == EvidencePolarity.CONTRADICTORY
        )
        pos_cnt = max(
            1,
            pattern.evidence.positive_count
            + sum(1 for e in evidences if e.polarity == EvidencePolarity.POSITIVE),
        )
        if (neg_cnt + contra_cnt) / max(1, pos_cnt + neg_cnt + contra_cnt) > 0.4:
            failed_gates.append("high_negative_or_contradictory_ratio")
        else:
            passed_gates.append("contradiction_ratio_ok")

        # Gate 5: Replication policy evaluated cleanly via centralized evaluate_replication_policy() above
        metrics["unique_datasets"] = float(len(unique_datasets))
        metrics["unique_hashes"] = float(len(unique_hashes))

        is_eligible = (
            len(failed_gates) == 0
            and leakage_checks["no_excessive_duplicates"]
            and leakage_checks["no_high_sample_overlap"]
            and leakage_checks["temporal_order_respected"]
            and leakage_checks["causation_not_assumed"]
        )

        conf = self._compute_confidence_dimensions(
            pattern=pattern,
            metrics=metrics,
            evidences=evidences,
            unique_datasets=len(unique_datasets),
            is_eligible=is_eligible,
        )

        # Conservative lifecycle promotion: requires INDEPENDENCE_VERIFIED (self-declared stays PRELIMINARY!)
        pattern.lifecycle.evaluation_state = EvaluationState.EVALUATED
        pattern.confidence = conf
        hash_ok = len(unique_hashes) >= 2 if unique_hashes else len(unique_datasets) >= 2
        if (
            is_eligible
            and replication_status == "INDEPENDENCE_VERIFIED"
            and len(unique_datasets) >= 2
            and hash_ok
            and leakage_checks["verified_independence_policy"]
            and leakage_checks["no_same_dataset_only"]
            and leakage_checks["no_duplicate_dataset_hash"]
            and leakage_checks["no_high_sample_overlap"]
        ):
            pattern.lifecycle.verification_state = VerificationState.VERIFIED
            pattern.evidence.independent_replications = max(
                pattern.evidence.independent_replications,
                max(1, len(unique_datasets) - 1),
            )
        elif is_eligible:
            pattern.lifecycle.verification_state = VerificationState.PRELIMINARY
        elif contra_cnt > 0:
            pattern.lifecycle.verification_state = VerificationState.CONTESTED
        else:
            pattern.lifecycle.verification_state = VerificationState.UNVERIFIED

        ds_id_out = dataset.dataset_id if dataset else (replication.dataset_id if replication else "aggregated_evidence")
        ds_hash_out = dataset.dataset_hash if dataset else (replication.dataset_hash if replication else "")

        return EvaluationRecord(
            pattern_id=pattern.pattern_id,
            pattern_version=pattern.version,
            dataset_id=ds_id_out,
            dataset_hash=ds_hash_out,
            is_eligible=is_eligible,
            passed_gates=passed_gates,
            failed_gates=failed_gates,
            metrics=metrics,
            leakage_checks=leakage_checks,
            confidence_dimensions=conf,
            overlap_status=overlap_status,
            fingerprint_method=fp_method,
            fingerprint_key_id=fp_key_id,
            fingerprint_key_scope=fp_key_scope,
            fingerprint_coverage=fp_coverage,
            replication_status=replication_status,
            trust_tier=trust_tier,
            meta_analysis=meta_analysis,
            reproducibility_config={
                "seed": seed,
                "n_bootstrap": n_bootstrap,
                "n_permutations": n_permutations,
                "requested_correction": correction_method,
                "correction_applied": correction_applied,
                "correction_note": correction_note,
                "p_value_aggregation": p_value_aggregation,
                "alpha": alpha,
                "source_id": source_id or (dataset.source_id if dataset else ""),
                "cohort_id": cohort_id,
                "collection_period": collection_period,
                "independence_method": independence_method,
                "independence_justification": independence_justification,
                "overlap_detail": rep_pol["overlap_detail"],
                "trust_tier": trust_tier.value,
                "attestation_detail": rep_pol["attestation_detail"],
            },
        )

    def evaluate_batch(
        self,
        patterns: list[PatternDefinition],
        *,
        dataset: DatasetBundle | None = None,
        replication: ReplicationEvidence | None = None,
        is_independent_replication: bool | None = None,
        shared_sample_overlap_ratio: float | None = None,
        source_id: str = "",
        cohort_id: str = "",
        collection_period: str = "",
        independence_method: str = "none",
        independence_justification: str = "",
        group_column: str | None = None,
        correction_method: str = "benjamini_hochberg",
        p_value_aggregation: str = "fisher",
        alpha: float = 0.05,
        seed: int = 42,
        n_bootstrap: int = 200,
        n_permutations: int = 200,
    ) -> list[EvaluationRecord]:
        """Evaluate multiple candidate patterns jointly and enforce family-wise BH/Bonferroni FDR gating."""
        if not patterns:
            return []
        precomputed: list[dict[str, float] | None] = []
        raw_pvals: list[float] = []
        if dataset is not None:
            for idx, pat in enumerate(patterns):
                ev_m = self._evaluate_on_dataset(
                    pat,
                    dataset,
                    np.random.default_rng(seed + idx),
                    n_bootstrap,
                    n_permutations,
                    group_column=group_column,
                )
                precomputed.append(ev_m)
                raw_pvals.append(float(ev_m.get("p_value", 1.0)))
        else:
            for pat in patterns:
                precomputed.append(None)
                p0 = pat.evidence.statistical_assessments.get("raw_p_value") or pat.evidence.statistical_assessments.get(
                    "p_value", 1.0
                )
                raw_pvals.append(float(p0))

        records: list[EvaluationRecord] = []
        for idx, pat in enumerate(patterns):
            siblings = [rp for j, rp in enumerate(raw_pvals) if j != idx]
            rec = self.evaluate(
                pat,
                dataset=dataset,
                replication=replication,
                is_independent_replication=is_independent_replication,
                shared_sample_overlap_ratio=shared_sample_overlap_ratio,
                source_id=source_id,
                cohort_id=cohort_id,
                collection_period=collection_period,
                independence_method=independence_method,
                independence_justification=independence_justification,
                group_column=group_column,
                correction_method=correction_method,
                family_p_values=siblings,
                p_value_aggregation=p_value_aggregation,
                alpha=alpha,
                seed=seed + idx,
                n_bootstrap=n_bootstrap,
                n_permutations=n_permutations,
                _precomputed_eval_metrics=precomputed[idx],
            )
            records.append(rec)
        return records

    def _evaluate_on_dataset(
        self,
        pattern: PatternDefinition,
        dataset: DatasetBundle,
        rng: np.random.Generator,
        n_bootstrap: int,
        n_permutations: int,
        *,
        group_column: str | None = None,
    ) -> dict[str, float]:
        metrics: dict[str, float] = {"sample_count": float(dataset.quality.sample_count)}

        # Tabular / statistical association validation (respecting Pearson vs Spearman discovery metric + optional group clustering)
        if isinstance(dataset.data, pd.DataFrame) and len(pattern.structure.attributes) >= 2:
            c1, c2 = pattern.structure.attributes[0], pattern.structure.attributes[1]
            if c1 in dataset.data.columns and c2 in dataset.data.columns:
                x = dataset.data[c1].to_numpy(dtype=float)
                y = dataset.data[c2].to_numpy(dtype=float)
                use_spearman = (pattern.representations.symbolic or {}).get("metric") == "spearman"
                corr_fn = stats.spearmanr if use_spearman else stats.pearsonr
                if len(x) >= 5 and np.std(x) > 0 and np.std(y) > 0:
                    obs_r = float(corr_fn(x, y)[0])
                    boot_rs: list[float] = []
                    n = len(x)

                    if group_column and group_column in dataset.data.columns:
                        groups = dataset.data[group_column].to_numpy()
                        uniq_g = np.unique(groups)
                        g_indices = [np.where(groups == g)[0] for g in uniq_g]
                        for _ in range(n_bootstrap):
                            sampled_g = rng.integers(0, len(g_indices), size=len(g_indices))
                            idx = np.concatenate([g_indices[gi] for gi in sampled_g])
                            bx, by = x[idx], y[idx]
                            if np.std(bx) > 0 and np.std(by) > 0:
                                boot_rs.append(float(corr_fn(bx, by)[0]))
                    else:
                        for _ in range(n_bootstrap):
                            idx = rng.integers(0, n, size=n)
                            bx, by = x[idx], y[idx]
                            if np.std(bx) > 0 and np.std(by) > 0:
                                boot_rs.append(float(corr_fn(bx, by)[0]))

                    if boot_rs:
                        metrics["ci_lower"] = round(float(np.percentile(boot_rs, 2.5)), 4)
                        metrics["ci_upper"] = round(float(np.percentile(boot_rs, 97.5)), 4)

                    exceed = 0
                    for _ in range(n_permutations):
                        py = rng.permutation(y)
                        pr = float(corr_fn(x, py)[0])
                        if abs(pr) >= abs(obs_r):
                            exceed += 1
                    p_perm = (exceed + 1) / (n_permutations + 1)
                    metrics["effect_size"] = round(abs(obs_r), 4)
                    metrics["p_value"] = round(p_perm, 6)
                    metrics["predictive_performance"] = round(obs_r**2, 4)

                    noisy_x = x + rng.normal(0, 0.05 * max(1e-6, float(np.std(x))), size=n)
                    pert_r = float(corr_fn(noisy_x, y)[0])
                    metrics["sensitivity_stability"] = round(max(0.0, 1.0 - abs(obs_r - pert_r)), 4)

                    if not use_spearman:
                        slope, intercept = np.polyfit(x, y, 1)
                        preds = slope * x + intercept
                        resid_std = max(1e-6, float(np.std(y - preds)))
                        z_resids = np.abs(y - preds) / resid_std
                        coverage_95 = float(np.mean(z_resids <= 1.96))
                        metrics["calibration_score"] = round(max(0.0, 1.0 - abs(0.95 - coverage_95)), 4)

        # Temporal motif validation on independent time series (non-overlapping moving-block bootstrap + block permutation)
        elif isinstance(dataset.data, np.ndarray) and pattern.representations.temporal:
            shape = pattern.representations.temporal.get("shape_vector")
            if isinstance(shape, list) and len(shape) >= 4:
                w = len(shape)
                arr = dataset.data[:, 0] if dataset.data.ndim > 1 else dataset.data
                if len(arr) >= w:
                    ref = np.asarray(shape, dtype=float)
                    # Non-overlapping windows protect against autocorrelation overlap leakage
                    non_overlap_dists = []
                    for i in range(0, len(arr) - w + 1, w):
                        win = arr[i : i + w]
                        std = float(np.std(win))
                        zwin = (win - float(np.mean(win))) / std if std > 1e-8 else np.zeros_like(win)
                        non_overlap_dists.append(float(np.linalg.norm(zwin - ref)))
                    if non_overlap_dists:
                        min_d = min(non_overlap_dists)
                        sim = 1.0 / (1.0 + min_d)
                        # Moving-block bootstrap CI over non-overlapping block scores
                        b_arr = np.asarray([1.0 / (1.0 + d) for d in non_overlap_dists], dtype=float)
                        if len(b_arr) >= 2:
                            boot_sims = [
                                float(np.max(b_arr[rng.integers(0, len(b_arr), size=len(b_arr))]))
                                for _ in range(min(n_bootstrap, 100))
                            ]
                            metrics["ci_lower"] = round(float(np.percentile(boot_sims, 2.5)), 4)
                            metrics["ci_upper"] = round(float(np.percentile(boot_sims, 97.5)), 4)

                        # Dependence-preserving block-permutation null (permutes blocks of length w//2)
                        half_w = max(2, w // 2)
                        sub_blocks = [arr[i : i + half_w] for i in range(0, len(arr) - half_w + 1, half_w)]
                        exceed = 0
                        n_perm = min(n_permutations, 100)
                        if len(sub_blocks) >= 4:
                            for _ in range(n_perm):
                                perm_series = np.concatenate([sub_blocks[k] for k in rng.permutation(len(sub_blocks))])
                                p_dists = []
                                for i in range(0, len(perm_series) - w + 1, w):
                                    win = perm_series[i : i + w]
                                    std = float(np.std(win))
                                    zw = (win - float(np.mean(win))) / std if std > 1e-8 else np.zeros_like(win)
                                    p_dists.append(float(np.linalg.norm(zw - ref)))
                                if p_dists and min(p_dists) <= min_d:
                                    exceed += 1
                            p_val = (exceed + 1) / (n_perm + 1)
                        else:
                            p_val = 1.0
                        metrics["effect_size"] = round(sim, 4)
                        metrics["min_distance"] = round(min_d, 4)
                        metrics["p_value"] = round(float(p_val), 6)

        # Sequential validation (exact binomial test against sequence length null)
        elif isinstance(dataset.data, list) and pattern.structure.sequences:
            target_seq = pattern.structure.sequences[0]
            k = len(target_seq)
            hits = 0
            vocab = {tok for seq in dataset.data if isinstance(seq, list) for tok in seq}
            for seq in dataset.data:
                if isinstance(seq, list):
                    for i in range(len(seq) - k + 1):
                        if seq[i : i + k] == target_seq:
                            hits += 1
                            break
            n_total = max(1, len(dataset.data))
            support = hits / n_total
            null_p = min(0.5, 1.0 / max(2, len(vocab) ** max(1, k - 1)))
            btest = stats.binomtest(hits, n_total, p=null_p, alternative="greater")
            metrics["effect_size"] = round(support, 4)
            metrics["positive_matches"] = float(hits)
            metrics["p_value"] = round(float(btest.pvalue), 6)

        # Graph validation (triangle density / transitivity check)
        elif hasattr(dataset.data, "number_of_nodes") and pattern.pattern_family == PatternFamily.STRUCTURAL:
            import networkx as nx

            g = dataset.data
            undir = g.to_undirected() if g.is_directed() else g
            trans = float(nx.transitivity(undir)) if undir.number_of_nodes() >= 3 else 0.0
            metrics["effect_size"] = round(trans, 4)
            metrics["p_value"] = 0.01 if trans > 0.1 else 0.5

        # Text / semantic validation
        elif isinstance(dataset.data, list) and dataset.data and isinstance(dataset.data[0], str):
            terms = set(pattern.structure.entities)
            if terms:
                hits = sum(1 for doc in dataset.data if all(t in doc.lower() for t in terms))
                rate = hits / len(dataset.data)
                metrics["effect_size"] = round(rate, 4)
                metrics["p_value"] = round(
                    float(stats.binomtest(hits, len(dataset.data), p=0.1, alternative="greater").pvalue), 6
                )

        # Software AST validation
        elif isinstance(dataset.data, dict) and "asts" in dataset.data:
            from veripattern.matching.scanner import OccurrenceScanner

            occs = OccurrenceScanner().find_occurrences(pattern, dataset)
            metrics["positive_matches"] = float(len(occs))
            metrics["effect_size"] = 1.0 if occs else 0.0
            metrics["p_value"] = 0.05 if occs else 1.0

        return metrics

    def recalibrate(self, pattern: PatternDefinition, evaluations: list[EvaluationRecord]) -> ConfidenceDimensions:
        """Recalibrate pattern confidence dimensions across multiple independent EvaluationRecords."""
        if not evaluations:
            return pattern.confidence
        effs = [e.metrics["effect_size"] for e in evaluations if "effect_size" in e.metrics]
        pvals = [
            e.metrics.get("adjusted_p_value", e.metrics["p_value"])
            for e in evaluations
            if ("adjusted_p_value" in e.metrics or "p_value" in e.metrics)
        ]
        cals = [
            e.confidence_dimensions.calibration
            for e in evaluations
            if e.confidence_dimensions.calibration is not None
        ]

        conf = pattern.confidence.model_copy(deep=True)
        if pvals:
            conf.statistical_confidence = round(max(0.0, min(1.0, 1.0 - float(np.median(pvals)))), 4)
        if effs:
            conf.uncertainty = round(max(0.0, min(1.0, 1.0 - float(np.mean(effs)))), 4)
        if cals:
            conf.calibration = round(float(np.mean(cals)), 4)
        conf.calculation_notes["recalibration"] = f"Recalibrated over {len(evaluations)} evaluation records."
        pattern.confidence = conf
        pattern.lifecycle.evaluation_state = EvaluationState.RECALIBRATED
        return conf

    @staticmethod
    def _compute_confidence_dimensions(
        *,
        pattern: PatternDefinition,
        metrics: dict[str, float],
        evidences: list[EvidenceBundle],
        unique_datasets: int,
        is_eligible: bool,
    ) -> ConfidenceDimensions:
        notes: dict[str, str] = {}
        p_val = metrics.get("adjusted_p_value", metrics.get("p_value"))
        eff = metrics.get("effect_size")
        n = metrics.get("sample_count", float(pattern.evidence.sample_count))

        stat_conf: float | None = None
        if p_val is not None:
            stat_conf = round(max(0.0, min(1.0, 1.0 - p_val)), 4)
            notes["statistical_confidence"] = f"1 - adjusted_p_value (adj_p={p_val})"

        rep_strength = round(min(1.0, unique_datasets / 3.0), 4)
        notes["replication_strength"] = f"min(1.0, {unique_datasets} unique datasets / 3)"

        sample_cov = round(min(1.0, n / 100.0), 4) if n > 0 else None
        if sample_cov is not None:
            notes["sample_coverage"] = f"min(1.0, {int(n)} samples / 100)"

        uncertainty = round(max(0.0, min(1.0, 1.0 - (eff if eff is not None else 0.0))), 4)
        notes["uncertainty"] = "1 - |effect_size|"

        prov_q = 1.0 if pattern.evidence.dataset_refs and pattern.algorithm_id != "manual" else 0.5
        notes["provenance_quality"] = "Based on dataset_refs and algorithm_id presence"

        return ConfidenceDimensions(
            discovery_confidence=pattern.outcomes.confidence,
            statistical_confidence=stat_conf,
            replication_strength=rep_strength,
            sample_coverage=sample_cov,
            context_coverage=round(min(1.0, len(pattern.context.applicability_conditions) / 3.0), 4)
            if pattern.context.applicability_conditions
            else None,
            temporal_stability=metrics.get("sensitivity_stability"),
            dataset_diversity=rep_strength,
            predictive_performance=metrics.get("predictive_performance"),
            calibration=metrics.get("calibration_score"),
            transferability=None,
            uncertainty=uncertainty,
            provenance_quality=prov_q,
            calculation_notes=notes,
        )
