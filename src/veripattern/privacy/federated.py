"""Federated privacy-preserving pattern aggregation across organizations."""

from __future__ import annotations

from pydantic import BaseModel

from veripattern.core.models import PatternDefinition
from veripattern.privacy.dp import PrivacyBudget, laplace_count


class FederatedNodeContribution(BaseModel):
    """Privacy-preserving summary submitted by one organization without raw data."""

    node_id: str
    pattern_fingerprint: str
    noisy_sample_count: float
    noisy_positive_count: float
    epsilon_spent: float
    domain: str


class FederatedAggregationResult(BaseModel):
    """Aggregated cross-organization evidence with DP accounting."""

    pattern_fingerprint: str
    participating_nodes: int
    total_noisy_samples: float
    total_noisy_positives: float
    estimated_support_rate: float
    total_epsilon_spent: float
    privacy_warning: str = (
        "Differential privacy applies to aggregate counts; structural signatures must still be reviewed for uniqueness leakage."
    )


class FederatedPatternCoordinator:
    """Coordinates privacy-preserving cross-organization pattern evidence aggregation."""

    def prepare_node_contribution(
        self,
        node_id: str,
        pattern: PatternDefinition,
        *,
        sample_count: int,
        positive_count: int,
        epsilon: float,
        budget: PrivacyBudget,
        seed: int | None = None,
    ) -> FederatedNodeContribution:
        budget.consume(epsilon)
        half_eps = epsilon / 2.0
        n_samp = laplace_count(sample_count, epsilon=half_eps, seed=seed)
        n_pos = laplace_count(positive_count, epsilon=half_eps, seed=None if seed is None else seed + 1)
        fp = (pattern.dna_snapshot or {}).get("structural", {}).get("fingerprint", pattern.pattern_type)
        return FederatedNodeContribution(
            node_id=node_id,
            pattern_fingerprint=str(fp),
            noisy_sample_count=n_samp,
            noisy_positive_count=min(n_samp, n_pos),
            epsilon_spent=epsilon,
            domain=pattern.context.domain,
        )

    def aggregate(self, contributions: list[FederatedNodeContribution]) -> FederatedAggregationResult:
        if not contributions:
            raise ValueError("No federated contributions provided.")
        tot_s = sum(c.noisy_sample_count for c in contributions)
        tot_p = sum(c.noisy_positive_count for c in contributions)
        rate = round(max(0.0, min(1.0, tot_p / max(1e-6, tot_s))), 4)
        return FederatedAggregationResult(
            pattern_fingerprint=contributions[0].pattern_fingerprint,
            participating_nodes=len({c.node_id for c in contributions}),
            total_noisy_samples=round(tot_s, 2),
            total_noisy_positives=round(tot_p, 2),
            estimated_support_rate=rate,
            total_epsilon_spent=round(sum(c.epsilon_spent for c in contributions), 4),
        )
