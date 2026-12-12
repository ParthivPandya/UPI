"""Statistical & clustering discovery over tabular and numerical data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from upi.core.models import (
    ContextSpec,
    DiscoveryState,
    EvaluationState,
    EvidenceBundle,
    EvidencePolarity,
    LifecycleSpec,
    Modality,
    OutcomeSpec,
    PatternDefinition,
    PatternFamily,
    PatternOccurrence,
    RepresentationBundle,
    StructureSpec,
    VerificationState,
    new_pattern_id,
)
from upi.discovery.base import DiscoveryAlgorithm, DiscoveryCandidate
from upi.ingestion.engine import DatasetBundle


class StatisticalDiscoveryAlgorithm(DiscoveryAlgorithm):
    """Discovers statistical correlations, cluster regimes, and multivariate anomalies."""

    algorithm_id = "upi.statistical.v1"
    algorithm_version = "1.0.0"
    supported_modalities = (Modality.TABULAR, Modality.NUMERICAL)
    input_requirements = {"min_rows": 15, "min_numeric_columns": 1}
    parameters = {"corr_threshold": 0.65, "p_threshold": 0.01, "n_clusters": 3, "contamination": 0.05}
    complexity = "O(n * d^2)"
    license = "Apache-2.0"
    known_limitations = [
        "Pearson correlation detects linear associations only (Spearman added for monotonic).",
        "Correlation does not imply causation; is_causal_claim is always False.",
    ]

    def discover(self, dataset: DatasetBundle, **kwargs: Any) -> list[DiscoveryCandidate]:
        if not isinstance(dataset.data, pd.DataFrame):
            return []
        df: pd.DataFrame = dataset.data
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        if len(df) < 10 or not num_cols:
            return []

        corr_thresh = float(kwargs.get("corr_threshold", self.parameters["corr_threshold"]))
        p_thresh = float(kwargs.get("p_threshold", self.parameters["p_threshold"]))
        seed = int(kwargs.get("seed", 42))
        candidates: list[DiscoveryCandidate] = []
        det = self.metadata()

        # 1. Pairwise correlation & monotonic dependence discovery
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                col1, col2 = num_cols[i], num_cols[j]
                c1, c2 = str(col1), str(col2)
                x = df[col1].to_numpy(dtype=float)
                y = df[col2].to_numpy(dtype=float)
                if np.std(x) == 0 or np.std(y) == 0:
                    continue
                r, p_val = stats.pearsonr(x, y)
                rho, sp_p = stats.spearmanr(x, y)
                best_r = float(r) if abs(r) >= abs(rho) else float(rho)
                best_p = float(p_val) if abs(r) >= abs(rho) else float(sp_p)
                if abs(best_r) >= corr_thresh and best_p <= p_thresh:
                    pat_id = new_pattern_id("UPI-STAT")
                    direction = "positive" if best_r > 0 else "negative"
                    pattern = PatternDefinition(
                        pattern_id=pat_id,
                        name=f"{direction.title()} association: {c1} <-> {c2}",
                        description=f"Statistical {direction} association between '{c1}' and '{c2}' (r={best_r:.3f}, p={best_p:.2e}).",
                        pattern_family=PatternFamily.STATISTICAL,
                        pattern_type="bivariate_association",
                        algorithm_id=self.algorithm_id,
                        algorithm_version=self.algorithm_version,
                        structure=StructureSpec(
                            abstract_structure=f"corr({c1}, {c2}) = {best_r:.3f}",
                            attributes=[c1, c2],
                            relationships=[{"source": c1, "target": c2, "relation": f"{direction}_association"}],
                            constraints=[f"|r| >= {corr_thresh}"],
                        ),
                        context=ContextSpec(
                            domain=dataset.domain,
                            modality=dataset.modality,
                            applicability_conditions=[f"columns_present:{c1},{c2}"],
                            known_limitations=list(self.known_limitations),
                        ),
                        representations=RepresentationBundle(
                            symbolic={"type": "correlation", "features": [c1, c2], "direction": direction},
                            numerical_features={"pearson_r": float(r), "spearman_rho": float(rho), "p_value": best_p},
                            detector_id=det.detector_id,
                        ),
                        outcomes=OutcomeSpec(
                            observed_outcome=f"{direction}_covarying",
                            confidence=min(0.95, abs(best_r)),
                            uncertainty=round(1.0 - min(0.95, abs(best_r)), 4),
                            is_causal_claim=False,
                        ),
                        lifecycle=LifecycleSpec(
                            discovery_state=DiscoveryState.CANDIDATE,
                            evaluation_state=EvaluationState.UNEVALUATED,
                            verification_state=VerificationState.UNVERIFIED,
                        ),
                        tags=["statistical", "association", direction],
                    )
                    occ = PatternOccurrence(
                        pattern_id=pat_id,
                        dataset_id=dataset.dataset_id,
                        dataset_hash=dataset.dataset_hash,
                        location={"columns": [c1, c2], "n_rows": len(df)},
                        match_score=min(1.0, abs(best_r)),
                    )
                    evi = EvidenceBundle(
                        pattern_id=pat_id,
                        polarity=EvidencePolarity.POSITIVE,
                        dataset_id=dataset.dataset_id,
                        dataset_hash=dataset.dataset_hash,
                        split_name="discovery",
                        sample_count=len(df),
                        positive_matches=len(df),
                        effect_size=abs(best_r),
                        p_value=best_p,
                        methodology="pearson_spearman_test",
                    )
                    candidates.append(
                        DiscoveryCandidate(pattern=pattern, occurrences=[occ], initial_evidence=evi, detector=det)
                    )

        # 2. Regime / Cluster discovery via KMeans on standardized features
        if len(df) >= 20 and len(num_cols) >= 2:
            X = df[num_cols].to_numpy(dtype=float)
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            k = min(int(kwargs.get("n_clusters", self.parameters["n_clusters"])), max(2, len(df) // 10))
            km = KMeans(n_clusters=k, n_init=10, random_state=seed)
            labels = km.fit_predict(Xs)
            for cluster_idx in range(k):
                mask = labels == cluster_idx
                cnt = int(mask.sum())
                if cnt < 5:
                    continue
                centroid = X[mask].mean(axis=0)
                pat_id = new_pattern_id("UPI-CLST")
                feat_dict = {str(c): round(float(v), 4) for c, v in zip(num_cols, centroid)}
                pattern = PatternDefinition(
                    pattern_id=pat_id,
                    name=f"Statistical regime cluster #{cluster_idx}",
                    description=f"Dense multivariate regime covering {cnt}/{len(df)} observations.",
                    pattern_family=PatternFamily.STATISTICAL,
                    pattern_type="multivariate_regime",
                    algorithm_id=self.algorithm_id,
                    algorithm_version=self.algorithm_version,
                    structure=StructureSpec(
                        abstract_structure=f"kmeans_regime(k={k}, cluster={cluster_idx})",
                        attributes=[str(c) for c in num_cols],
                    ),
                    context=ContextSpec(
                        domain=dataset.domain,
                        modality=dataset.modality,
                        applicability_conditions=[f"features:{','.join(map(str, num_cols))}"],
                    ),
                    representations=RepresentationBundle(
                        numerical_features=feat_dict,
                        detector_id=det.detector_id,
                    ),
                    outcomes=OutcomeSpec(observed_outcome=f"regime_{cluster_idx}", is_causal_claim=False),
                    tags=["statistical", "cluster", "regime"],
                )
                occs = [
                    PatternOccurrence(
                        pattern_id=pat_id,
                        dataset_id=dataset.dataset_id,
                        dataset_hash=dataset.dataset_hash,
                        location={"row_index": int(idx)},
                        match_score=1.0,
                    )
                    for idx in np.where(mask)[0][:25]
                ]
                candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=occs, detector=det))

        # 3. Multivariate outlier/anomaly cluster discovery via IsolationForest
        if len(df) >= 25 and len(num_cols) >= 1:
            X = df[num_cols].to_numpy(dtype=float)
            iso = IsolationForest(
                contamination=float(kwargs.get("contamination", self.parameters["contamination"])),
                random_state=seed,
            )
            preds = iso.fit_predict(X)
            anomaly_idx = np.where(preds == -1)[0]
            if len(anomaly_idx) >= 2:
                pat_id = new_pattern_id("UPI-ANOM")
                anom_mean = X[anomaly_idx].mean(axis=0)
                pattern = PatternDefinition(
                    pattern_id=pat_id,
                    name=f"Multivariate anomaly signature ({len(anomaly_idx)} instances)",
                    description="Outlier regime identified by IsolationForest.",
                    pattern_family=PatternFamily.STATISTICAL,
                    pattern_type="multivariate_anomaly",
                    algorithm_id=self.algorithm_id,
                    algorithm_version=self.algorithm_version,
                    structure=StructureSpec(
                        abstract_structure="isolation_forest_anomaly",
                        attributes=[str(c) for c in num_cols],
                    ),
                    context=ContextSpec(domain=dataset.domain, modality=dataset.modality),
                    representations=RepresentationBundle(
                        numerical_features={str(c): round(float(v), 4) for c, v in zip(num_cols, anom_mean)},
                        detector_id=det.detector_id,
                    ),
                    tags=["statistical", "anomaly"],
                )
                occs = [
                    PatternOccurrence(
                        pattern_id=pat_id,
                        dataset_id=dataset.dataset_id,
                        dataset_hash=dataset.dataset_hash,
                        location={"row_index": int(i)},
                        match_score=0.9,
                    )
                    for i in anomaly_idx[:25]
                ]
                candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=occs, detector=det))

        return candidates
