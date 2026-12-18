"""Statistical & clustering discovery over tabular and numerical data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from veripattern.core.models import (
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
from veripattern.discovery.base import DiscoveryAlgorithm, DiscoveryCandidate
from veripattern.ingestion.engine import DatasetBundle
from veripattern.validation.engine import benjamini_hochberg_adjust, bonferroni_adjust


class StatisticalDiscoveryAlgorithm(DiscoveryAlgorithm):
    """Discovers statistical correlations, cluster regimes, and multivariate anomalies."""

    algorithm_id = "veripattern.statistical.v1"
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
        correction = str(kwargs.get("correction_method", "benjamini_hochberg"))
        assoc_metric = str(kwargs.get("association_metric", "both"))
        include_unadjusted = bool(kwargs.get("include_unadjusted", False))
        seed = int(kwargs.get("seed", 42))
        candidates: list[DiscoveryCandidate] = []
        det = self.metadata()

        # 1. Vectorized pairwise correlation & monotonic dependence discovery WITH mandatory multiple-testing correction
        valid_cols = [c for c in num_cols if np.std(df[c].to_numpy(dtype=float)) > 0]
        pair_results: list[dict[str, Any]] = []
        hyp_pvals: list[float] = []
        if len(valid_cols) >= 2:
            mat = df[valid_cols].to_numpy(dtype=float)
            n_obs = len(mat)
            dof = max(1, n_obs - 2)
            # Vectorized Pearson matrix + two-sided t p-value
            pear_mat = np.corrcoef(mat, rowvar=False) if assoc_metric in ("pearson", "both") else None
            if assoc_metric in ("spearman", "both"):
                ranked = stats.rankdata(mat, axis=0)
                spear_mat = np.corrcoef(ranked, rowvar=False)
            else:
                spear_mat = None

            def _corr_pval(r_val: float) -> float:
                r_c = float(np.clip(r_val, -0.999999999, 0.999999999))
                if abs(r_c) >= 1.0 - 1e-12:
                    return 0.0
                t_stat = abs(r_c) * np.sqrt(dof / max(1e-15, 1.0 - r_c * r_c))
                return float(2.0 * stats.t.sf(t_stat, df=dof))

            for i in range(len(valid_cols)):
                for j in range(i + 1, len(valid_cols)):
                    c1, c2 = str(valid_cols[i]), str(valid_cols[j])
                    if assoc_metric == "pearson" and pear_mat is not None:
                        r = float(pear_mat[i, j])
                        p_val = _corr_pval(r)
                        hyp_idx = len(hyp_pvals)
                        hyp_pvals.append(p_val)
                        pair_results.append(
                            {"c1": c1, "c2": c2, "r": r, "rho": r, "best_r": r, "raw_p": p_val, "metric": "pearson", "hyp_idx": hyp_idx}
                        )
                    elif assoc_metric == "spearman" and spear_mat is not None:
                        rho = float(spear_mat[i, j])
                        sp_p = _corr_pval(rho)
                        hyp_idx = len(hyp_pvals)
                        hyp_pvals.append(sp_p)
                        pair_results.append(
                            {"c1": c1, "c2": c2, "r": rho, "rho": rho, "best_r": rho, "raw_p": sp_p, "metric": "spearman", "hyp_idx": hyp_idx}
                        )
                    elif pear_mat is not None and spear_mat is not None:
                        r = float(pear_mat[i, j])
                        p_val = _corr_pval(r)
                        rho = float(spear_mat[i, j])
                        sp_p = _corr_pval(rho)
                        idx_p = len(hyp_pvals)
                        hyp_pvals.append(p_val)
                        idx_s = len(hyp_pvals)
                        hyp_pvals.append(sp_p)
                        pair_results.append(
                            {
                                "c1": c1,
                                "c2": c2,
                                "r": r,
                                "rho": rho,
                                "p_pearson": p_val,
                                "p_spearman": sp_p,
                                "idx_p": idx_p,
                                "idx_s": idx_s,
                            }
                        )

        if pair_results:
            m_hyp = len(hyp_pvals)
            adj_all = (
                bonferroni_adjust(hyp_pvals)
                if correction == "bonferroni"
                else benjamini_hochberg_adjust(hyp_pvals)
            )
            for pr in pair_results:
                if "hyp_idx" in pr:
                    adj_p = adj_all[pr["hyp_idx"]]
                    raw_p = pr["raw_p"]
                    best_r = pr["best_r"]
                    metric = pr["metric"]
                else:
                    adj_p_pear = adj_all[pr["idx_p"]]
                    adj_p_spear = adj_all[pr["idx_s"]]
                    use_pear = abs(pr["r"]) >= abs(pr["rho"])
                    adj_p = adj_p_pear if use_pear else adj_p_spear
                    raw_p = pr["p_pearson"] if use_pear else pr["p_spearman"]
                    best_r = pr["r"] if use_pear else pr["rho"]
                    metric = "pearson" if use_pear else "spearman"
                pr["best_r"] = best_r
                pr["raw_p"] = raw_p
                pr["metric"] = metric

                fdr_accepted = adj_p <= p_thresh
                if abs(best_r) >= corr_thresh and (fdr_accepted or (include_unadjusted and raw_p <= p_thresh)):
                    c1, c2 = pr["c1"], pr["c2"]
                    pat_id = new_pattern_id("VP-STAT")
                    direction = "positive" if best_r > 0 else "negative"
                    pattern = PatternDefinition(
                        pattern_id=pat_id,
                        name=f"{direction.title()} association: {c1} <-> {c2}",
                        description=(
                            f"Statistical {direction} {pr['metric']} association between '{c1}' and '{c2}' "
                            f"(r={best_r:.3f}, raw_p={pr['raw_p']:.2e}, adj_p={adj_p:.2e}, m={m_hyp})."
                        ),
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
                            symbolic={"type": "correlation", "metric": pr["metric"], "features": [c1, c2], "direction": direction},
                            numerical_features={
                                "pearson_r": pr["r"],
                                "spearman_rho": pr["rho"],
                                "raw_p_value": pr["raw_p"],
                                "adjusted_p_value": adj_p,
                                "p_value": adj_p,
                            },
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
                    pattern.evidence.statistical_assessments = {
                        "raw_p_value": pr["raw_p"],
                        "adjusted_p_value": adj_p,
                        "correction_method": correction,
                        "hypothesis_count": m_hyp,
                        "fdr_accepted": fdr_accepted,
                    }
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
                        p_value=adj_p,
                        raw_p_value=pr["raw_p"],
                        adjusted_p_value=adj_p,
                        correction_method=correction,
                        hypothesis_count=m_hyp,
                        fdr_accepted=fdr_accepted,
                        methodology=f"{pr['metric']}_{correction}",
                    )
                    candidates.append(
                        DiscoveryCandidate(pattern=pattern, occurrences=[occ], initial_evidence=evi, detector=det)
                    )

        # 2. Regime / Cluster discovery via KMeans on standardized features
        if len(df) >= 20 and len(num_cols) >= 2:
            X = df[num_cols].to_numpy(dtype=float)
            if len(X) > 2000:
                idx_km = np.linspace(0, len(X) - 1, num=2000, dtype=int)
                X_km = X[idx_km]
            else:
                X_km = X
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X_km)
            k = min(int(kwargs.get("n_clusters", self.parameters["n_clusters"])), max(2, len(X_km) // 10))
            km = KMeans(n_clusters=k, n_init=5, random_state=seed)
            labels = km.fit_predict(Xs)
            for cluster_idx in range(k):
                mask = labels == cluster_idx
                cnt = int(mask.sum())
                if cnt < 5:
                    continue
                centroid = X_km[mask].mean(axis=0)
                pat_id = new_pattern_id("VP-CLST")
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
            X_iso = X[np.linspace(0, len(X) - 1, num=2000, dtype=int)] if len(X) > 2000 else X
            iso = IsolationForest(
                n_estimators=50,
                contamination=float(kwargs.get("contamination", self.parameters["contamination"])),
                random_state=seed,
            )
            preds = iso.fit_predict(X_iso)
            anomaly_idx = np.where(preds == -1)[0]
            if len(anomaly_idx) >= 2:
                pat_id = new_pattern_id("VP-ANOM")
                anom_mean = X_iso[anomaly_idx].mean(axis=0)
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
