"""Temporal pattern discovery: z-normalized motifs, discords, and change points."""

from __future__ import annotations

from typing import Any

import numpy as np

from veripattern.core.models import (
    ContextSpec,
    EvidenceBundle,
    EvidencePolarity,
    Modality,
    OutcomeSpec,
    PatternDefinition,
    PatternFamily,
    PatternOccurrence,
    RepresentationBundle,
    StructureSpec,
    new_pattern_id,
)
from veripattern.discovery.base import DiscoveryAlgorithm, DiscoveryCandidate
from veripattern.ingestion.engine import DatasetBundle


def _z_norm(v: np.ndarray) -> np.ndarray:
    std = float(np.std(v))
    if std < 1e-8:
        return np.zeros_like(v)
    return (v - float(np.mean(v))) / std


class TemporalDiscoveryAlgorithm(DiscoveryAlgorithm):
    """Discovers repeating time-series motifs, discords (anomalies), and mean/variance change points."""

    algorithm_id = "veripattern.temporal.v1"
    algorithm_version = "1.0.0"
    supported_modalities = (Modality.TIME_SERIES, Modality.SENSOR, Modality.AUDIO)
    input_requirements = {"min_length": 30}
    parameters = {"window_size": 16, "motif_dist_threshold": 2.0, "changepoint_z_threshold": 2.5}
    complexity = "O(n^2 * w)"
    license = "Apache-2.0"
    known_limitations = [
        "Fixed sliding window size; multi-scale motifs require running with multiple window_size values.",
        "Pure numpy matrix-profile style search; for >100k points use optional STUMPY adapter.",
    ]

    def discover(self, dataset: DatasetBundle, **kwargs: Any) -> list[DiscoveryCandidate]:
        arr = dataset.data
        if not isinstance(arr, np.ndarray) or len(arr) < 20:
            return []
        series = arr[:, 0] if arr.ndim > 1 else arr
        n = len(series)
        w = min(int(kwargs.get("window_size", self.parameters["window_size"])), max(5, n // 4))
        if n < 2 * w + 2:
            return []

        windows = np.array([_z_norm(series[i : i + w]) for i in range(n - w + 1)])
        m = len(windows)
        # Pairwise Euclidean distance with trivial-match exclusion zone (w // 2)
        excl = max(1, w // 2)
        dists = np.full((m, m), np.inf)
        for i in range(m):
            for j in range(i + excl, m):
                d = float(np.linalg.norm(windows[i] - windows[j]))
                dists[i, j] = d
                dists[j, i] = d

        nn_dists = np.min(dists, axis=1)
        det = self.metadata()
        candidates: list[DiscoveryCandidate] = []

        # 1. Top Motif (minimum nearest-neighbor distance)
        best_i = int(np.argmin(nn_dists))
        best_d = float(nn_dists[best_i])
        motif_thresh = float(kwargs.get("motif_dist_threshold", self.parameters["motif_dist_threshold"])) * np.sqrt(w / 16.0)
        if np.isfinite(best_d) and best_d <= motif_thresh:
            # Find all non-overlapping matches within threshold
            match_indices = [best_i]
            for idx in np.argsort(dists[best_i]):
                if dists[best_i, idx] > motif_thresh:
                    break
                if all(abs(int(idx) - prev) >= w for prev in match_indices):
                    match_indices.append(int(idx))

            pat_id = new_pattern_id("VP-TEMP")
            shape_vec = windows[best_i].tolist()
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name=f"Repeating temporal motif (w={w}, occurrences={len(match_indices)})",
                description=f"Z-normalized time-series motif of length {w} recurring {len(match_indices)} times.",
                pattern_family=PatternFamily.TEMPORAL,
                pattern_type="time_series_motif",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(
                    abstract_structure=f"temporal_motif(window={w})",
                    constraints=[f"z_norm_euclidean_dist <= {motif_thresh:.3f}"],
                ),
                context=ContextSpec(
                    domain=dataset.domain,
                    modality=dataset.modality,
                    applicability_conditions=[f"min_series_length:{w}"],
                    known_limitations=list(self.known_limitations),
                ),
                representations=RepresentationBundle(
                    temporal={"pattern_subtype": "motif", "window_size": w, "shape_vector": shape_vec},
                    numerical_features={"min_nn_dist": best_d, "match_count": float(len(match_indices))},
                    detector_id=det.detector_id,
                ),
                outcomes=OutcomeSpec(
                    observed_outcome="periodic_or_recurring_waveform",
                    confidence=round(max(0.1, min(0.95, 1.0 / (1.0 + best_d))), 4),
                    is_causal_claim=False,
                ),
                tags=["temporal", "motif"],
            )
            occs = [
                PatternOccurrence(
                    pattern_id=pat_id,
                    dataset_id=dataset.dataset_id,
                    dataset_hash=dataset.dataset_hash,
                    location={"start_index": idx, "end_index": idx + w},
                    match_score=round(max(0.0, min(1.0, 1.0 / (1.0 + float(dists[best_i, idx] if idx != best_i else 0.0)))), 4),
                )
                for idx in match_indices
            ]
            evi = EvidenceBundle(
                pattern_id=pat_id,
                polarity=EvidencePolarity.POSITIVE,
                dataset_id=dataset.dataset_id,
                dataset_hash=dataset.dataset_hash,
                split_name="discovery",
                sample_count=m,
                positive_matches=len(match_indices),
                effect_size=round(1.0 / (1.0 + best_d), 4),
                methodology="matrix_profile_motif_search",
            )
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=occs, initial_evidence=evi, detector=det))

        # 2. Top Discord (maximum nearest-neighbor distance)
        disc_i = int(np.argmax(nn_dists))
        disc_d = float(nn_dists[disc_i])
        med_d = float(np.median(nn_dists[np.isfinite(nn_dists)])) if np.any(np.isfinite(nn_dists)) else 0.0
        if np.isfinite(disc_d) and med_d > 0 and disc_d > 1.8 * med_d:
            pat_id = new_pattern_id("VP-DISC")
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name=f"Temporal discord anomaly at t={disc_i}",
                description=f"Anomalous subsequence of length {w} with NN distance {disc_d:.3f} vs median {med_d:.3f}.",
                pattern_family=PatternFamily.TEMPORAL,
                pattern_type="time_series_discord",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(abstract_structure=f"temporal_discord(window={w})"),
                context=ContextSpec(domain=dataset.domain, modality=dataset.modality),
                representations=RepresentationBundle(
                    temporal={"pattern_subtype": "discord", "window_size": w, "shape_vector": windows[disc_i].tolist()},
                    numerical_features={"nn_dist": disc_d, "median_nn_dist": med_d},
                    detector_id=det.detector_id,
                ),
                tags=["temporal", "discord", "anomaly"],
            )
            occ = PatternOccurrence(
                pattern_id=pat_id,
                dataset_id=dataset.dataset_id,
                dataset_hash=dataset.dataset_hash,
                location={"start_index": disc_i, "end_index": disc_i + w},
                match_score=1.0,
            )
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[occ], detector=det))

        # 3. Mean-shift change points
        z_thresh = float(kwargs.get("changepoint_z_threshold", self.parameters["changepoint_z_threshold"]))
        cp_indices: list[int] = []
        for idx in range(w, n - w):
            left = series[idx - w : idx]
            right = series[idx : idx + w]
            pooled_std = float(np.sqrt((np.var(left) + np.var(right)) / 2.0)) + 1e-8
            z = abs(float(np.mean(right) - np.mean(left))) / pooled_std
            if z >= z_thresh and (not cp_indices or idx - cp_indices[-1] >= w):
                cp_indices.append(idx)
        if cp_indices:
            pat_id = new_pattern_id("VP-CHPT")
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name=f"Temporal regime change points ({len(cp_indices)} detected)",
                description=f"Statistically significant mean-shift change points (|z| >= {z_thresh}).",
                pattern_family=PatternFamily.TEMPORAL,
                pattern_type="change_point",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(abstract_structure=f"mean_shift_changepoint(w={w})"),
                context=ContextSpec(domain=dataset.domain, modality=dataset.modality),
                representations=RepresentationBundle(
                    temporal={"pattern_subtype": "change_point", "window_size": w, "indices": cp_indices},
                    numerical_features={"count": float(len(cp_indices))},
                    detector_id=det.detector_id,
                ),
                tags=["temporal", "change_point"],
            )
            occs = [
                PatternOccurrence(
                    pattern_id=pat_id,
                    dataset_id=dataset.dataset_id,
                    dataset_hash=dataset.dataset_hash,
                    location={"index": i},
                    match_score=1.0,
                )
                for i in cp_indices
            ]
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=occs, detector=det))

        # 4. Dominant Periodicity (FFT) discovery
        centered = series - float(np.mean(series))
        if np.std(centered) > 1e-8 and n >= 16:
            freqs = np.fft.rfftfreq(n, d=1.0)
            amps = np.abs(np.fft.rfft(centered))
            amps[0] = 0.0  # ignore DC
            peak_idx = int(np.argmax(amps))
            peak_amp = float(amps[peak_idx])
            mean_amp = float(np.mean(amps[1:])) + 1e-8
            if peak_idx > 0 and peak_amp / mean_amp >= 3.0 and freqs[peak_idx] > 0:
                period = round(1.0 / float(freqs[peak_idx]), 2)
                pat_id = new_pattern_id("VP-PER")
                pattern = PatternDefinition(
                    pattern_id=pat_id,
                    name=f"Periodic temporal pattern (period≈{period})",
                    description=f"Dominant spectral periodicity detected via FFT (period={period}, SNR={peak_amp/mean_amp:.2f}).",
                    pattern_family=PatternFamily.TEMPORAL,
                    pattern_type="periodic_pattern",
                    algorithm_id=self.algorithm_id,
                    algorithm_version=self.algorithm_version,
                    structure=StructureSpec(abstract_structure=f"periodic(T={period})"),
                    context=ContextSpec(domain=dataset.domain, modality=dataset.modality),
                    representations=RepresentationBundle(
                        temporal={"pattern_subtype": "periodic", "period": period},
                        numerical_features={"period": period, "spectral_snr": round(peak_amp / mean_amp, 4)},
                        detector_id=det.detector_id,
                    ),
                    tags=["temporal", "periodic", "fft"],
                )
                candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[], detector=det))

        # 5. Shapelet candidate extraction (max-variance discriminative subsequence)
        if m >= 4:
            variances = np.var(
                np.array([series[i : i + w] for i in range(n - w + 1)]), axis=1
            )
            best_sh = int(np.argmax(variances))
            pat_id = new_pattern_id("VP-SHP")
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name=f"Candidate temporal shapelet (w={w}, offset={best_sh})",
                description="High-energy discriminative subsequence candidate for shapelet-based matching.",
                pattern_family=PatternFamily.TEMPORAL,
                pattern_type="shapelet_candidate",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(abstract_structure=f"shapelet(w={w})"),
                context=ContextSpec(domain=dataset.domain, modality=dataset.modality),
                representations=RepresentationBundle(
                    temporal={"pattern_subtype": "shapelet", "window_size": w, "shape_vector": windows[best_sh].tolist()},
                    numerical_features={"subsequence_variance": round(float(variances[best_sh]), 4)},
                    detector_id=det.detector_id,
                ),
                tags=["temporal", "shapelet"],
            )
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[], detector=det))

        return candidates
