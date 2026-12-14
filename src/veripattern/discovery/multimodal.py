"""Multimodal, Image, Video, and Spatial pattern discovery algorithms."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from veripattern.core.models import (
    ContextSpec,
    EvidenceBundle,
    EvidencePolarity,
    Modality,
    PatternDefinition,
    PatternFamily,
    PatternOccurrence,
    RepresentationBundle,
    StructureSpec,
    new_pattern_id,
)
from veripattern.discovery.base import DiscoveryAlgorithm, DiscoveryCandidate
from veripattern.ingestion.engine import DatasetBundle


class MultimodalAndMediaDiscoveryAlgorithm(DiscoveryAlgorithm):
    """Discovers spatial hotspots, visual edge/patch motifs, video motion transitions, and cross-modal alignments."""

    algorithm_id = "veripattern.multimodal_media.v1"
    algorithm_version = "1.0.0"
    supported_modalities = (Modality.IMAGE, Modality.VIDEO, Modality.SPATIAL)
    input_requirements = {"min_elements": 4}
    parameters = {"n_spatial_clusters": 3, "motion_threshold": 0.15}
    complexity = "O(N)"
    license = "Apache-2.0"
    known_limitations = [
        "Uses lightweight statistical/gradient descriptors without heavy neural vision weights.",
    ]

    def discover(self, dataset: DatasetBundle, **kwargs: Any) -> list[DiscoveryCandidate]:
        arr = dataset.data
        if not isinstance(arr, np.ndarray):
            return []
        det = self.metadata()
        candidates: list[DiscoveryCandidate] = []

        if dataset.modality == Modality.SPATIAL and arr.shape[0] >= 6:
            k = min(int(kwargs.get("n_spatial_clusters", 3)), max(2, arr.shape[0] // 4))
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            labels = km.fit_predict(arr[:, :2])
            for c_idx in range(k):
                mask = labels == c_idx
                cnt = int(mask.sum())
                if cnt < 2:
                    continue
                center = arr[mask, :2].mean(axis=0)
                pat_id = new_pattern_id("VP-SPA")
                pattern = PatternDefinition(
                    pattern_id=pat_id,
                    name=f"Spatial hotspot #{c_idx} ({cnt} points)",
                    description=f"Spatial cluster centered at ({center[0]:.3f}, {center[1]:.3f}).",
                    pattern_family=PatternFamily.MULTIMODAL,
                    pattern_type="spatial_hotspot",
                    algorithm_id=self.algorithm_id,
                    algorithm_version=self.algorithm_version,
                    structure=StructureSpec(abstract_structure=f"spatial_cluster(x={center[0]:.2f}, y={center[1]:.2f})"),
                    context=ContextSpec(domain=dataset.domain, modality=Modality.SPATIAL),
                    representations=RepresentationBundle(
                        numerical_features={"center_x": float(center[0]), "center_y": float(center[1]), "count": float(cnt)},
                        detector_id=det.detector_id,
                    ),
                    tags=["spatial", "hotspot"],
                )
                candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[], detector=det))

        elif dataset.modality == Modality.IMAGE and arr.ndim >= 2:
            gray = arr.mean(axis=-1) if arr.ndim == 3 else arr
            gx = np.abs(np.diff(gray, axis=1)).mean()
            gy = np.abs(np.diff(gray, axis=0)).mean()
            mean_int = float(np.mean(gray))
            std_int = float(np.std(gray))
            pat_id = new_pattern_id("VP-IMG")
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name="Visual spatial-gradient structure",
                description=f"Image spatial structure (edge_x={gx:.3f}, edge_y={gy:.3f}, std={std_int:.3f}).",
                pattern_family=PatternFamily.MULTIMODAL,
                pattern_type="visual_spatial_structure",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(abstract_structure=f"image_grid({gray.shape[0]}x{gray.shape[1]})"),
                context=ContextSpec(domain=dataset.domain, modality=Modality.IMAGE),
                representations=RepresentationBundle(
                    numerical_features={"edge_x": float(gx), "edge_y": float(gy), "mean": mean_int, "std": std_int},
                    multimodal={"height": int(gray.shape[0]), "width": int(gray.shape[1])},
                    detector_id=det.detector_id,
                ),
                tags=["image", "visual"],
            )
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[], detector=det))

        elif dataset.modality == Modality.VIDEO and arr.ndim >= 3 and arr.shape[0] >= 2:
            # Frame-to-frame L1 motion energy
            diffs = np.mean(np.abs(np.diff(arr, axis=0)), axis=tuple(range(1, arr.ndim)))
            thresh = float(kwargs.get("motion_threshold", self.parameters["motion_threshold"]))
            active_frames = [int(i) for i, d in enumerate(diffs) if d >= thresh]
            pat_id = new_pattern_id("VP-VID")
            pattern = PatternDefinition(
                pattern_id=pat_id,
                name=f"Video motion-transition pattern ({len(active_frames)} active transitions)",
                description=f"Detected {len(active_frames)}/{len(diffs)} frame transitions above motion threshold {thresh}.",
                pattern_family=PatternFamily.MULTIMODAL,
                pattern_type="video_motion_transition",
                algorithm_id=self.algorithm_id,
                algorithm_version=self.algorithm_version,
                structure=StructureSpec(abstract_structure=f"video_motion(frames={arr.shape[0]})"),
                context=ContextSpec(domain=dataset.domain, modality=Modality.VIDEO),
                representations=RepresentationBundle(
                    numerical_features={"mean_motion": float(np.mean(diffs)), "active_transitions": float(len(active_frames))},
                    multimodal={"active_frame_indices": active_frames[:25]},
                    detector_id=det.detector_id,
                ),
                tags=["video", "motion"],
            )
            occs = [
                PatternOccurrence(
                    pattern_id=pat_id,
                    dataset_id=dataset.dataset_id,
                    dataset_hash=dataset.dataset_hash,
                    location={"frame_index": idx},
                    match_score=1.0,
                )
                for idx in active_frames[:25]
            ]
            evi = EvidenceBundle(
                pattern_id=pat_id,
                polarity=EvidencePolarity.POSITIVE,
                dataset_id=dataset.dataset_id,
                dataset_hash=dataset.dataset_hash,
                split_name="discovery",
                sample_count=len(diffs),
                positive_matches=len(active_frames),
                methodology="frame_difference_motion_energy",
            )
            candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=occs, initial_evidence=evi, detector=det))

        return candidates


class CrossModalAlignmentAlgorithm(DiscoveryAlgorithm):
    """Discovers cross-modal alignment patterns (e.g., sensor-event, text-image, tabular-sequence)."""

    algorithm_id = "veripattern.cross_modal.v1"
    algorithm_version = "1.0.0"
    supported_modalities = (Modality.MULTIMODAL,)
    input_requirements = {"min_modalities": 2}
    parameters = {"min_alignment_score": 0.35}
    complexity = "O(M^2 * N)"
    license = "Apache-2.0"
    known_limitations = [
        "Cross-modal alignment checks temporal/index co-occurrence or shared length correlation across sub-modalities.",
    ]

    def discover(self, dataset: DatasetBundle, **kwargs: Any) -> list[DiscoveryCandidate]:
        if dataset.modality != Modality.MULTIMODAL or not isinstance(dataset.data, dict):
            return []
        bundles: dict[str, DatasetBundle] = dataset.data
        keys = sorted(bundles.keys())
        if len(keys) < 2:
            return []

        det = self.metadata()
        candidates: list[DiscoveryCandidate] = []
        min_score = float(kwargs.get("min_alignment_score", self.parameters["min_alignment_score"]))

        # Pairwise cross-modal alignment check
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                k1, k2 = keys[i], keys[j]
                b1, b2 = bundles[k1], bundles[k2]
                score, desc, details = self._compute_alignment(b1, b2)
                if score >= min_score:
                    pat_id = new_pattern_id("VP-XMOD")
                    pattern = PatternDefinition(
                        pattern_id=pat_id,
                        name=f"Cross-modal alignment: {k1} <-> {k2}",
                        description=desc,
                        pattern_family=PatternFamily.MULTIMODAL,
                        pattern_type="cross_modal_alignment",
                        algorithm_id=self.algorithm_id,
                        algorithm_version=self.algorithm_version,
                        structure=StructureSpec(
                            abstract_structure=f"cross_modal({k1} <-> {k2})",
                            entities=[k1, k2],
                            relationships=[{"source": k1, "target": k2, "relation": "aligned_with"}],
                        ),
                        context=ContextSpec(
                            domain=dataset.domain,
                            modality=Modality.MULTIMODAL,
                            applicability_conditions=[f"modalities_present:{k1},{k2}"],
                        ),
                        representations=RepresentationBundle(
                            numerical_features={"alignment_score": round(score, 4), **details},
                            multimodal={"sub_modalities": [k1, k2]},
                            detector_id=det.detector_id,
                        ),
                        tags=["multimodal", "cross_modal", k1, k2],
                    )
                    evi = EvidenceBundle(
                        pattern_id=pat_id,
                        polarity=EvidencePolarity.POSITIVE,
                        dataset_id=dataset.dataset_id,
                        dataset_hash=dataset.dataset_hash,
                        split_name="discovery",
                        sample_count=min(b1.quality.sample_count, b2.quality.sample_count),
                        positive_matches=int(score * min(b1.quality.sample_count, b2.quality.sample_count)),
                        effect_size=round(score, 4),
                        methodology="cross_modal_alignment",
                    )
                    candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[], initial_evidence=evi, detector=det))
        return candidates

    @staticmethod
    def _compute_alignment(b1: DatasetBundle, b2: DatasetBundle) -> tuple[float, str, dict[str, float]]:
        from collections import Counter

        # Case 1: Video frame motion aligned with sequential events
        vid_b = b1 if b1.modality == Modality.VIDEO else (b2 if b2.modality == Modality.VIDEO else None)
        seq_b = b1 if b1.modality in (Modality.SEQUENTIAL, Modality.EVENT_STREAM, Modality.LOGS) else (
            b2 if b2.modality in (Modality.SEQUENTIAL, Modality.EVENT_STREAM, Modality.LOGS) else None
        )
        if vid_b is not None and seq_b is not None and isinstance(vid_b.data, np.ndarray) and isinstance(seq_b.data, list):
            diffs = np.mean(np.abs(np.diff(vid_b.data, axis=0)), axis=tuple(range(1, vid_b.data.ndim)))
            n = min(len(diffs), len(seq_b.data))
            if n >= 2:
                active = diffs[:n] >= max(1e-6, float(np.mean(diffs[:n])))
                toks = [tok for idx in range(n) if active[idx] for tok in (seq_b.data[idx] if isinstance(seq_b.data[idx], list) else [str(seq_b.data[idx])])]
                if toks and active.sum() > 0:
                    top_tok, top_cnt = Counter(toks).most_common(1)[0]
                    conc = min(1.0, top_cnt / max(1, int(active.sum())))
                    return float(conc), f"Video motion bursts align with event '{top_tok}' (conc={conc:.2f}).", {"video_active_frames": float(active.sum())}
            return 0.35, "Video and sequence co-indexed without strong localized motion-event spikes.", {"video_frames": float(vid_b.data.shape[0])}

        # Case 2: Text-Image structural alignment (caption tokens vs image spatial variance)
        txt_b = b1 if b1.modality in (Modality.TEXT, Modality.DOCUMENT) else (b2 if b2.modality in (Modality.TEXT, Modality.DOCUMENT) else None)
        img_b = b1 if b1.modality == Modality.IMAGE else (b2 if b2.modality == Modality.IMAGE else None)
        if txt_b is not None and img_b is not None and isinstance(txt_b.data, list) and isinstance(img_b.data, np.ndarray):
            word_cnt = sum(len(d.split()) for d in txt_b.data)
            edge_energy = float(np.std(img_b.data))
            score = min(1.0, (min(word_cnt, 50) / 50.0) * 0.5 + min(1.0, edge_energy) * 0.5)
            return round(score, 4), f"Text-image pair alignment (words={word_cnt}, visual_std={edge_energy:.3f}).", {"visual_std": round(edge_energy, 4), "word_count": float(word_cnt)}

        # Case 3: 1D time-series/sensor spike alignment with sequential events
        arr_b = b1 if b1.modality in (Modality.TIME_SERIES, Modality.SENSOR, Modality.AUDIO, Modality.NUMERICAL) else (
            b2 if b2.modality in (Modality.TIME_SERIES, Modality.SENSOR, Modality.AUDIO, Modality.NUMERICAL) else None
        )
        arr = arr_b.data if arr_b is not None and isinstance(arr_b.data, np.ndarray) else None
        seqs = seq_b.data if seq_b is not None and isinstance(seq_b.data, list) else None
        if arr is not None and seqs is not None and len(seqs) > 0:
            s = arr.reshape(len(arr), -1)[:, 0] if arr.ndim > 1 else arr
            n = min(len(s), len(seqs))
            if n >= 4 and np.std(s[:n]) > 1e-8:
                z = np.abs((s[:n] - float(np.mean(s[:n]))) / float(np.std(s[:n])))
                spikes = z > 1.5
                if isinstance(seqs[0], list):
                    tok_at_spike = [tok for idx in range(n) if spikes[idx] for tok in seqs[idx]]
                else:
                    tok_at_spike = [str(seqs[idx]) for idx in range(n) if spikes[idx]]
                if tok_at_spike and spikes.sum() > 0:
                    top_tok, top_cnt = Counter(tok_at_spike).most_common(1)[0]
                    conc = min(1.0, top_cnt / max(1, int(spikes.sum())))
                    return (
                        float(conc),
                        f"Sensor spikes align with event/token '{top_tok}' (concentration={conc:.2f}).",
                        {"spike_count": float(spikes.sum()), "top_token_concentration": round(float(conc), 4)},
                    )
        # Fallback: sample count alignment ratio
        n1, n2 = max(1, b1.quality.sample_count), max(1, b2.quality.sample_count)
        ratio = min(n1, n2) / max(n1, n2)
        return (
            round(ratio * 0.5, 4),
            f"Co-indexed multimodal bundle ({b1.modality.value} n={n1}, {b2.modality.value} n={n2}).",
            {"sample_ratio": round(ratio, 4)},
        )
