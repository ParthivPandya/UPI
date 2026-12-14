"""Acoustic / Audio signal pattern discovery (spectral bands, energy onsets, and tonal periodicity)."""

from __future__ import annotations

from typing import Any

import numpy as np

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


class AudioDiscoveryAlgorithm(DiscoveryAlgorithm):
    """Discovers acoustic spectral signatures and energy-onset burst patterns in audio waveforms."""

    algorithm_id = "veripattern.audio.v1"
    algorithm_version = "1.0.0"
    supported_modalities = (Modality.AUDIO,)
    input_requirements = {"min_samples": 32}
    parameters = {"frame_size": 32, "onset_z_threshold": 2.0}
    complexity = "O(N log N)"
    license = "Apache-2.0"
    known_limitations = ["Uses lightweight numpy FFT/energy descriptors without external librosa/torchaudio weights."]

    def discover(self, dataset: DatasetBundle, **kwargs: Any) -> list[DiscoveryCandidate]:
        arr = dataset.data
        if dataset.modality != Modality.AUDIO or not isinstance(arr, np.ndarray) or len(arr) < 32:
            return []
        sig = arr[:, 0] if arr.ndim > 1 else arr
        det = self.metadata()
        candidates: list[DiscoveryCandidate] = []

        # 1. Spectral centroid & dominant band
        freqs = np.fft.rfftfreq(len(sig), d=1.0)
        mags = np.abs(np.fft.rfft(sig))
        mag_sum = float(np.sum(mags)) + 1e-12
        centroid = float(np.sum(freqs * mags) / mag_sum)
        dom_idx = int(np.argmax(mags[1:]) + 1) if len(mags) > 1 else 0
        dom_freq = float(freqs[dom_idx])

        pat_id = new_pattern_id("VP-AUD")
        pattern = PatternDefinition(
            pattern_id=pat_id,
            name=f"Acoustic spectral profile (centroid={centroid:.3f}, peak_freq={dom_freq:.3f})",
            description=f"Audio spectral signature with normalized centroid {centroid:.4f} and peak frequency {dom_freq:.4f}.",
            pattern_family=PatternFamily.MULTIMODAL,
            pattern_type="acoustic_spectral_signature",
            algorithm_id=self.algorithm_id,
            algorithm_version=self.algorithm_version,
            structure=StructureSpec(abstract_structure=f"spectral_centroid({centroid:.3f})"),
            context=ContextSpec(domain=dataset.domain, modality=Modality.AUDIO),
            representations=RepresentationBundle(
                numerical_features={"spectral_centroid": round(centroid, 4), "dominant_freq": round(dom_freq, 4)},
                detector_id=det.detector_id,
            ),
            tags=["audio", "spectral"],
        )
        candidates.append(DiscoveryCandidate(pattern=pattern, occurrences=[], detector=det))

        # 2. Acoustic energy-onset burst detection
        frame_sz = min(int(kwargs.get("frame_size", 16)), max(4, len(sig) // 4))
        energies = np.array(
            [float(np.mean(sig[i : i + frame_sz] ** 2)) for i in range(0, len(sig) - frame_sz + 1, frame_sz)]
        )
        if len(energies) >= 4 and np.std(energies) > 1e-8:
            z = (energies - float(np.mean(energies))) / float(np.std(energies))
            z_thresh = float(kwargs.get("onset_z_threshold", self.parameters["onset_z_threshold"]))
            bursts = [int(i * frame_sz) for i, val in enumerate(z) if val >= z_thresh]
            if bursts:
                pat_b = new_pattern_id("VP-ONS")
                pat_burst = PatternDefinition(
                    pattern_id=pat_b,
                    name=f"Acoustic energy-onset bursts ({len(bursts)} events)",
                    description=f"Detected {len(bursts)} high-energy acoustic onset windows (z >= {z_thresh}).",
                    pattern_family=PatternFamily.MULTIMODAL,
                    pattern_type="acoustic_onset_burst",
                    algorithm_id=self.algorithm_id,
                    algorithm_version=self.algorithm_version,
                    structure=StructureSpec(abstract_structure=f"onset_burst(frame={frame_sz})"),
                    context=ContextSpec(domain=dataset.domain, modality=Modality.AUDIO),
                    representations=RepresentationBundle(
                        numerical_features={"burst_count": float(len(bursts)), "max_z": round(float(np.max(z)), 4)},
                        detector_id=det.detector_id,
                    ),
                    tags=["audio", "onset"],
                )
                occs = [
                    PatternOccurrence(
                        pattern_id=pat_b,
                        dataset_id=dataset.dataset_id,
                        dataset_hash=dataset.dataset_hash,
                        location={"sample_offset": b, "frame_size": frame_sz},
                        match_score=1.0,
                    )
                    for b in bursts
                ]
                evi = EvidenceBundle(
                    pattern_id=pat_b,
                    polarity=EvidencePolarity.POSITIVE,
                    dataset_id=dataset.dataset_id,
                    dataset_hash=dataset.dataset_hash,
                    split_name="discovery",
                    sample_count=len(energies),
                    positive_matches=len(bursts),
                    methodology="frame_energy_onset",
                )
                candidates.append(DiscoveryCandidate(pattern=pat_burst, occurrences=occs, initial_evidence=evi, detector=det))

        return candidates
