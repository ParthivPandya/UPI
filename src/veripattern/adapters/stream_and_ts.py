"""Optional adapters for River (streaming drift) and STUMPY (fast matrix profile)."""

from __future__ import annotations

from typing import Any

import numpy as np


class OptionalRiverDriftAdapter:
    """Wraps River's ADWIN drift detector if `river` is installed; falls back to simple mean-shift check otherwise."""

    def __init__(self, delta: float = 0.002) -> None:
        self.delta = delta
        self._river_adwin: Any = None
        self._history: list[float] = []
        try:
            from river.drift import ADWIN  # type: ignore

            self._river_adwin = ADWIN(delta=delta)
            self.backend = "river.ADWIN"
        except ImportError:
            self.backend = "veripattern.fallback_page_hinkley"

    def update(self, value: float) -> bool:
        if self._river_adwin is not None:
            self._river_adwin.update(value)
            return bool(self._river_adwin.drift_detected)
        self._history.append(float(value))
        if len(self._history) < 20:
            return False
        half = len(self._history) // 2
        left, right = self._history[:half], self._history[half:]
        m1, m2 = float(np.mean(left)), float(np.mean(right))
        within_std = (float(np.std(left)) + float(np.std(right))) / 2.0
        scale = max(0.05, within_std)
        return abs(m2 - m1) / scale > 2.5


def compute_matrix_profile(series: np.ndarray, window_size: int = 16) -> np.ndarray:
    """Use STUMPY (`stumpy.stump`) if installed; otherwise deterministic numpy z-norm matrix profile."""
    arr = np.asarray(series, dtype=float).ravel()
    try:
        import stumpy  # type: ignore

        mp = stumpy.stump(arr, m=window_size)
        return np.asarray(mp[:, 0], dtype=float)
    except ImportError:
        n = len(arr)
        m = n - window_size + 1
        if m <= 1:
            return np.zeros(max(1, m), dtype=float)
        wins = []
        for i in range(m):
            w = arr[i : i + window_size]
            std = float(np.std(w))
            wins.append((w - float(np.mean(w))) / std if std > 1e-8 else np.zeros_like(w))
        W = np.asarray(wins)
        excl = max(1, window_size // 2)
        out = np.full(m, np.inf)
        for i in range(m):
            for j in range(i + excl, m):
                d = float(np.linalg.norm(W[i] - W[j]))
                out[i] = min(out[i], d)
                out[j] = min(out[j], d)
        return out
