"""Placebo & shuffle noise baselines (shuffled labels, time-shifted labels, and random-entry baselines)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler

from veripattern.adapters.integrations import VeriPatternTabularPreprocessor


class PlaceboBaselineReport(BaseModel):
    """Compares model CV performance against shuffled-label, time-shifted, and random-entry nulls."""

    metric_name: str
    real_score: float
    shuffled_mean: float
    shuffled_std: float
    shuffled_p_value: float
    time_shifted_mean: float
    time_shifted_p_value: float
    random_entry_mean: float
    random_entry_p_value: float
    beats_shuffled_labels: bool
    beats_time_shifted_labels: bool
    beats_random_entry: bool
    beats_all_placebos: bool
    leakage_on_shuffle_warning: bool = False
    n_placebo: int
    shift_steps: list[int] = Field(default_factory=list)
    summary: str


class PlaceboValidator:
    """Lightweight offline validator testing whether a model genuinely beats noise, random entry, and temporal misalignment."""

    def evaluate(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray,
        *,
        splits: list[tuple[np.ndarray, np.ndarray]],
        estimator: Any = None,
        is_clf: bool = True,
        n_placebo: int = 20,
        shift_steps: tuple[int, ...] = (1, 3, 5),
        alpha: float = 0.10,
        seed: int = 42,
    ) -> PlaceboBaselineReport:
        y_arr = np.asarray(y)
        df_in = X if isinstance(X, pd.DataFrame) else None
        X_arr = None if df_in is not None else np.asarray(X, dtype=float)
        if not splits:
            raise ValueError("PlaceboValidator requires at least one valid CV split.")

        rng = np.random.default_rng(seed)

        def _make_est() -> Any:
            if estimator is not None:
                try:
                    return clone(estimator)
                except (TypeError, AttributeError):
                    return copy.deepcopy(estimator)
            return LogisticRegression(max_iter=400, random_state=seed) if is_clf else Ridge(alpha=1.0)

        def _eval_targets(y_vec: np.ndarray) -> float:
            fold_scores: list[float] = []
            for tr, te in splits:
                if df_in is not None:
                    prep = VeriPatternTabularPreprocessor(scale=False, add_missing_indicators=True)
                    X_tr = prep.fit_transform(df_in.iloc[tr])
                    X_te = prep.transform(df_in.iloc[te])
                else:
                    if X_arr is None:
                        raise TypeError("Expected non-None numeric feature array.")
                    X_tr = np.nan_to_num(X_arr[tr], nan=0.0)
                    X_te = np.nan_to_num(X_arr[te], nan=0.0)
                sc = StandardScaler()
                X_tr_s = sc.fit_transform(X_tr)
                X_te_s = sc.transform(X_te)
                y_tr = y_vec[tr]
                y_te = y_vec[te]
                if is_clf and len(np.unique(y_tr)) < 2:
                    continue
                mdl = _make_est()
                mdl.fit(X_tr_s, y_tr)
                pred = mdl.predict(X_te_s)
                if is_clf:
                    fold_scores.append(float(accuracy_score(y_te, pred)))
                else:
                    fold_scores.append(float(r2_score(y_te, pred)))
            return float(np.mean(fold_scores)) if fold_scores else 0.0

        real_score = _eval_targets(y_arr)

        # 1. Shuffled-label placebo
        shuf_scores: list[float] = []
        for _ in range(n_placebo):
            y_shuf = rng.permutation(y_arr)
            shuf_scores.append(_eval_targets(y_shuf))
        shuf_arr = np.asarray(shuf_scores, dtype=float)
        shuf_p = (1 + int(np.sum(shuf_arr >= real_score - 1e-12))) / (len(shuf_arr) + 1)

        # 2. Time-shifted label placebo (breaks contemporaneous/horizon causal link while preserving autocorrelation)
        shift_scores: list[float] = []
        eff_shifts = [s for s in shift_steps if abs(int(s)) < max(2, len(y_arr) // 2)] or [1]
        for s in eff_shifts:
            y_shift = np.roll(y_arr, shift=int(s))
            shift_scores.append(_eval_targets(y_shift))
            y_shift_rev = np.roll(y_arr, shift=-int(s))
            shift_scores.append(_eval_targets(y_shift_rev))
        shift_arr = np.asarray(shift_scores, dtype=float)
        shift_p = (1 + int(np.sum(shift_arr >= real_score - 1e-12))) / (len(shift_arr) + 1)

        # 3. Random-entry baseline (matched prior class draws for clf, shuffled-sign Gaussian baseline for reg)
        rand_scores: list[float] = []
        for _ in range(n_placebo):
            fold_rand: list[float] = []
            for tr, te in splits:
                y_tr = y_arr[tr]
                y_te = y_arr[te]
                if is_clf:
                    vals, counts = np.unique(y_tr, return_counts=True)
                    probs = counts / counts.sum()
                    rand_pred = rng.choice(vals, size=len(y_te), p=probs)
                    fold_rand.append(float(accuracy_score(y_te, rand_pred)))
                else:
                    mean_tr = float(np.mean(y_tr))
                    std_tr = float(np.std(y_tr))
                    rand_pred = rng.normal(mean_tr, max(1e-8, std_tr), size=len(y_te))
                    fold_rand.append(float(r2_score(y_te, rand_pred)))
            rand_scores.append(float(np.mean(fold_rand)))
        rand_arr = np.asarray(rand_scores, dtype=float)
        rand_p = (1 + int(np.sum(rand_arr >= real_score - 1e-12))) / (len(rand_arr) + 1)

        shuf_mean = float(np.mean(shuf_arr))
        shuf_std = float(np.std(shuf_arr))
        shift_mean = float(np.mean(shift_arr))
        rand_mean = float(np.mean(rand_arr))

        beats_shuf = bool(real_score > shuf_mean + 1e-6 and shuf_p <= alpha)
        beats_shift = bool(real_score > shift_mean + 1e-6)
        beats_rand = bool(real_score > rand_mean + 1e-6 and rand_p <= alpha)
        beats_all = beats_shuf and beats_shift and beats_rand

        # If shuffled targets perform near 0.90+ on balanced classification, warn about possible feature leakage
        leak_shuf_warn = bool(is_clf and shuf_mean > 0.78) or (not is_clf and shuf_mean > 0.35)
        metric_name = "accuracy" if is_clf else "r2"
        summary = (
            f"Placebo suite ({metric_name}): real={real_score:.4f} vs "
            f"shuffled={shuf_mean:.4f} (p={shuf_p:.4f}), "
            f"time_shifted={shift_mean:.4f} (p={shift_p:.4f}), "
            f"random_entry={rand_mean:.4f} (p={rand_p:.4f}) -> "
            f"{'BEATS_NOISE' if beats_all else 'FAILS_PLACEBO'}."
        )
        return PlaceboBaselineReport(
            metric_name=metric_name,
            real_score=round(real_score, 4),
            shuffled_mean=round(shuf_mean, 4),
            shuffled_std=round(shuf_std, 4),
            shuffled_p_value=round(float(shuf_p), 6),
            time_shifted_mean=round(shift_mean, 4),
            time_shifted_p_value=round(float(shift_p), 6),
            random_entry_mean=round(rand_mean, 4),
            random_entry_p_value=round(float(rand_p), 6),
            beats_shuffled_labels=beats_shuf,
            beats_time_shifted_labels=beats_shift,
            beats_random_entry=beats_rand,
            beats_all_placebos=beats_all,
            leakage_on_shuffle_warning=leak_shuf_warn,
            n_placebo=n_placebo,
            shift_steps=[int(s) for s in eff_shifts],
            summary=summary,
        )
