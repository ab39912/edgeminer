"""
Does the mining score actually find the frames the detector gets wrong?

Given a per-frame score (higher = "label this first") and a per-frame error count
measured against ground truth, these functions answer the questions a labeling
budget owner cares about:

    * Is the score correlated with real errors?            -> spearman()
    * At a fixed budget, how many real errors do we catch,
      compared with random sampling?                         -> budget_curve(), lift_at_budget()
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties share the mean rank. Matches scipy.stats.rankdata."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation, NaN-safe (pairs with a NaN are dropped)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def errors_captured(selected: Sequence[int], errors: np.ndarray) -> float:
    return float(np.asarray(errors, dtype=np.float64)[np.asarray(selected, dtype=int)].sum())


def random_baseline(
    errors: np.ndarray, k: int, trials: int = 200, seed: int = 0
) -> dict[str, float]:
    """Errors captured by labeling k random frames: mean and 5th/95th percentiles."""
    errors = np.asarray(errors, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.array([errors[rng.choice(len(errors), k, replace=False)].sum() for _ in range(trials)])
    return {"mean": float(draws.mean()), "p05": float(np.percentile(draws, 5)),
            "p95": float(np.percentile(draws, 95))}


def lift_at_budget(selected: Sequence[int], errors: np.ndarray) -> float:
    """Errors captured by `selected` divided by the expected errors of a random pick of equal size."""
    errors = np.asarray(errors, dtype=np.float64)
    expected_random = errors.mean() * len(selected)
    return errors_captured(selected, errors) / expected_random if expected_random > 0 else float("nan")


def budget_curve(
    scores: np.ndarray,
    errors: np.ndarray,
    fractions: Sequence[float] = (0.02, 0.05, 0.10, 0.20, 0.30, 0.50),
    trials: int = 200,
    seed: int = 0,
    selections: dict[float, Sequence[int]] | None = None,
) -> list:
    """
    For each labeling budget (fraction of frames), compare:
        method  - frames chosen by the score (or by `selections[frac]` if given)
        random  - expected errors from random sampling (+ 5-95% band)
        oracle  - best possible: frames with the most real errors

    All values are the share of total errors captured, in [0, 1].
    """
    scores = np.asarray(scores, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    total = errors.sum()
    if total == 0:
        raise ValueError("No ground-truth errors in this set; nothing to evaluate.")
    n = len(errors)
    rows = []
    for frac in fractions:
        k = max(1, int(round(frac * n)))
        chosen = selections[frac] if selections and frac in selections else np.argsort(-scores, kind="stable")[:k]
        if len(chosen) != k:
            raise ValueError(f"Selection for budget {frac} has {len(chosen)} frames, expected {k}")
        rnd = random_baseline(errors, k, trials=trials, seed=seed)
        rows.append({
            "budget_fraction": frac,
            "frames": k,
            "method": errors_captured(chosen, errors) / total,
            "random": rnd["mean"] / total,
            "random_p05": rnd["p05"] / total,
            "random_p95": rnd["p95"] / total,
            "oracle": errors_captured(np.argsort(-errors, kind="stable")[:k], errors) / total,
            "lift_vs_random": lift_at_budget(chosen, errors),
        })
    return rows
