"""
Choosing which frames to send for labeling.

Ranking purely by uncertainty tends to pick runs of consecutive keyframes from the
same drive (0.5 s apart, nearly identical), which wastes labeler time. The diverse
selector here trades off uncertainty against distance to frames already chosen,
and can cap how many frames come from any one scene.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np


def select_top_k(scores: Sequence[float], k: int) -> list[int]:
    """Plain uncertainty ranking: the k highest-scoring frames."""
    return [int(i) for i in np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")[:k]]


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def select_diverse(
    scores: Sequence[float],
    embeddings: np.ndarray,
    k: int,
    groups: Sequence[str] | None = None,
    max_per_group: int | None = None,
    uncertainty_weight: float = 0.7,
    strict_cap: bool = False,
) -> list[int]:
    """
    Greedy uncertainty-weighted k-center selection.

    At each step pick the frame maximising
        w * uncertainty + (1 - w) * (cosine distance to the nearest already-picked frame)
    where both terms are scaled to [0, 1]. The first pick is the most uncertain frame.

    Args:
        scores: per-frame uncertainty, higher = more useful to label
        embeddings: (N, D) L2-normalised scene embeddings
        k: number of frames to pick
        groups: optional scene id per frame, used with max_per_group
        max_per_group: at most this many frames per scene (per round, see strict_cap)
        uncertainty_weight: 1.0 reduces to select_top_k (modulo the scene cap)
        strict_cap: if True, stop early once every scene has hit the cap. If False
            (default), raise the cap by `max_per_group` and keep going, so the
            batch always has k frames while still spreading them across scenes.
    """
    scores = _minmax(np.asarray(scores, dtype=np.float64))
    emb = np.asarray(embeddings, dtype=np.float64)
    n = len(scores)
    if emb.shape[0] != n:
        raise ValueError(f"{n} scores but {emb.shape[0]} embeddings")
    if groups is not None and len(groups) != n:
        raise ValueError(f"{n} scores but {len(groups)} groups")
    w = float(uncertainty_weight)
    capped = groups is not None and max_per_group is not None
    group_arr = np.asarray(groups, dtype=object) if capped else None

    picked = np.zeros(n, dtype=bool)
    per_group: Counter = Counter()
    cap = max_per_group if capped else None
    # Cosine distance in [0, 1]; start at 1 (= "far from everything").
    min_dist = np.ones(n)
    chosen: list[int] = []

    def eligible_mask() -> np.ndarray:
        mask = ~picked
        if capped:
            full = [g for g, c in per_group.items() if c >= cap]
            if full:
                mask &= ~np.isin(group_arr, np.asarray(full, dtype=object))
        return mask

    while len(chosen) < min(k, n):
        eligible = eligible_mask()
        if not eligible.any():
            if capped and not strict_cap and (~picked).any():
                cap += max_per_group
                continue
            break
        objective = np.where(eligible, w * scores + (1 - w) * min_dist, -np.inf)
        i = int(np.argmax(objective))
        chosen.append(i)
        picked[i] = True
        min_dist = np.minimum(min_dist, (1.0 - emb @ emb[i]) / 2.0)
        if capped:
            per_group[group_arr[i]] += 1
    return chosen


def batch_report(
    chosen: Sequence[int], embeddings: np.ndarray, groups: Sequence[str] | None = None
) -> dict[str, float]:
    """Redundancy stats for a labeling batch: unique scenes and mean pairwise cosine similarity."""
    chosen = list(chosen)
    emb = np.asarray(embeddings, dtype=np.float64)[chosen]
    if len(chosen) > 1:
        sim = emb @ emb.T
        mean_pairwise = float(sim[np.triu_indices(len(chosen), k=1)].mean())
    else:
        mean_pairwise = float("nan")
    out = {"frames": len(chosen), "mean_pairwise_cosine": mean_pairwise}
    if groups is not None:
        out["unique_scenes"] = len({groups[i] for i in chosen})
    return out
