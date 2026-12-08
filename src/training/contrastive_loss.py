"""
Symmetric InfoNCE (CLIP-style) loss and cross-modal retrieval metrics.

In a batch of B camera/LiDAR pairs, the diagonal of the B x B similarity matrix
holds the positives and every off-diagonal entry is a negative.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def info_nce_loss(
    image_emb: torch.Tensor,
    lidar_emb: torch.Tensor,
    logit_scale: torch.Tensor,
) -> dict:
    """
    Args:
        image_emb, lidar_emb: (B, D) L2-normalised embeddings, row i of each is a pair
        logit_scale: scalar multiplier (1 / temperature)

    Returns: {"loss": tensor, "acc_i2l": float, "acc_l2i": float}
    """
    logits = logit_scale * image_emb @ lidar_emb.t()
    labels = torch.arange(logits.size(0), device=logits.device)
    loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2

    with torch.no_grad():
        acc_i2l = (logits.argmax(dim=1) == labels).float().mean().item()
        acc_l2i = (logits.argmax(dim=0) == labels).float().mean().item()
    return {"loss": loss, "acc_i2l": acc_i2l, "acc_l2i": acc_l2i}


def _recall(sim: torch.Tensor, k_values: Sequence[int]) -> dict[int, float]:
    n = sim.size(0)
    labels = torch.arange(n, device=sim.device)
    ranks = sim.argsort(dim=1, descending=True)
    return {
        k: (ranks[:, : min(k, n)] == labels[:, None]).any(dim=1).float().mean().item()
        for k in k_values
    }


def recall_at_k(
    image_emb: torch.Tensor,
    lidar_emb: torch.Tensor,
    k_values: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """
    Cross-modal Recall@K in both directions over a held-out set of N pairs.

    A query counts as a hit if its true partner is within the top K of N candidates.
    Random-chance Recall@K is K / N, reported as "chance@K" so results stay honest
    when the validation set is small.
    """
    sim = image_emb @ lidar_emb.t()
    i2l, l2i = _recall(sim, k_values), _recall(sim.t(), k_values)
    n = sim.size(0)
    out: dict[str, float] = {}
    for k in k_values:
        out[f"i2l_recall@{k}"] = i2l[k]
        out[f"l2i_recall@{k}"] = l2i[k]
        out[f"recall@{k}"] = (i2l[k] + l2i[k]) / 2
        out[f"chance@{k}"] = min(k, n) / n
    return out
