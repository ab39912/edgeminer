import numpy as np

from src.active_learning.selection import batch_report, select_diverse, select_top_k
from src.active_learning.uncertainty import compute_dataset_uncertainty


def drives(n_scenes=5, frames=20, dim=16, seed=0):
    """Synthetic embeddings: frames of the same drive are near-duplicates."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_scenes, dim))
    emb = np.repeat(centers, frames, axis=0) + 0.01 * rng.normal(size=(n_scenes * frames, dim))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    groups = [f"scene-{i}" for i in range(n_scenes) for _ in range(frames)]
    return emb, groups


def test_top_k():
    assert select_top_k([0.1, 0.9, 0.5], 2) == [1, 2]


def test_top_k_collapses_onto_one_drive_but_diverse_does_not():
    emb, groups = drives()
    scores = np.full(len(groups), 0.5)
    scores[:20] = 0.9 + 0.001 * np.arange(20)  # drive 0 is uniformly "most uncertain"

    top = select_top_k(scores, 5)
    div = select_diverse(scores, emb, 5, groups=groups, max_per_group=2, uncertainty_weight=0.7)

    assert batch_report(top, emb, groups)["unique_scenes"] == 1
    rep = batch_report(div, emb, groups)
    assert rep["unique_scenes"] >= 3
    assert rep["mean_pairwise_cosine"] < batch_report(top, emb, groups)["mean_pairwise_cosine"]
    assert div[0] == int(np.argmax(scores))  # first pick is still the most uncertain frame


def test_scene_cap_is_respected():
    emb, groups = drives()
    scores = np.random.default_rng(3).random(len(groups))
    chosen = select_diverse(scores, emb, 10, groups=groups, max_per_group=2, uncertainty_weight=1.0)
    counts = {g: sum(groups[i] == g for i in chosen) for g in set(groups)}
    assert max(counts.values()) <= 2 and len(chosen) == 10


def test_strict_cap_stops_when_every_scene_is_full():
    emb, groups = drives(n_scenes=2, frames=5)
    chosen = select_diverse(np.ones(10), emb, 8, groups=groups, max_per_group=1, strict_cap=True)
    assert len(chosen) == 2


def test_soft_cap_fills_budget_and_stays_balanced():
    emb, groups = drives(n_scenes=3, frames=10)
    chosen = select_diverse(np.random.default_rng(0).random(30), emb, 12, groups=groups, max_per_group=2)
    counts = [sum(groups[i] == g for i in chosen) for g in set(groups)]
    assert len(chosen) == len(set(chosen)) == 12
    assert max(counts) - min(counts) <= 2


def test_uncertainty_scores_are_bounded_and_flag_empty_frames():
    dets = {
        "confident": {"confidences": [0.95, 0.9], "classes": [2, 2], "num_detections": 2},
        "shaky": {"confidences": [0.3, 0.2, 0.6], "classes": [0, 2, 7], "num_detections": 3},
        "empty": {"confidences": [], "classes": [], "num_detections": 0},
    }
    s = compute_dataset_uncertainty(dets)
    for v in s.values():
        assert 0.0 <= v["composite_score"] <= 1.0
    assert s["shaky"]["composite_score"] > s["confident"]["composite_score"]
    assert s["empty"]["is_no_detection"] == 1.0
