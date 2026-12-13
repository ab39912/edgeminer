"""End-to-end test of the mining report on synthetic frames (no dataset, no torch)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_mining.py"
spec = importlib.util.spec_from_file_location("evaluate_mining", SCRIPT)
em = importlib.util.module_from_spec(spec)
spec.loader.exec_module(em)

MINING = {"max_per_scene": 2, "uncertainty_weight": 0.7, "random_trials": 50, "budget_fraction": 0.1}


def synthetic(n_scenes=10, frames=40, seed=0):
    rng = np.random.default_rng(seed)
    n = n_scenes * frames
    groups = [f"scene-{i}" for i in range(n_scenes) for _ in range(frames)]
    emb = rng.normal(size=(n, 16))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    hidden = rng.poisson(2, n)                        # objects the detector never proposed
    misses = hidden + rng.poisson(0.5, n)
    gaps = [{"gaps": int(h + rng.integers(0, 2)), "lidar_clusters": int(h + 5)} for h in hidden]
    uncertainty = rng.random(n)                       # unrelated to misses, as in the real run
    errors = {"misses": misses.astype(float), "recall": rng.random(n), "false_positives": rng.random(n),
              "num_gt": (misses + 3).astype(float)}
    return uncertainty, gaps, errors, emb, groups


def test_report_ranks_an_informative_signal_above_random(tmp_path):
    report = em.build_report(*synthetic(), mining=MINING)
    assert set(report["curves"]) == {"Top-k uncertainty", "Diverse (uncertainty)", "Top-k LiDAR gaps",
                                     "Top-k combined", "Diverse (combined)"}
    assert report["spearman"]["lidar_gaps"]["misses"] > 0.5
    assert abs(report["spearman"]["uncertainty"]["misses"]) < 0.2
    gaps_10 = next(r for r in report["curves"]["Top-k LiDAR gaps"] if r["budget_fraction"] == 0.10)
    assert gaps_10["lift_vs_random"] > 1.5 and gaps_10["method"] > gaps_10["random_p95"]
    for rows in report["curves"].values():
        assert all(r["frames"] == max(1, round(r["budget_fraction"] * 400)) for r in rows)

    md = em.to_markdown(report)
    assert "Top-k LiDAR gaps" in md and "Random (5-95%)" in md
    json.dumps(report)  # must be serialisable
    em.plot_curves(report["curves"], tmp_path / "curve.png")
    assert (tmp_path / "curve.png").stat().st_size > 0


def test_ties_are_not_broken_by_dataset_order():
    unc, gaps, errors, emb, groups = synthetic()
    flat = [{"gaps": 0, "lidar_clusters": 0} for _ in gaps]  # every frame tied
    report = em.build_report(unc, flat, errors, emb, groups, MINING)
    # With dataset-order tie-breaking, the 10% batch would be the first 40 frames = one drive.
    assert report["batch_redundancy"]["Top-k LiDAR gaps"]["unique_scenes"] > 3


def test_track_gaps_add_two_methods():
    unc, gaps, errors, emb, groups = synthetic()
    track = (errors["misses"] > 3).astype(float)            # informative by construction
    report = em.build_report(unc, gaps, errors, emb, groups, MINING, track_gaps=track)
    assert {"Top-k track gaps", "Diverse (track gaps)"} <= set(report["curves"])
    assert report["spearman"]["track_gaps"]["misses"] > 0.3
    assert "track gaps" in em.to_markdown(report)
