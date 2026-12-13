import numpy as np
import pytest

from src.tracking.lift import ego_to_global, global_to_ego, lift_box, lift_frame, quat_to_matrix
from src.tracking.tracker import TrackerConfig, evaluate_tracking, find_gaps, run_sequence

# ---------- lifting ----------

def test_quaternion_rotation_and_round_trip():
    yaw90 = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]        # (w, x, y, z)
    np.testing.assert_allclose(quat_to_matrix(yaw90) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    pose = {"rotation": yaw90, "translation": [10, 20, 0]}
    p = np.array([[1.0], [2.0], [0.5]])
    np.testing.assert_allclose(ego_to_global(p, pose)[:, 0], [8, 21, 0.5], atol=1e-12)
    np.testing.assert_allclose(global_to_ego(ego_to_global(p, pose), pose), p, atol=1e-12)


def test_lift_box_picks_object_not_background():
    rng = np.random.default_rng(0)
    car = np.vstack([rng.uniform(9.5, 10.5, 40), rng.uniform(-1, 1, 40), rng.uniform(0.3, 1.5, 40)])
    wall = np.vstack([rng.uniform(30, 31, 80), rng.uniform(-3, 3, 80), rng.uniform(0.3, 2.5, 80)])
    pts = np.hstack([car, wall])
    uv = np.vstack([rng.uniform(420, 580, 120), rng.uniform(420, 580, 120)])  # all inside the box
    c = lift_box(pts, uv, np.ones(120, bool), [400, 400, 600, 600])
    assert c is not None and 9.4 < c[0] < 10.6


def test_lift_box_needs_lidar_support():
    pts = np.array([[10.0], [0.0], [1.0]])
    assert lift_box(pts, np.array([[500.0], [500.0]]), np.ones(1, bool), [400, 400, 600, 600]) is None


def test_lift_frame_skips_low_scores():
    pts = np.tile(np.array([[10.0], [0.0], [1.0]]), (1, 10))
    uv = np.full((2, 10), 500.0)
    pose = {"rotation": [1, 0, 0, 0], "translation": [100, 0, 0]}
    out = lift_frame(pts, uv, np.ones(10, bool), [[400, 400, 600, 600]] * 2, [2, 2], [0.9, 0.1], pose)
    assert len(out) == 1 and out[0]["det_index"] == 0
    np.testing.assert_allclose(out[0]["xyz_global"], [110, 0, 1])


# ---------- tracking ----------

def drive(speed=15.0, n=10, miss_at=(), cls=2, y=0.0, start=0.0):
    """One object moving along x at `speed` m/s, keyframes every 0.5 s."""
    frames = []
    for k in range(n):
        dets = [] if k in miss_at else [{"xyz_global": [start + speed * 0.5 * k, y, 1.0], "cls": cls, "det_index": 0}]
        frames.append({"timestamp": int(k * 0.5e6), "detections": dets})
    return frames


def ids_of_matched(records):
    return [r["track_id"] for recs in records for r in recs if r["matched"]]


def test_kalman_keeps_one_id_for_a_fast_car():
    recs = run_sequence(drive(speed=15.0))
    assert len(set(ids_of_matched(recs))) == 1


def test_baseline_loses_a_fast_car():
    # 7.5 m per keyframe is beyond the baseline's 4 m gate.
    recs = run_sequence(drive(speed=15.0), TrackerConfig(use_motion=False))
    assert len(set(ids_of_matched(recs))) > 1


def test_missed_detection_becomes_a_gap_at_the_predicted_position():
    recs = run_sequence(drive(speed=10.0, miss_at=(5,)))
    gaps = find_gaps(recs)
    assert [len(g) for g in gaps] == [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    assert gaps[5][0]["xy"][0] == pytest.approx(25.0, abs=1.5)
    assert len(set(ids_of_matched(recs))) == 1            # same track before and after


def test_object_that_leaves_is_not_a_gap():
    recs = run_sequence(drive(speed=10.0, n=6) + [{"timestamp": int(k * 0.5e6), "detections": []} for k in range(6, 10)])
    assert sum(len(g) for g in find_gaps(recs)) == 0


def test_car_truck_label_flip_keeps_track():
    frames = drive(speed=5.0)
    frames[4]["detections"][0]["cls"] = 7
    assert len(set(ids_of_matched(run_sequence(frames)))) == 1


def test_two_objects_do_not_swap():
    a, b = drive(speed=8.0, y=0.0), drive(speed=8.0, y=6.0)
    frames = [{"timestamp": fa["timestamp"], "detections": fa["detections"] + fb["detections"]} for fa, fb in zip(a, b)]
    recs = run_sequence(frames)
    by_y = {}
    for f in recs:
        for r in f:
            if r["matched"]:
                by_y.setdefault(round(r["xy"][1]), set()).add(r["track_id"])
    assert all(len(v) == 1 for v in by_y.values()) and len(by_y) == 2


# ---------- evaluation ----------

def test_evaluate_tracking_counts_id_switch():
    frames = [
        {"tracks": [(1, (0, 0), "vehicle")], "gt": [("g", (0.5, 0), "vehicle")]},
        {"tracks": [(2, (5, 0), "vehicle")], "gt": [("g", (5.2, 0), "vehicle")]},   # same object, new id
        {"tracks": [], "gt": [("g", (10, 0), "vehicle")]},                          # missed
        {"tracks": [(3, (50, 0), "vehicle")], "gt": []},                            # false positive
    ]
    m = evaluate_tracking(frames)
    assert (m["true_positives"], m["false_negatives"], m["false_positives"], m["id_switches"]) == (2, 1, 1, 1)
    assert m["mota"] == pytest.approx(1 - 3 / 3)
