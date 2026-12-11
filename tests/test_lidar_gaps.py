import numpy as np

from src.active_learning.lidar_gaps import GapConfig, cluster_bev, filter_points, frame_gaps, points_in_boxes


def blob(center_xy, n=60, size=1.0, z=1.0, seed=0):
    """A car-sized clump of points standing above the ground."""
    rng = np.random.default_rng(seed)
    xy = np.asarray(center_xy, float)[:, None] + rng.uniform(-size / 2, size / 2, (2, n))
    zz = np.full((1, n), z) + rng.uniform(-0.3, 0.3, (1, n))
    return np.vstack([xy, zz])


def to_image(points, u_center, v_center=450.0):
    """Fake projection: every point of a blob lands around one pixel location."""
    n = points.shape[1]
    rng = np.random.default_rng(1)
    return np.vstack([u_center + rng.uniform(-20, 20, n), v_center + rng.uniform(-20, 20, n)])


def scene():
    a, b = blob((10, -2), seed=1), blob((20, 4), seed=2)
    ground = np.vstack([np.random.default_rng(3).uniform(0, 30, (2, 300)), np.zeros((1, 300))])
    pts = np.hstack([a, b, ground])
    uv = np.hstack([to_image(a, 400), to_image(b, 1200), np.full((2, 300), 800.0)])
    return pts, uv, np.ones(pts.shape[1], dtype=bool)


def test_ground_and_overhead_are_removed():
    pts = np.array([[5, 5, 5, 80], [0, 0, 0, 0], [0.0, 1.0, 4.0, 1.0]])
    np.testing.assert_array_equal(filter_points(pts, GapConfig()), [False, True, False, False])


def test_two_separate_objects_become_two_clusters():
    a, b = blob((10, -2), seed=1), blob((20, 4), seed=2)
    labels = cluster_bev(np.hstack([a, b])[:2], GapConfig())
    assert len(set(labels[:60])) == 1 and len(set(labels[60:])) == 1
    assert labels[0] != labels[60] and (labels >= 0).all()


def test_small_and_wall_like_clusters_are_dropped():
    cfg = GapConfig()
    tiny = blob((5, 0), n=3)
    wall = np.vstack([np.linspace(0, 30, 400), np.full(400, 8.0), np.ones(400)])
    labels = cluster_bev(np.hstack([tiny, wall])[:2], cfg)
    assert (labels == -1).all()


def test_points_in_boxes():
    uv = np.array([[5, 50], [5, 50]], float)
    np.testing.assert_array_equal(points_in_boxes(uv, [[0, 0, 10, 10]]), [True, False])
    assert not points_in_boxes(uv, np.zeros((0, 4))).any()


def test_undetected_object_is_a_gap():
    pts, uv, in_img = scene()
    # Detector found the object at u~400 but not the one at u~1200.
    out = frame_gaps(pts, uv, in_img, det_boxes=[[350, 400, 450, 500]], det_scores=[0.9])
    assert out["lidar_clusters"] == 2 and out["gaps"] == 1
    assert 15 < out["nearest_gap_m"] < 25


def test_low_confidence_detection_does_not_explain_a_cluster():
    pts, uv, in_img = scene()
    boxes = [[350, 400, 450, 500], [1150, 400, 1250, 500]]
    assert frame_gaps(pts, uv, in_img, boxes, [0.9, 0.9])["gaps"] == 0
    assert frame_gaps(pts, uv, in_img, boxes, [0.9, 0.1])["gaps"] == 1


def test_points_outside_image_are_ignored():
    pts, uv, _ = scene()
    out = frame_gaps(pts, uv, np.zeros(pts.shape[1], dtype=bool), [], [])
    assert out == {"lidar_clusters": 0, "gaps": 0, "gap_points": 0, "gap_fraction": 0.0, "nearest_gap_m": None}
