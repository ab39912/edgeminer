import math

import numpy as np

from src.evaluation.gt_projection import corners_to_xyxy
from src.evaluation.matching import iou_matrix, match_frame, nuscenes_to_coco


def test_iou_basic():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)


def test_class_map():
    assert nuscenes_to_coco("vehicle.bus.rigid") == 5
    assert nuscenes_to_coco("human.pedestrian.adult") == 0
    assert nuscenes_to_coco("movable_object.trafficcone") is None


def test_perfect_detection():
    gt = np.array([[0, 0, 10, 10], [20, 20, 40, 40]])
    m = match_frame(gt, [2, 0], gt, [2, 0], [0.9, 0.8])
    assert m == {"num_gt": 2, "true_positives": 2, "misses": 0, "false_positives": 0, "recall": 1.0}


def test_wrong_class_and_low_score_are_misses():
    gt = np.array([[0, 0, 10, 10], [20, 20, 40, 40]])
    det = np.array([[0, 0, 10, 10], [20, 20, 40, 40]])
    m = match_frame(gt, [2, 0], det, [7, 0], [0.9, 0.1], score_threshold=0.25)
    # box 1 has the wrong class (truck vs car); box 2 is below the score threshold
    assert m["misses"] == 2 and m["false_positives"] == 1 and m["recall"] == 0.0


def test_one_detection_cannot_match_two_gt():
    gt = np.array([[0, 0, 10, 10], [0, 0, 10, 10]])
    m = match_frame(gt, [2, 2], gt[:1], [2], [0.9])
    assert m["true_positives"] == 1 and m["misses"] == 1


def test_empty_frame_recall_is_nan():
    m = match_frame(np.zeros((0, 4)), [], np.array([[0, 0, 5, 5]]), [2], [0.9])
    assert math.isnan(m["recall"]) and m["false_positives"] == 1


def test_corners_behind_camera_are_ignored():
    corners = np.array([[100, 200, 300], [100, 150, 200]], dtype=float)
    depths = np.array([5.0, 5.0, -1.0])
    assert corners_to_xyxy(corners, depths, 1600, 900) == [100.0, 100.0, 200.0, 150.0]
    assert corners_to_xyxy(corners, np.array([-1.0, -1.0, -1.0]), 1600, 900) is None
