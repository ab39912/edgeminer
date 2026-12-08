"""
2D detection-vs-ground-truth matching (pure NumPy, no framework dependency).

Used to measure how badly the detector actually does on each frame, so the
uncertainty score can be checked against reality instead of being trusted blindly.
"""

from __future__ import annotations

import numpy as np

# nuScenes category prefix -> COCO class id used by the YOLO detector.
# Categories with no sensible COCO counterpart (barrier, traffic cone, trailer,
# debris, animals) are left out, so the detector is not penalised for them.
NUSCENES_TO_COCO = {
    "human.pedestrian": 0,               # person
    "vehicle.bicycle": 1,                # bicycle
    "vehicle.car": 2,                    # car
    "vehicle.emergency": 2,              # police / ambulance -> car
    "vehicle.motorcycle": 3,             # motorcycle
    "vehicle.bus": 5,                    # bus
    "vehicle.truck": 7,                  # truck
    "vehicle.construction": 7,           # construction vehicle -> truck
}


def nuscenes_to_coco(category_name: str) -> int | None:
    """Map a nuScenes category name (e.g. 'vehicle.bus.rigid') to a COCO id, or None."""
    for prefix, coco_id in NUSCENES_TO_COCO.items():
        if category_name.startswith(prefix):
            return coco_id
    return None


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) xyxy boxes -> (N, M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match_frame(
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    det_boxes: np.ndarray,
    det_classes: np.ndarray,
    det_scores: np.ndarray,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.25,
) -> dict[str, float]:
    """
    Greedy, class-aware matching of detections to GT boxes for one frame.

    Detections are processed in descending score order; each claims the unmatched
    GT box of the same class with the highest IoU above `iou_threshold`.

    Returns misses (false negatives), false positives, true positives, GT count,
    and per-frame recall (NaN when the frame has no GT).
    """
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    gt_classes = np.asarray(gt_classes).reshape(-1)
    det_boxes = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
    det_classes = np.asarray(det_classes).reshape(-1)
    det_scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)

    keep = det_scores >= score_threshold
    det_boxes, det_classes, det_scores = det_boxes[keep], det_classes[keep], det_scores[keep]
    order = np.argsort(-det_scores, kind="stable")

    ious = iou_matrix(det_boxes, gt_boxes)
    gt_taken = np.zeros(len(gt_boxes), dtype=bool)
    tp = 0
    for d in order:
        candidates = (~gt_taken) & (gt_classes == det_classes[d]) & (ious[d] >= iou_threshold)
        if candidates.any():
            g = int(np.argmax(np.where(candidates, ious[d], -1.0)))
            gt_taken[g] = True
            tp += 1

    n_gt = len(gt_boxes)
    return {
        "num_gt": n_gt,
        "true_positives": tp,
        "misses": n_gt - tp,
        "false_positives": len(det_boxes) - tp,
        "recall": tp / n_gt if n_gt else float("nan"),
    }
