"""
Lift 2D camera detections to 3D positions using LiDAR.

The detector is a 2D COCO model, so it gives boxes in pixels, not positions in
the world. For each box we take the LiDAR points that project inside it, keep
the nearest surface (the object, not the background behind it), and use their
centre as the object's position. Positions are then moved into the global
frame so that tracking is not confused by the ego vehicle's own motion.
"""

from __future__ import annotations

import numpy as np


def quat_to_matrix(q) -> np.ndarray:
    """Rotation matrix from a (w, x, y, z) quaternion, as nuScenes stores them."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def ego_to_global(points_ego: np.ndarray, ego_pose: dict) -> np.ndarray:
    """(3, N) ego-frame points -> global frame, given a nuScenes ego_pose record."""
    R = quat_to_matrix(ego_pose["rotation"])
    t = np.asarray(ego_pose["translation"], dtype=np.float64)[:, None]
    return R @ points_ego + t


def global_to_ego(points_global: np.ndarray, ego_pose: dict) -> np.ndarray:
    R = quat_to_matrix(ego_pose["rotation"])
    t = np.asarray(ego_pose["translation"], dtype=np.float64)[:, None]
    return R.T @ (points_global - t)


def lift_box(
    points_ego: np.ndarray,
    uv: np.ndarray,
    in_image: np.ndarray,
    box,
    min_points: int = 3,
    depth_window: float = 1.5,
    shrink: float = 0.15,
):
    """
    3D centre (ego frame) of the object inside one 2D box, or None.

    The box is shrunk by `shrink` on each side so edge points from neighbouring
    objects are dropped. Of the remaining points, only those within
    `depth_window` metres of the nearest 20th-percentile range are kept, which
    separates the object from whatever is behind it.
    """
    x1, y1, x2, y2 = [float(v) for v in box]
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    inside = (
        in_image
        & (uv[0] >= x1 + dx) & (uv[0] <= x2 - dx)
        & (uv[1] >= y1 + dy) & (uv[1] <= y2 - dy)
    )
    pts = points_ego[:, inside]
    if pts.shape[1] < min_points:
        return None
    rng = np.hypot(pts[0], pts[1])
    near = rng <= np.percentile(rng, 20) + depth_window
    if near.sum() < min_points:
        return None
    return np.median(pts[:, near], axis=1)


def lift_frame(points_ego, uv, in_image, det_boxes, det_classes, det_scores, ego_pose,
               score_threshold: float = 0.25, **lift_kwargs) -> list:
    """
    Lift every detection above `score_threshold` in one frame.

    Returns a list of dicts: det_index, cls, score, box, xyz_ego, xyz_global.
    Detections without enough LiDAR support are skipped.
    """
    out = []
    scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)
    boxes = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
    classes = np.asarray(det_classes).reshape(-1)
    for i in np.flatnonzero(scores >= score_threshold):
        c = lift_box(points_ego, uv, in_image, boxes[i], **lift_kwargs)
        if c is None:
            continue
        g = ego_to_global(c[:, None], ego_pose)[:, 0]
        out.append({"det_index": int(i), "cls": int(classes[i]), "score": float(scores[i]),
                    "box": boxes[i].tolist(), "xyz_ego": c.tolist(), "xyz_global": g.tolist()})
    return out
