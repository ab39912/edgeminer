"""
Project nuScenes 3D ground-truth boxes into a camera image as 2D xyxy boxes.

The detector is a 2D COCO model, so we compare it against the tight 2D rectangle
around each projected 3D box. Heavily occluded objects are dropped using the
nuScenes visibility rating, so the detector is not blamed for objects a human
could barely see either.
"""

from __future__ import annotations

import numpy as np

from src.evaluation.matching import nuscenes_to_coco

IMAGE_W, IMAGE_H = 1600, 900


def corners_to_xyxy(corners_2d: np.ndarray, depths: np.ndarray, width: int, height: int,
                    min_depth: float = 0.1, min_size: float = 4.0):
    """Tight 2D box from projected corners in front of the camera, clipped to the image."""
    front = depths > min_depth
    if not front.any():
        return None
    xs, ys = corners_2d[0, front], corners_2d[1, front]
    x1, y1 = np.clip(xs.min(), 0, width), np.clip(ys.min(), 0, height)
    x2, y2 = np.clip(xs.max(), 0, width), np.clip(ys.max(), 0, height)
    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None
    return [float(x1), float(y1), float(x2), float(y2)]


def project_sample_gt(nusc, sample_token: str, camera_channel: str = "CAM_FRONT",
                      min_visibility: int = 2) -> dict[str, np.ndarray]:
    """
    Returns {"boxes": (G, 4) xyxy, "classes": (G,) COCO ids, "categories": list[str]}
    for every annotated object visible in the camera with a COCO counterpart.
    """
    from nuscenes.utils.geometry_utils import BoxVisibility, view_points

    sample = nusc.get("sample", sample_token)
    cam_token = sample["data"][camera_channel]
    _, boxes, intrinsic = nusc.get_sample_data(cam_token, box_vis_level=BoxVisibility.ANY)
    cam = nusc.get("sample_data", cam_token)
    width, height = cam.get("width", IMAGE_W), cam.get("height", IMAGE_H)

    out_boxes, out_classes, out_cats = [], [], []
    for box in boxes:
        coco_id = nuscenes_to_coco(box.name)
        if coco_id is None:
            continue
        ann = nusc.get("sample_annotation", box.token)
        if int(ann["visibility_token"]) < min_visibility:
            continue
        corners = box.corners()                                   # (3, 8) in camera frame
        projected = view_points(corners, np.array(intrinsic), normalize=True)
        xyxy = corners_to_xyxy(projected, corners[2], width, height)
        if xyxy is None:
            continue
        out_boxes.append(xyxy)
        out_classes.append(coco_id)
        out_cats.append(box.name)

    return {
        "boxes": np.array(out_boxes, dtype=np.float64).reshape(-1, 4),
        "classes": np.array(out_classes, dtype=np.int64),
        "categories": out_cats,
    }
