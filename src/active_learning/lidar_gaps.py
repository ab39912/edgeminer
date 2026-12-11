"""
LiDAR gaps: objects the LiDAR sees that the camera detector did not report.

Confidence-based uncertainty only scores detections that exist, so it cannot
see objects the detector never proposed. Those are most of the misses in
crowded frames. This module looks for them directly:

    1. Take the LiDAR sweep in the ego frame and drop ground and overhead points.
    2. Group the remaining points into objects with a bird's-eye-view grid
       and connected components.
    3. Project each object's points into the camera image.
    4. An object counts as "explained" if most of its projected points fall
       inside a detection box; otherwise it is a gap.

A frame's gap count is a cheap, label-free proxy for missed objects.

The geometry helpers are pure NumPy/SciPy and unit-tested on synthetic clouds;
`lidar_points_for_camera` is the only function that needs the nuScenes devkit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class GapConfig:
    z_min: float = 0.3          # metres above the ego frame origin (ground level); below = ground
    z_max: float = 2.5          # above = overhead (trees, signs, bridges)
    max_range: float = 50.0     # metres from the ego vehicle
    min_depth: float = 1.0      # metres in front of the camera
    cell: float = 0.4           # BEV grid cell size in metres
    min_points: int = 8         # smaller clusters are treated as noise
    min_image_points: int = 5   # clusters with fewer points inside the image are ignored
    max_extent: float = 12.0    # wider clusters are walls / buildings, not objects
    covered_fraction: float = 0.5  # share of a cluster's image points that must be inside a box
    score_threshold: float = 0.25  # detections below this do not explain a cluster


def filter_points(points_ego: np.ndarray, cfg: GapConfig) -> np.ndarray:
    """Boolean mask of non-ground, non-overhead points within range. points_ego: (3, N)."""
    x, y, z = points_ego
    rng = np.hypot(x, y)
    return (z > cfg.z_min) & (z < cfg.z_max) & (rng < cfg.max_range)


def cluster_bev(xy: np.ndarray, cfg: GapConfig) -> np.ndarray:
    """
    Label points by connected components on a bird's-eye-view occupancy grid.

    xy: (2, N) ground-plane coordinates. Returns (N,) int labels, -1 for points
    in clusters that are too small or too large to be a road user.
    """
    n = xy.shape[1]
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels
    ij = np.floor(xy / cfg.cell).astype(np.int64)
    ij -= ij.min(axis=1, keepdims=True)
    grid = np.zeros(ij.max(axis=1) + 1, dtype=bool)
    grid[ij[0], ij[1]] = True
    comp, _ = ndimage.label(grid, structure=np.ones((3, 3), dtype=bool))
    point_comp = comp[ij[0], ij[1]]

    next_id = 0
    for c in np.unique(point_comp):
        idx = np.flatnonzero(point_comp == c)
        if len(idx) < cfg.min_points:
            continue
        extent = xy[:, idx].max(axis=1) - xy[:, idx].min(axis=1)
        if extent.max() > cfg.max_extent:
            continue
        labels[idx] = next_id
        next_id += 1
    return labels


def points_in_boxes(uv: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(N,) mask: is each image point (2, N) inside any xyxy box (B, 4)?"""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if boxes.shape[0] == 0 or uv.shape[1] == 0:
        return np.zeros(uv.shape[1], dtype=bool)
    u, v = uv[0][:, None], uv[1][:, None]
    inside = (u >= boxes[:, 0]) & (u <= boxes[:, 2]) & (v >= boxes[:, 1]) & (v <= boxes[:, 3])
    return inside.any(axis=1)


def frame_gaps(
    points_ego: np.ndarray,
    uv: np.ndarray,
    in_image: np.ndarray,
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    cfg: GapConfig | None = None,
) -> dict:
    """
    Count LiDAR objects in view that no detection explains.

    Args:
        points_ego: (3, N) points in the ego frame
        uv: (2, N) pixel coordinates of the same points (any value where not in_image)
        in_image: (N,) True where the point projects inside the image with positive depth
        det_boxes, det_scores: detector output for this frame (xyxy, pixels)
    """
    cfg = cfg or GapConfig()
    keep = filter_points(points_ego, cfg) & in_image
    pts, uv = points_ego[:, keep], uv[:, keep]
    labels = cluster_bev(pts[:2], cfg)

    scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)
    boxes = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)[scores >= cfg.score_threshold]
    covered = points_in_boxes(uv, boxes)

    n_clusters = n_gaps = gap_points = 0
    nearest_gap = float("inf")
    for c in range(labels.max() + 1 if labels.size else 0):
        idx = labels == c
        if idx.sum() < cfg.min_image_points:
            continue
        n_clusters += 1
        if covered[idx].mean() < cfg.covered_fraction:
            n_gaps += 1
            gap_points += int(idx.sum())
            nearest_gap = min(nearest_gap, float(np.hypot(*pts[:2, idx].mean(axis=1))))
    return {
        "lidar_clusters": n_clusters,
        "gaps": n_gaps,
        "gap_points": gap_points,
        "gap_fraction": n_gaps / n_clusters if n_clusters else 0.0,
        "nearest_gap_m": nearest_gap if n_gaps else None,
    }


def lidar_points_for_camera(nusc, sample_token: str, camera_channel: str = "CAM_FRONT",
                            min_depth: float = 1.0):
    """
    LiDAR sweep of a sample in the ego frame, plus its projection into the camera.

    Returns (points_ego (3, N), uv (2, N), in_image (N,)). Uses the full
    calibration chain: lidar -> ego(lidar time) -> global -> ego(camera time) -> camera.
    """
    from nuscenes.utils.data_classes import LidarPointCloud
    from nuscenes.utils.geometry_utils import transform_matrix, view_points
    from pyquaternion import Quaternion

    sample = nusc.get("sample", sample_token)
    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    cam_sd = nusc.get("sample_data", sample["data"][camera_channel])
    pc = LidarPointCloud.from_file(f"{nusc.dataroot}/{lidar_sd['filename']}")
    pts = np.vstack([pc.points[:3], np.ones(pc.points.shape[1])])

    def T(record, inverse=False):
        return transform_matrix(record["translation"], Quaternion(record["rotation"]), inverse=inverse)

    lidar_cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])
    cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
    lidar_pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    cam_pose = nusc.get("ego_pose", cam_sd["ego_pose_token"])

    ego = T(lidar_cs) @ pts
    cam = T(cam_cs, inverse=True) @ T(cam_pose, inverse=True) @ T(lidar_pose) @ ego

    depth = cam[2]
    with np.errstate(divide="ignore", invalid="ignore"):  # points behind the camera
        uv = view_points(cam[:3], np.array(cam_cs["camera_intrinsic"]), normalize=True)[:2]
    w, h = cam_sd.get("width", 1600), cam_sd.get("height", 900)
    in_image = (depth > min_depth) & (uv[0] >= 0) & (uv[0] < w) & (uv[1] >= 0) & (uv[1] < h)
    return ego[:3], uv, in_image
