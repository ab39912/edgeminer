"""
Rendering for the tracking demo: camera view + bird's-eye view, one frame at a time.

Pure OpenCV/NumPy so it can be tested on synthetic frames; scripts/make_demo.py
feeds it real nuScenes images and the output of scripts/run_tracking.py.
"""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from src.tracking.lift import global_to_ego, quat_to_matrix

GROUP_LABEL = {"vehicle": "vehicle", "person": "person", "two_wheeler": "bike"}
MISS_COLOR = (40, 40, 235)        # BGR red
TEXT = (245, 245, 245)
PANEL_BG = (28, 28, 30)


def track_color(track_id: int) -> tuple:
    """Stable, well-separated colour per track id (golden-ratio hue steps), BGR.

    Hues are drawn from the range 0.10-0.85 so no track is red, which is
    reserved for missed objects.
    """
    h = 0.10 + ((track_id * 0.618033988749895) % 1.0) * 0.75
    r, g, b = colorsys.hsv_to_rgb(h, 0.70, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def project_global(xyz_global: np.ndarray, ego_pose: dict, cam_calib: dict, intrinsic) -> tuple:
    """(3, N) global points -> pixel coords (2, N) and depth (N,) in the camera."""
    ego = global_to_ego(np.asarray(xyz_global, dtype=np.float64).reshape(3, -1), ego_pose)
    R = quat_to_matrix(cam_calib["rotation"])
    t = np.asarray(cam_calib["translation"], dtype=np.float64)[:, None]
    cam = R.T @ (ego - t)
    K = np.asarray(intrinsic, dtype=np.float64)
    depth = cam[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (K @ cam)[:2] / depth
    return uv, depth


def _label(img, text, org, color, scale=0.95, thickness=2):
    """Filled tag above a box. Sizes are for 1600 px camera frames, which are shrunk ~0.6x later."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = int(org[0]), int(org[1])
    y = max(y, h + 8)
    cv2.rectangle(img, (x, y - h - 10), (x + w + 10, y + base - 2), color, -1, cv2.LINE_AA)
    cv2.putText(img, text, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thickness, cv2.LINE_AA)


def _dashed_rect(img, p1, p2, color, thickness=2, dash=10):
    (x1, y1), (x2, y2) = p1, p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for s in range(0, length, dash * 2):
            e = min(s + dash, length)
            pa = (int(a[0] + (b[0] - a[0]) * s / max(length, 1)), int(a[1] + (b[1] - a[1]) * s / max(length, 1)))
            pb = (int(a[0] + (b[0] - a[0]) * e / max(length, 1)), int(a[1] + (b[1] - a[1]) * e / max(length, 1)))
            cv2.line(img, pa, pb, color, thickness, cv2.LINE_AA)


def draw_camera(img: np.ndarray, tracked: list, missed: list) -> np.ndarray:
    """
    tracked: [{"track_id", "group", "box": [x1, y1, x2, y2], "confirmed"}]
    missed:  [{"track_id", "group", "uv": (u, v), "depth"}]  predicted positions of undetected objects
    """
    out = img.copy()
    for t in tracked:
        x1, y1, x2, y2 = (int(round(v)) for v in t["box"])
        if not t["confirmed"]:
            cv2.rectangle(out, (x1, y1), (x2, y2), (150, 150, 150), 1, cv2.LINE_AA)
            continue
        c = track_color(t["track_id"])
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 4, cv2.LINE_AA)
        _label(out, f"#{t['track_id']} {GROUP_LABEL.get(t['group'], t['group'])}", (x1, y1), c)
    h, w = out.shape[:2]
    for m in missed:
        u, v = m["uv"]
        if not (0 <= u < w and 0 <= v < h) or m["depth"] <= 1:
            continue
        half = int(np.clip(1800 / m["depth"], 14, 220))
        p1, p2 = (int(u - half), int(v - half)), (int(u + half), int(v + half))
        _dashed_rect(out, p1, p2, MISS_COLOR, 5, dash=14)
        _label(out, f"MISSED #{m['track_id']}", (p1[0], p1[1]), MISS_COLOR)
    return out


def draw_bev(size: int, trails: dict, current: dict, missed_xy: list,
             forward_m: float = 50.0, fov_deg: float = 70.0) -> np.ndarray:
    """
    Bird's-eye view centred on the ego car, forward = up.

    trails:  {track_id: [(x, y), ...]} ego-frame history (oldest first)
    current: {track_id: (x, y)} ego-frame positions in this frame
    missed_xy: [(track_id, x, y)] predicted positions of undetected objects
    """
    img = np.full((size, size, 3), PANEL_BG, dtype=np.uint8)
    s = (size - 110) / forward_m
    ox, oy = size // 2, size - 50

    def px(x, y):  # ego x forward, y left
        return int(round(ox - y * s)), int(round(oy - x * s))

    for r in range(10, int(forward_m) + 1, 10):
        cv2.circle(img, (ox, oy), int(r * s), (60, 60, 64), 1, cv2.LINE_AA)
        cv2.putText(img, f"{r} m", (ox + 6, oy - int(r * s) + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (130, 130, 136), 1, cv2.LINE_AA)
    half = np.radians(fov_deg / 2)
    for sign in (-1, 1):
        cv2.line(img, (ox, oy), px(forward_m * np.cos(half), sign * forward_m * np.sin(half)),
                 (80, 80, 86), 1, cv2.LINE_AA)
    tri = np.array([px(3.0, 0), px(-1.0, 1.6), px(-1.0, -1.6)], dtype=np.int32)
    cv2.fillPoly(img, [tri], (235, 235, 235), cv2.LINE_AA)

    for tid, pts in trails.items():
        if len(pts) > 1:
            cv2.polylines(img, [np.array([px(*p) for p in pts], np.int32)], False,
                          track_color(tid), 4, cv2.LINE_AA)
    for tid, (x, y) in current.items():
        cv2.circle(img, px(x, y), 10, track_color(tid), -1, cv2.LINE_AA)
        cv2.putText(img, f"#{tid}", (px(x, y)[0] + 14, px(x, y)[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    track_color(tid), 2, cv2.LINE_AA)
    for tid, x, y in missed_xy:
        cx, cy = px(x, y)
        cv2.line(img, (cx - 13, cy - 13), (cx + 13, cy + 13), MISS_COLOR, 5, cv2.LINE_AA)
        cv2.line(img, (cx - 13, cy + 13), (cx + 13, cy - 13), MISS_COLOR, 5, cv2.LINE_AA)
        cv2.putText(img, f"#{tid}", (cx + 18, cy + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.75, MISS_COLOR, 2, cv2.LINE_AA)
    cv2.putText(img, "Bird's-eye view (ego car at bottom, forward = up)", (16, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.85, TEXT, 2, cv2.LINE_AA)
    return img


def compose(camera: np.ndarray, bev: np.ndarray, header: str, footer: str, height: int = 540) -> np.ndarray:
    """Camera (resized to `height`) beside the BEV panel, with header and footer bars."""
    cam = cv2.resize(camera, (int(camera.shape[1] * height / camera.shape[0]), height), interpolation=cv2.INTER_AREA)
    bev = cv2.resize(bev, (height, height), interpolation=cv2.INTER_AREA)
    body = np.hstack([cam, bev])
    bar = 34
    top = np.full((bar, body.shape[1], 3), PANEL_BG, np.uint8)
    bot = np.full((bar, body.shape[1], 3), PANEL_BG, np.uint8)
    cv2.putText(top, header, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TEXT, 1, cv2.LINE_AA)
    cv2.putText(bot, footer, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 196), 1, cv2.LINE_AA)
    return np.vstack([top, body, bot])


def ego_xy(xy_global, z: float, ego_pose: dict) -> tuple:
    p = global_to_ego(np.array([[xy_global[0]], [xy_global[1]], [z]]), ego_pose)
    return float(p[0, 0]), float(p[1, 0])
