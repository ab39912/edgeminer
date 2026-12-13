"""
Run lifting + tracking over every drive in a nuScenes split (needs the devkit).

Output per sample token: lifted detections, track records from the Kalman
tracker and the nearest-neighbour baseline, track gaps, and ground-truth
objects in view, so that metrics, mining and the demo all read one file.
"""

from __future__ import annotations

from src.active_learning.lidar_gaps import lidar_points_for_camera
from src.evaluation.matching import nuscenes_to_coco
from src.tracking.lift import lift_frame
from src.tracking.tracker import TrackerConfig, class_group, evaluate_tracking, find_gaps, run_sequence


def scene_sample_tokens(nusc, scene: dict) -> list:
    tokens, tok = [], scene["first_sample_token"]
    while tok:
        tokens.append(tok)
        tok = nusc.get("sample", tok)["next"]
    return tokens


def gt_in_camera(nusc, sample_token: str, camera: str = "CAM_FRONT", min_visibility: int = 2) -> list:
    """Annotated objects visible in the camera: (instance_token, (x, y) global, group)."""
    from nuscenes.utils.geometry_utils import BoxVisibility

    cam_token = nusc.get("sample", sample_token)["data"][camera]
    _, boxes, _ = nusc.get_sample_data(cam_token, box_vis_level=BoxVisibility.ANY)
    out = []
    for b in boxes:
        coco = nuscenes_to_coco(b.name)
        if coco is None:
            continue
        ann = nusc.get("sample_annotation", b.token)
        if int(ann["visibility_token"]) < min_visibility:
            continue
        out.append((ann["instance_token"], tuple(ann["translation"][:2]), class_group(coco)))
    return out


def track_dataset(nusc, detections: dict, camera: str = "CAM_FRONT", score_threshold: float = 0.25,
                  min_visibility: int = 2, tracker_cfg: TrackerConfig | None = None,
                  scene_names=None) -> dict:
    kalman_cfg = tracker_cfg or TrackerConfig()
    baseline_cfg = TrackerConfig(use_motion=False, min_hits=kalman_cfg.min_hits,
                                 max_misses=kalman_cfg.max_misses)
    per_sample, eval_frames = {}, {"kalman": [], "baseline": []}

    for scene in nusc.scene:
        if scene_names and scene["name"] not in scene_names:
            continue
        tokens = scene_sample_tokens(nusc, scene)
        frames = []
        for tok in tokens:
            sample = nusc.get("sample", tok)
            lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
            pts, uv, in_img = lidar_points_for_camera(nusc, tok, camera)
            d = detections[tok]
            lifted = lift_frame(pts, uv, in_img, d["boxes"], d["classes"], d["confidences"], pose,
                                score_threshold=score_threshold)
            frames.append({"timestamp": sample["timestamp"], "detections": lifted,
                           "ego_pose": {"translation": pose["translation"], "rotation": pose["rotation"]}})

        results = {"kalman": run_sequence(frames, kalman_cfg), "baseline": run_sequence(frames, baseline_cfg)}
        gaps = find_gaps(results["kalman"])
        for k, tok in enumerate(tokens):
            gt = gt_in_camera(nusc, tok, camera, min_visibility)
            for name, recs in results.items():
                out_tracks = [(r["track_id"], tuple(r["xy"]), r["group"])
                              for r in recs[k] if r["matched"] and r["confirmed"]]
                eval_frames[name].append({"tracks": out_tracks, "gt": gt})
            per_sample[tok] = {
                "scene": scene["name"], "index": k, "timestamp": frames[k]["timestamp"],
                "ego_pose": frames[k]["ego_pose"], "lifted": frames[k]["detections"],
                "tracks": results["kalman"][k], "gaps": gaps[k],
                "gt": [{"instance": g[0], "xy": list(g[1]), "group": g[2]} for g in gt],
            }

    metrics = {name: evaluate_tracking(f) for name, f in eval_frames.items()}
    return {"samples": per_sample, "metrics": metrics,
            "config": {"kalman": vars(kalman_cfg), "baseline": vars(baseline_cfg),
                       "score_threshold": score_threshold, "min_visibility": min_visibility}}
