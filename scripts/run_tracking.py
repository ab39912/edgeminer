"""
Track objects through every drive and score the tracker against ground truth.

    python scripts/run_tracking.py --config configs/default.yaml

Writes:
    paths.tracks                       all per-frame tracks and gaps (read by
                                       evaluate_mining.py and make_demo.py)
    <reports>/tracking_metrics.md|json Kalman tracker vs nearest-neighbour baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import add_config_args, load_config  # noqa: E402


def to_markdown(metrics: dict) -> str:
    lines = ["| Tracker | MOTA | Recall | Precision | ID switches | GT objects |",
             "|---|---:|---:|---:|---:|---:|"]
    names = {"kalman": "Kalman (constant velocity)", "baseline": "Nearest neighbour (no motion model)"}
    for key, m in metrics.items():
        lines.append(f"| {names.get(key, key)} | {m['mota']:.3f} | {m['recall']:.3f} | {m['precision']:.3f} "
                     f"| {m['id_switches']} | {m['gt_objects']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    import torch
    from nuscenes.nuscenes import NuScenes

    from src.tracking.pipeline import track_dataset
    from src.tracking.tracker import TrackerConfig

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    d, paths, det = cfg["data"], cfg["paths"], cfg["detector"]

    nusc = NuScenes(version=d["version"], dataroot=d["dataroot"], verbose=False)
    detections = torch.load(paths["detections"], map_location="cpu", weights_only=False)["detections"]
    detections = {k: {"boxes": v["boxes"].tolist() if hasattr(v["boxes"], "tolist") else v["boxes"],
                      "classes": v["classes"].tolist() if hasattr(v["classes"], "tolist") else v["classes"],
                      "confidences": v["confidences"].tolist() if hasattr(v["confidences"], "tolist")
                      else v["confidences"]}
                  for k, v in detections.items()}

    result = track_dataset(nusc, detections, camera=d["camera_channel"],
                           score_threshold=det["match_score_threshold"],
                           min_visibility=det["gt_min_visibility"],
                           tracker_cfg=TrackerConfig(**cfg.get("tracking", {})))

    out = Path(paths["tracks"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    reports = Path(paths["reports"])
    reports.mkdir(parents=True, exist_ok=True)
    gaps = [len(s["gaps"]) for s in result["samples"].values()]
    summary = {**result["metrics"], "gap_frames": sum(g > 0 for g in gaps), "total_gaps": sum(gaps),
               "frames": len(gaps)}
    (reports / "tracking_metrics.json").write_text(json.dumps(summary, indent=2))
    md = to_markdown(result["metrics"]) + (
        f"\nTrack gaps: {summary['total_gaps']} in {summary['gap_frames']} of {summary['frames']} frames\n")
    (reports / "tracking_metrics.md").write_text(md)
    print(md)
    print(f"Wrote {out} and {reports / 'tracking_metrics.md'}")


if __name__ == "__main__":
    main()
