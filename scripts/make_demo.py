"""
Render the tracking demo video for one drive: camera + bird's-eye view.

    python scripts/make_demo.py --config configs/default.yaml              # drive with the most track gaps
    python scripts/make_demo.py --scene scene-0103 --width 960

Needs scripts/run_tracking.py to have run. Writes <reports>/demo/<scene>.mp4 and
<scene>.gif (the GIF is sized for the README). Images are from nuScenes
(CC BY-NC-SA 4.0); keep the attribution when you publish the video.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import add_config_args, load_config  # noqa: E402

ATTRIBUTION = "nuScenes (CC BY-NC-SA 4.0)"


def pick_scene(samples: dict) -> str:
    by_scene: dict = {}
    for s in samples.values():
        by_scene[s["scene"]] = by_scene.get(s["scene"], 0) + len(s["gaps"])
    return max(by_scene, key=by_scene.get)


def main() -> None:
    import cv2
    from nuscenes.nuscenes import NuScenes

    from src.tracking.demo import compose, draw_bev, draw_camera, ego_xy, project_global

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--scene", default="auto", help="scene name, or 'auto' for the one with most track gaps")
    parser.add_argument("--fps", type=float, default=4.0, help="playback speed (keyframes are 2 Hz)")
    parser.add_argument("--width", type=int, default=960, help="GIF width in pixels")
    parser.add_argument("--trail", type=int, default=8, help="keyframes of history in the bird's-eye view")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    d, paths = cfg["data"], cfg["paths"]

    data = json.loads(Path(paths["tracks"]).read_text())
    samples = data["samples"]
    scene = pick_scene(samples) if args.scene == "auto" else args.scene
    frames = sorted((s for s in samples.values() if s["scene"] == scene), key=lambda s: s["index"])
    token_of = {(s["scene"], s["index"]): t for t, s in samples.items()}
    if not frames:
        raise SystemExit(f"No frames for {scene}")
    print(f"Rendering {scene}: {len(frames)} keyframes, {sum(len(f['gaps']) for f in frames)} track gaps")

    nusc = NuScenes(version=d["version"], dataroot=d["dataroot"], verbose=False)
    history: dict = {}
    tmp = Path(tempfile.mkdtemp(prefix="edgeminer_demo_"))
    total_missed = 0

    for f in frames:
        tok = token_of[(scene, f["index"])]
        cam_sd = nusc.get("sample_data", nusc.get("sample", tok)["data"][d["camera_channel"]])
        cam_cs = nusc.get("calibrated_sensor", cam_sd["calibrated_sensor_token"])
        img = cv2.imread(str(Path(d["dataroot"]) / cam_sd["filename"]))
        pose = f["ego_pose"]

        by_det = {det["det_index"]: det["box"] for det in f["lifted"]}
        tracked = [{"track_id": r["track_id"], "group": r["group"], "box": by_det[r["det_index"]],
                    "confirmed": r["confirmed"]}
                   for r in f["tracks"] if r["matched"] and r["det_index"] in by_det]

        missed = []
        for g in f["gaps"]:
            uv, depth = project_global([[g["xy"][0]], [g["xy"][1]], [g["z"]]], pose, cam_cs,
                                       cam_cs["camera_intrinsic"])
            missed.append({"track_id": g["track_id"], "group": g["group"],
                           "uv": (float(uv[0, 0]), float(uv[1, 0])), "depth": float(depth[0])})
        total_missed += len(missed)

        current = {}
        for r in f["tracks"]:
            if r["confirmed"] and r["matched"]:
                p = ego_xy(r["xy"], r["z"], pose)
                current[r["track_id"]] = p
                history.setdefault(r["track_id"], []).append(r["xy"] + [r["z"]])
        trails = {tid: [ego_xy(h[:2], h[2], pose) for h in hist[-args.trail:]]
                  for tid, hist in history.items() if tid in current}
        missed_xy = [(g["track_id"], *ego_xy(g["xy"], g["z"], pose)) for g in f["gaps"]]

        cam = draw_camera(img, tracked, missed)
        bev = draw_bev(900, trails, current, missed_xy)
        header = (f"EdgeMiner tracking  |  {scene}  |  keyframe {f['index'] + 1}/{len(frames)}  |  "
                  f"{len(current)} tracked  |  {len(missed)} missed by the detector")
        footer = ("Coloured box = tracked object (#id)   Dashed red = tracked object the detector missed   "
                  f"Data: {ATTRIBUTION}")
        cv2.imwrite(str(tmp / f"{f['index']:04d}.png"), compose(cam, bev, header, footer))

    out = Path(paths["reports"]) / "demo"
    out.mkdir(parents=True, exist_ok=True)
    mp4, gif = out / f"{scene}.mp4", out / f"{scene}.gif"
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit(f"ffmpeg not found; frames are in {tmp}")
    pattern = str(tmp / "%04d.png")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", pattern,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(mp4)], check=True)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", pattern,
                    "-vf", f"scale={args.width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
                           "[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    "-loop", "0", str(gif)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{total_missed} missed-object markers drawn")
    print(f"Wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB) and {gif} ({gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
