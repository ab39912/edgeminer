"""
Benchmark FP32 vs INT8 image encoders on real validation images.

Calibration images come from the training scenes and evaluation images from the
held-out scenes, so static quantization is never calibrated on the frames it is
scored on.

    python scripts/benchmark_quantization.py --config configs/default.yaml --max-images 80
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import add_config_args, load_config  # noqa: E402


def main() -> None:
    import torch
    from nuscenes.nuscenes import NuScenes

    from src.api.inference import EdgeMinerInference
    from src.api.quantization import benchmark_all_modes, to_markdown
    from src.data.nuscenes_loader import NuScenesPairs
    from src.data.splits import nuscenes_scene_split

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    parser.add_argument("--max-images", type=int, default=80)
    parser.add_argument("--calibration-images", type=int, default=64)
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    d, paths = cfg["data"], cfg["paths"]
    if args.threads:
        torch.set_num_threads(args.threads)

    nusc = NuScenes(version=d["version"], dataroot=d["dataroot"], verbose=False)
    split = nuscenes_scene_split(nusc, d["version"], use_official=d["split"] == "official")

    def image_paths(tokens, n):
        out = []
        for tok in tokens[:n]:
            cam = nusc.get("sample_data", nusc.get("sample", tok)["data"][d["camera_channel"]])
            out.append(str(Path(d["dataroot"]) / cam["filename"]))
        return out

    eval_tokens = split["val"][: args.max_images]
    eval_images = image_paths(eval_tokens, args.max_images)
    calib_images = image_paths(split["train"][:: max(1, len(split["train"]) // args.calibration_images)],
                               args.calibration_images)

    engine = EdgeMinerInference(checkpoint_path=str(Path(paths["checkpoint_dir"]) / "best.pt"))
    ds = NuScenesPairs(dataroot=d["dataroot"], version=d["version"], split_tokens=eval_tokens,
                       deterministic=True, nusc=nusc)
    order = {s["token"]: i for i, s in enumerate(ds.samples)}
    with torch.no_grad():
        lidar = torch.stack([ds[order[t]]["lidar"] for t in eval_tokens])
        lidar_emb = engine.model.lidar_encoder(lidar).numpy()

    results = benchmark_all_modes(engine.model, eval_images, calib_images, lidar_embeddings=lidar_emb)
    out = Path(paths["reports"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "quantization.json").write_text(json.dumps(results, indent=2))
    (out / "quantization.md").write_text(to_markdown(results))
    print(to_markdown(results))


if __name__ == "__main__":
    main()
