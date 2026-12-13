"""
Validate the mining pipeline against nuScenes ground truth.

Question answered: if we label the frames EdgeMiner ranks highest, do we catch
more real detector errors than if we labeled random frames?

Methods compared (fixed in advance, all reported):
    Top-k uncertainty      - detector-confidence score only
    Diverse (uncertainty)  - same score + k-center diversity and a per-drive cap
    Top-k LiDAR gaps       - LiDAR objects in view that no detection explains
    Top-k combined         - mean of the two scores' percentile ranks
    Diverse (combined)     - combined score + diversity and per-drive cap
    Top-k track gaps       - frames where a tracked object went undetected  } only if
    Diverse (track gaps)   - same + diversity and per-drive cap             } run_tracking.py ran

Inputs (produced earlier in the pipeline):
    paths.detections  - YOLO detections per sample (src/active_learning/detector.py)
    paths.embeddings  - scene embeddings (scripts/build_index.py)

Outputs in paths.reports:
    mining_eval.json  - correlations, budget curves, batch redundancy
    mining_eval.md    - the same as a Markdown table for the README
    budget_curve.png  - share of real errors caught vs. labeling budget

Usage:
    python scripts/evaluate_mining.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.active_learning.lidar_gaps import GapConfig, frame_gaps, lidar_points_for_camera  # noqa: E402
from src.active_learning.selection import batch_report, select_diverse, select_top_k  # noqa: E402
from src.active_learning.uncertainty import compute_dataset_uncertainty  # noqa: E402
from src.config import add_config_args, load_config  # noqa: E402
from src.data.splits import sample_to_scene  # noqa: E402
from src.evaluation.gt_projection import project_sample_gt  # noqa: E402
from src.evaluation.matching import match_frame  # noqa: E402
from src.evaluation.mining_eval import budget_curve, rankdata, spearman  # noqa: E402

FRACTIONS = (0.02, 0.05, 0.10, 0.20, 0.30, 0.50)


def per_frame_errors(nusc, tokens, detections, cfg) -> dict:
    det_cfg = cfg["detector"]
    misses, fps, recalls, n_gt = [], [], [], []
    for tok in tokens:
        gt = project_sample_gt(nusc, tok, cfg["data"]["camera_channel"], det_cfg["gt_min_visibility"])
        d = detections[tok]
        m = match_frame(
            gt["boxes"], gt["classes"],
            np.asarray(d["boxes"]), np.asarray(d["classes"]), np.asarray(d["confidences"]),
            iou_threshold=det_cfg["gt_iou_threshold"],
            score_threshold=det_cfg["match_score_threshold"],
        )
        misses.append(m["misses"])
        fps.append(m["false_positives"])
        recalls.append(m["recall"])
        n_gt.append(m["num_gt"])
    return {"misses": np.array(misses, float), "false_positives": np.array(fps, float),
            "recall": np.array(recalls, float), "num_gt": np.array(n_gt, float)}


def compute_gaps(nusc, tokens, detections, cfg, cache: Path) -> list:
    """Per-frame LiDAR-gap stats, cached because loading every sweep takes a minute."""
    gap_cfg = GapConfig(score_threshold=cfg["detector"]["match_score_threshold"],
                        **cfg.get("lidar_gaps", {}))
    if cache.exists():
        cached = json.loads(cache.read_text())
        if cached.get("config") == vars(gap_cfg) and set(cached["frames"]) >= set(tokens):
            return [cached["frames"][t] for t in tokens]
    frames = {}
    for tok in tokens:
        pts, uv, in_img = lidar_points_for_camera(nusc, tok, cfg["data"]["camera_channel"], gap_cfg.min_depth)
        d = detections[tok]
        frames[tok] = frame_gaps(pts, uv, in_img, np.asarray(d["boxes"]), np.asarray(d["confidences"]), gap_cfg)
    cache.write_text(json.dumps({"config": vars(gap_cfg), "frames": frames}, indent=1))
    return [frames[t] for t in tokens]


def build_report(uncertainty, gaps: list, errors: dict, embeddings: np.ndarray, groups: list, mining: dict,
                 track_gaps=None) -> dict:
    """
    All scoring, selection and comparison. Pure NumPy, so it is unit-tested without the dataset.

    track_gaps: optional per-frame count of tracker gaps (scripts/run_tracking.py). When
    given, two more methods fixed in advance are added: top-k and diverse on track gaps.
    """
    n = len(uncertainty)
    # Tiny seeded jitter breaks ties randomly; otherwise tied frames would be taken
    # in dataset order, i.e. consecutive frames of one drive.
    jitter = np.random.default_rng(mining.get("seed", 0)).uniform(0, 1e-9, n)
    raw = {
        "uncertainty": np.asarray(uncertainty, dtype=float),
        "lidar_gaps": np.array([g["gaps"] for g in gaps], dtype=float),
    }
    raw["combined"] = (rankdata(raw["uncertainty"]) + rankdata(raw["lidar_gaps"])) / (2 * n)
    if track_gaps is not None:
        raw["track_gaps"] = np.asarray(track_gaps, dtype=float)
    scores = {k: v + jitter for k, v in raw.items()}

    def diverse(score, frac):
        k = max(1, int(round(frac * n)))
        return select_diverse(score, embeddings, k, groups=groups, max_per_group=mining["max_per_scene"],
                              uncertainty_weight=mining["uncertainty_weight"])

    trials = mining["random_trials"]
    miss = errors["misses"]
    curves = {
        "Top-k uncertainty": budget_curve(scores["uncertainty"], miss, FRACTIONS, trials=trials),
        "Diverse (uncertainty)": budget_curve(scores["uncertainty"], miss, FRACTIONS, trials=trials,
                                              selections={f: diverse(scores["uncertainty"], f) for f in FRACTIONS}),
        "Top-k LiDAR gaps": budget_curve(scores["lidar_gaps"], miss, FRACTIONS, trials=trials),
        "Top-k combined": budget_curve(scores["combined"], miss, FRACTIONS, trials=trials),
        "Diverse (combined)": budget_curve(scores["combined"], miss, FRACTIONS, trials=trials,
                                           selections={f: diverse(scores["combined"], f) for f in FRACTIONS}),
    }
    if track_gaps is not None:
        curves["Top-k track gaps"] = budget_curve(scores["track_gaps"], miss, FRACTIONS, trials=trials)
        curves["Diverse (track gaps)"] = budget_curve(
            scores["track_gaps"], miss, FRACTIONS, trials=trials,
            selections={f: diverse(scores["track_gaps"], f) for f in FRACTIONS})
    k = max(1, int(round(mining["budget_fraction"] * n)))
    report = {
        "num_frames": n,
        "total_gt_objects": int(errors["num_gt"].sum()),
        "total_misses": int(miss.sum()),
        "spearman": {name: {"misses": spearman(v, miss), "recall": spearman(v, errors["recall"]),
                            "false_positives": spearman(v, errors["false_positives"])}
                     for name, v in raw.items()},
        "curves": curves,
        "batch_redundancy": {
            "Top-k uncertainty": batch_report(select_top_k(scores["uncertainty"], k), embeddings, groups),
            "Top-k LiDAR gaps": batch_report(select_top_k(scores["lidar_gaps"], k), embeddings, groups),
            "Diverse (combined)": batch_report(diverse(scores["combined"], mining["budget_fraction"]),
                                               embeddings, groups),
        },
        "lidar_gap_summary": {
            "mean_clusters": float(np.mean([g["lidar_clusters"] for g in gaps])),
            "mean_gaps": float(raw["lidar_gaps"].mean()),
            "frames_with_gaps": float((raw["lidar_gaps"] > 0).mean()),
        },
    }
    if track_gaps is not None:
        report["batch_redundancy"]["Top-k track gaps"] = batch_report(
            select_top_k(scores["track_gaps"], k), embeddings, groups)
        report["track_gap_summary"] = {
            "total_gaps": float(raw["track_gaps"].sum()),
            "frames_with_gaps": float((raw["track_gaps"] > 0).mean()),
        }
    return report


def plot_curves(curves: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first = next(iter(curves.values()))
    x = [100 * r["budget_fraction"] for r in first]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.fill_between(x, [100 * r["random_p05"] for r in first], [100 * r["random_p95"] for r in first],
                    color="0.88", label="Random (5-95%)")
    ax.plot(x, [100 * r["random"] for r in first], color="0.4", ls="--", label="Random (mean)")
    for name, rows in curves.items():
        ax.plot(x, [100 * r["method"] for r in rows], marker="o", ms=4, label=name)
    ax.plot(x, [100 * r["oracle"] for r in first], color="k", ls=":", label="Oracle (upper bound)")
    ax.set_xlabel("Labeling budget (% of frames)")
    ax.set_ylabel("Real detector misses caught (%)")
    ax.set_title("Frames chosen by each method vs. random sampling")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def to_markdown(report: dict) -> str:
    names = list(report["curves"])
    lines = [
        f"Frames evaluated: {report['num_frames']} | total GT objects: {report['total_gt_objects']} "
        f"| total misses: {report['total_misses']}",
        "",
        "Spearman correlation with misses per frame / with frame recall:",
    ]
    labels = {"uncertainty": "uncertainty", "lidar_gaps": "LiDAR gaps", "combined": "combined",
              "track_gaps": "track gaps"}
    for key, c in report["spearman"].items():
        label = labels.get(key, key)
        lines.append(f"- {label}: {c['misses']:.3f} / {c['recall']:.3f}")
    lines += ["", "| Budget | Frames | Random (5-95%) | " + " | ".join(names) + " | Oracle |",
              "|---:|---:|---:|" + "---:|" * len(names) + "---:|"]
    for i, base in enumerate(report["curves"][names[0]]):
        cells = [f"{100 * report['curves'][n][i]['method']:.1f}% ({report['curves'][n][i]['lift_vs_random']:.2f}x)"
                 for n in names]
        lines.append(
            f"| {100 * base['budget_fraction']:.0f}% | {base['frames']} | {100 * base['random']:.1f}% "
            f"({100 * base['random_p05']:.1f}-{100 * base['random_p95']:.1f}) | " + " | ".join(cells)
            + f" | {100 * base['oracle']:.1f}% |"
        )
    lines += ["", "Labeling batch at the configured budget:"]
    for name, r in report["batch_redundancy"].items():
        lines.append(f"- {name}: {r['unique_scenes']} scenes, mean pairwise cosine {r['mean_pairwise_cosine']:.3f}")
    g = report["lidar_gap_summary"]
    lines += ["", f"LiDAR gaps: {g['mean_clusters']:.1f} objects in view per frame, {g['mean_gaps']:.1f} unexplained "
                  f"({100 * g['frames_with_gaps']:.0f}% of frames have at least one)"]
    if "track_gap_summary" in report:
        t = report["track_gap_summary"]
        lines.append(f"Track gaps: {t['total_gaps']:.0f} in total, {100 * t['frames_with_gaps']:.0f}% of frames "
                     "have at least one")
    return "\n".join(lines) + "\n"


def main() -> None:
    import torch
    from nuscenes.nuscenes import NuScenes

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    d, paths, mining = cfg["data"], cfg["paths"], cfg["mining"]
    out = Path(paths["reports"])
    out.mkdir(parents=True, exist_ok=True)

    nusc = NuScenes(version=d["version"], dataroot=d["dataroot"], verbose=False)
    detections = torch.load(paths["detections"], map_location="cpu", weights_only=False)["detections"]
    emb_data = torch.load(paths["embeddings"], map_location="cpu", weights_only=False)
    tokens = list(emb_data["sample_tokens"])
    embeddings = emb_data["image_embeddings"].numpy()

    unc = compute_dataset_uncertainty(detections)
    errors = per_frame_errors(nusc, tokens, detections, cfg)
    gaps = compute_gaps(nusc, tokens, detections, cfg, out / "lidar_gaps.json")
    scene_of = sample_to_scene(nusc)
    groups = [scene_of[t] for t in tokens]

    track_gaps = None
    tracks_path = Path(paths.get("tracks", ""))
    if paths.get("tracks") and tracks_path.exists():
        samples = json.loads(tracks_path.read_text())["samples"]
        track_gaps = [len(samples[t]["gaps"]) for t in tokens]
        print(f"Including track gaps from {tracks_path}")
    report = build_report(
        uncertainty=np.array([unc[t]["composite_score"] for t in tokens]),
        gaps=gaps, errors=errors, embeddings=embeddings, groups=groups, mining=mining,
        track_gaps=track_gaps,
    )
    report["config"] = {"detector": cfg["detector"], "mining": mining, "data": d,
                        "lidar_gaps": cfg.get("lidar_gaps", {})}

    (out / "mining_eval.json").write_text(json.dumps(report, indent=2))
    (out / "mining_eval.md").write_text(to_markdown(report))
    plot_curves(report["curves"], out / "budget_curve.png")
    print(to_markdown(report))
    print(f"Wrote {out / 'mining_eval.json'}, {out / 'mining_eval.md'}, {out / 'budget_curve.png'}")


if __name__ == "__main__":
    main()
