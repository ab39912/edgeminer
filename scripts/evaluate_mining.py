"""
Validate the mining pipeline against nuScenes ground truth.

Question answered: if we label the frames EdgeMiner ranks highest, do we catch
more real detector errors than if we labeled random frames?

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

from src.active_learning.selection import batch_report, select_diverse, select_top_k  # noqa: E402
from src.active_learning.uncertainty import compute_dataset_uncertainty  # noqa: E402
from src.config import add_config_args, load_config  # noqa: E402
from src.data.splits import sample_to_scene  # noqa: E402
from src.evaluation.gt_projection import project_sample_gt  # noqa: E402
from src.evaluation.matching import match_frame  # noqa: E402
from src.evaluation.mining_eval import budget_curve, spearman  # noqa: E402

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


def plot_curves(curves: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first = next(iter(curves.values()))
    x = [100 * r["budget_fraction"] for r in first]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(x, [100 * r["random_p05"] for r in first], [100 * r["random_p95"] for r in first],
                    color="0.85", label="Random (5-95%)")
    ax.plot(x, [100 * r["random"] for r in first], color="0.4", ls="--", label="Random (mean)")
    for name, rows in curves.items():
        ax.plot(x, [100 * r["method"] for r in rows], marker="o", label=name)
    ax.plot(x, [100 * r["oracle"] for r in first], color="k", ls=":", label="Oracle (upper bound)")
    ax.set_xlabel("Labeling budget (% of frames)")
    ax.set_ylabel("Real detector misses caught (%)")
    ax.set_title("Frames chosen by EdgeMiner vs. random sampling")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def to_markdown(report: dict) -> str:
    lines = [
        f"Frames evaluated: {report['num_frames']} | total GT objects: {report['total_gt_objects']} "
        f"| total misses: {report['total_misses']}",
        "",
        f"Spearman(uncertainty, misses per frame) = {report['spearman_uncertainty_vs_misses']:.3f}",
        f"Spearman(uncertainty, frame recall) = {report['spearman_uncertainty_vs_recall']:.3f}",
        "",
        "| Budget | Frames | Random | Top-k uncertainty | Diverse (k-center + scene cap) | Oracle |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    top, div = report["curves"]["Top-k uncertainty"], report["curves"]["Diverse"]
    for a, b in zip(top, div):
        lines.append(
            f"| {100 * a['budget_fraction']:.0f}% | {a['frames']} | {100 * a['random']:.1f}% "
            f"| {100 * a['method']:.1f}% ({a['lift_vs_random']:.2f}x) "
            f"| {100 * b['method']:.1f}% ({b['lift_vs_random']:.2f}x) | {100 * a['oracle']:.1f}% |"
        )
    r = report["batch_redundancy"]
    lines += ["", "Labeling batch at the configured budget:",
              f"- Top-k: {r['top_k']['unique_scenes']} scenes, mean pairwise cosine {r['top_k']['mean_pairwise_cosine']:.3f}",
              f"- Diverse: {r['diverse']['unique_scenes']} scenes, mean pairwise cosine {r['diverse']['mean_pairwise_cosine']:.3f}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    import torch
    from nuscenes.nuscenes import NuScenes

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    d, paths, mining = cfg["data"], cfg["paths"], cfg["mining"]

    nusc = NuScenes(version=d["version"], dataroot=d["dataroot"], verbose=False)
    detections = torch.load(paths["detections"], map_location="cpu", weights_only=False)["detections"]
    emb_data = torch.load(paths["embeddings"], map_location="cpu", weights_only=False)
    tokens = list(emb_data["sample_tokens"])
    embeddings = emb_data["image_embeddings"].numpy()

    unc = compute_dataset_uncertainty(detections)
    scores = np.array([unc[t]["composite_score"] for t in tokens])
    errors = per_frame_errors(nusc, tokens, detections, cfg)
    scene_of = sample_to_scene(nusc)
    groups = [scene_of[t] for t in tokens]

    def diverse(frac):
        k = max(1, int(round(frac * len(tokens))))
        return select_diverse(scores, embeddings, k, groups=groups,
                              max_per_group=mining["max_per_scene"],
                              uncertainty_weight=mining["uncertainty_weight"])

    trials = mining["random_trials"]
    curves = {
        "Top-k uncertainty": budget_curve(scores, errors["misses"], FRACTIONS, trials=trials),
        "Diverse": budget_curve(scores, errors["misses"], FRACTIONS, trials=trials,
                                selections={f: diverse(f) for f in FRACTIONS}),
    }
    k = max(1, int(round(mining["budget_fraction"] * len(tokens))))
    report = {
        "num_frames": len(tokens),
        "total_gt_objects": int(errors["num_gt"].sum()),
        "total_misses": int(errors["misses"].sum()),
        "spearman_uncertainty_vs_misses": spearman(scores, errors["misses"]),
        "spearman_uncertainty_vs_recall": spearman(scores, errors["recall"]),
        "spearman_uncertainty_vs_false_positives": spearman(scores, errors["false_positives"]),
        "curves": curves,
        "batch_redundancy": {
            "top_k": batch_report(select_top_k(scores, k), embeddings, groups),
            "diverse": batch_report(diverse(mining["budget_fraction"]), embeddings, groups),
        },
        "config": {"detector": cfg["detector"], "mining": mining, "data": d},
    }

    out = Path(paths["reports"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "mining_eval.json").write_text(json.dumps(report, indent=2))
    (out / "mining_eval.md").write_text(to_markdown(report))
    plot_curves(curves, out / "budget_curve.png")
    print(to_markdown(report))
    print(f"Wrote {out / 'mining_eval.json'}, {out / 'mining_eval.md'}, {out / 'budget_curve.png'}")


if __name__ == "__main__":
    main()
