"""
Failure Atlas: a 2-D UMAP view of the scene embeddings, coloured by detector
uncertainty, plus helpers that turn high-uncertainty frames into labeling batches
by retrieving similar frames with FAISS.

UMAP is a visual aid only. Whether uncertain frames really are detector failures
is measured against ground truth in src/evaluation and scripts/evaluate_mining.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def build_failure_atlas(
    embeddings_path: str,
    uncertainty_scores: dict,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> dict:
    """
    Project embeddings to 2-D via UMAP and pair with uncertainty scores.

    Args:
        embeddings_path: path to embeddings .pt file from Phase 2
        uncertainty_scores: dict of {sample_token: uncertainty_dict}
        n_neighbors, min_dist: UMAP hyperparameters
        random_state: for reproducibility

    Returns:
        dict with keys:
            coords_2d:  (N, 2) array of UMAP positions
            tokens:     list of N sample tokens (same order as coords_2d)
            composite:  (N,) array of composite uncertainty scores
            num_detections: (N,) array of detection counts
    """
    import torch
    import umap

    data = torch.load(embeddings_path, map_location="cpu", weights_only=False)
    image_emb = data["image_embeddings"].numpy()
    tokens = data["sample_tokens"]

    print(f"Fitting UMAP on {image_emb.shape[0]} embeddings...")
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
        metric="cosine",  # right choice for L2-normalized embeddings
    )
    coords_2d = reducer.fit_transform(image_emb)
    print(f"UMAP done. Shape: {coords_2d.shape}")

    composite = np.array([uncertainty_scores[t]["composite_score"] for t in tokens])
    num_dets = np.array([uncertainty_scores[t]["num_detections"] for t in tokens])

    return {
        "coords_2d": coords_2d,
        "tokens": tokens,
        "composite": composite,
        "num_detections": num_dets,
    }


def plot_failure_atlas(
    atlas: dict,
    save_path: str | None = None,
    title: str = "EdgeMiner Failure Atlas",
    figsize: tuple = (12, 9),
) -> plt.Figure:
    """
    Render the scatter plot: UMAP coords colored by uncertainty.

    Highlights the top-10% most uncertain scenes (the failure halo).
    """
    coords = atlas["coords_2d"]
    composite = atlas["composite"]

    # Top 10% threshold for "failure" scenes
    threshold = np.percentile(composite, 90)
    is_failure = composite >= threshold

    fig, ax = plt.subplots(figsize=figsize)

    # Plot easy scenes first (background), then failures on top
    sc = ax.scatter(
        coords[~is_failure, 0],
        coords[~is_failure, 1],
        c=composite[~is_failure],
        cmap="viridis",
        s=40,
        alpha=0.6,
        edgecolors="none",
        label=f"Confident scenes ({(~is_failure).sum()})",
    )
    ax.scatter(
        coords[is_failure, 0],
        coords[is_failure, 1],
        c="red",
        s=80,
        alpha=0.9,
        edgecolors="black",
        linewidths=1,
        label=f"Top-10% uncertain ({is_failure.sum()})",
    )

    plt.colorbar(sc, ax=ax, label="Uncertainty score (composite)")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("UMAP dim 1")
    ax.set_ylabel("UMAP dim 2")
    ax.legend(loc="best", fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved atlas to: {save_path}")

    return fig


def find_failure_clusters(
    atlas: dict,
    index,                            # EdgeMinerIndex
    uncertainty_scores: dict,
    top_n_failures: int = 5,
    cluster_size: int = 5,
    sample_to_scene: dict | None = None,
    max_per_scene: int = 1,
    search_depth: int = 50,
) -> list:
    """
    For each of the top-N most uncertain frames, retrieve similar frames via FAISS
    to form a labeling batch ("failure cluster").

    Without `sample_to_scene`, neighbours are mostly the previous/next keyframes of
    the same drive (0.5 s apart), which makes a batch of near-duplicates. Passing
    `sample_to_scene` (see src.data.splits.sample_to_scene) keeps at most
    `max_per_scene` frames from each drive, so the batch shows the same failure
    mode across *different* drives.

    Returns a list of dicts with anchor_token, anchor_score, anchor_idx,
    anchor_num_detections, cluster_tokens, cluster_indices, cluster_similarities
    and cluster_scenes. The anchor is always the first entry of each cluster.
    """
    ranked = sorted(
        uncertainty_scores.items(),
        key=lambda x: x[1]["composite_score"],
        reverse=True,
    )[:top_n_failures]

    clusters = []
    for token, scores in ranked:
        anchor_idx = atlas["tokens"].index(token)
        depth = cluster_size if sample_to_scene is None else max(search_depth, cluster_size)
        results = index.query_image_to_image(anchor_idx, k=min(depth, len(atlas["tokens"])))

        picked, per_scene = [], {}
        for r in results:
            scene = sample_to_scene.get(r["sample_token"]) if sample_to_scene else None
            if scene is not None and per_scene.get(scene, 0) >= max_per_scene and r["index"] != anchor_idx:
                continue
            per_scene[scene] = per_scene.get(scene, 0) + 1
            picked.append(r)
            if len(picked) == cluster_size:
                break

        clusters.append({
            "anchor_token": token,
            "anchor_score": scores["composite_score"],
            "anchor_idx": anchor_idx,
            "anchor_num_detections": scores["num_detections"],
            "cluster_tokens": [r["sample_token"] for r in picked],
            "cluster_indices": [r["index"] for r in picked],
            "cluster_similarities": [r["similarity"] for r in picked],
            "cluster_scenes": [sample_to_scene.get(r["sample_token"]) if sample_to_scene else None
                               for r in picked],
        })

    return clusters


def visualize_failure_cluster(
    cluster: dict,
    nusc,
    dataroot: str,
    save_path: str | None = None,
    camera_channel: str = "CAM_FRONT",
) -> plt.Figure:
    """
    Render one failure cluster as a row of camera images.

    Anchor on the left, retrieved similar failures to the right.
    """
    from PIL import Image

    k = len(cluster["cluster_tokens"])
    fig, axes = plt.subplots(1, k, figsize=(3 * k, 3))

    for i, (token, sim) in enumerate(zip(cluster["cluster_tokens"], cluster["cluster_similarities"])):
        sample = nusc.get("sample", token)
        cam_data = nusc.get("sample_data", sample["data"][camera_channel])
        img = Image.open(f"{dataroot}/{cam_data['filename']}")
        axes[i].imshow(img)
        if i == 0:
            axes[i].set_title(
                f"FAILURE ANCHOR\nuncertainty={cluster['anchor_score']:.2f}\n"
                f"detections={cluster['anchor_num_detections']}",
                fontsize=9, color="red", fontweight="bold",
            )
        else:
            axes[i].set_title(f"#{i}  sim={sim:.3f}", fontsize=9)
        axes[i].axis("off")

    plt.suptitle(f"Failure cluster: anchor + {k - 1} similar frames (labeling batch)",
                 fontsize=11)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved cluster viz to: {save_path}")

    return fig
