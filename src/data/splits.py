"""
Train/val splitting for nuScenes.

Keyframes in nuScenes are sampled every 0.5 s, so neighbouring keyframes from the
same drive are near-duplicates. Splitting by individual sample token puts those
near-duplicates on both sides of the split and inflates retrieval metrics.
Every split in this module is therefore done at the *scene* level.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence


def split_by_group(
    tokens: Sequence[str],
    groups: Sequence[str],
    val_groups: Iterable[str],
) -> tuple[list[str], list[str]]:
    """Split tokens so that every group lands entirely in train or entirely in val."""
    if len(tokens) != len(groups):
        raise ValueError(f"{len(tokens)} tokens but {len(groups)} group labels")
    val_set = set(val_groups)
    train, val = [], []
    for tok, grp in zip(tokens, groups):
        (val if grp in val_set else train).append(tok)
    return train, val


def random_group_split(
    groups: Sequence[str], val_ratio: float = 0.2, seed: int = 42
) -> list[str]:
    """Pick a random, reproducible subset of unique groups to hold out."""
    unique = sorted(set(groups))
    if len(unique) < 2:
        raise ValueError("Need at least two groups to make a split")
    rng = random.Random(seed)
    rng.shuffle(unique)
    n_val = max(1, round(len(unique) * val_ratio))
    return unique[:n_val]


def _official_val_scene_names(version: str) -> list[str] | None:
    """Return the devkit's official validation scene names, if available."""
    try:
        from nuscenes.utils.splits import create_splits_scenes
    except ImportError:
        return None
    splits = create_splits_scenes()
    key = "mini_val" if "mini" in version else "val"
    return list(splits.get(key, [])) or None


def nuscenes_scene_split(
    nusc, version: str, val_ratio: float = 0.2, seed: int = 42, use_official: bool = True
) -> dict[str, list[str]]:
    """
    Scene-level train/val split for a NuScenes object.

    Uses the official devkit split (mini_train/mini_val or train/val) when
    available, otherwise a seeded random split over scenes.

    Returns: {"train": [sample tokens], "val": [sample tokens], "val_scenes": [scene names]}
    """
    scene_name = {s["token"]: s["name"] for s in nusc.scene}
    tokens = [s["token"] for s in nusc.sample]
    groups = [scene_name[s["scene_token"]] for s in nusc.sample]

    val_scenes = _official_val_scene_names(version) if use_official else None
    if val_scenes is not None:
        val_scenes = [s for s in val_scenes if s in set(groups)]
    if not val_scenes:
        val_scenes = random_group_split(groups, val_ratio=val_ratio, seed=seed)

    train, val = split_by_group(tokens, groups, val_scenes)
    return {"train": train, "val": val, "val_scenes": sorted(val_scenes)}


def sample_to_scene(nusc) -> dict[str, str]:
    """Map every sample token to the name of the scene (drive) it belongs to."""
    scene_name = {s["token"]: s["name"] for s in nusc.scene}
    return {s["token"]: scene_name[s["scene_token"]] for s in nusc.sample}
