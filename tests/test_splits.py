from types import SimpleNamespace

import pytest

from src.data.splits import nuscenes_scene_split, random_group_split, sample_to_scene, split_by_group


def fake_nusc(n_scenes=10, frames_per_scene=40):
    scenes = [{"token": f"st{i}", "name": f"scene-{i:04d}"} for i in range(n_scenes)]
    samples = [
        {"token": f"s{i}_{j}", "scene_token": f"st{i}"}
        for i in range(n_scenes) for j in range(frames_per_scene)
    ]
    return SimpleNamespace(scene=scenes, sample=samples)


def test_split_by_group_never_shares_a_scene():
    tokens = ["a", "b", "c", "d"]
    groups = ["s1", "s1", "s2", "s2"]
    train, val = split_by_group(tokens, groups, ["s2"])
    assert train == ["a", "b"] and val == ["c", "d"]


def test_split_by_group_length_mismatch():
    with pytest.raises(ValueError):
        split_by_group(["a"], ["s1", "s2"], ["s1"])


def test_random_group_split_is_reproducible_and_nonempty():
    groups = [f"g{i}" for i in range(10)]
    assert random_group_split(groups, 0.2, seed=1) == random_group_split(groups, 0.2, seed=1)
    assert len(random_group_split(groups, 0.2)) == 2
    assert len(random_group_split(["g0", "g1"], 0.01)) == 1


def test_nuscenes_scene_split_has_no_leakage():
    nusc = fake_nusc()
    split = nuscenes_scene_split(nusc, "v1.0-mini", use_official=False)
    scene_of = sample_to_scene(nusc)
    train_scenes = {scene_of[t] for t in split["train"]}
    val_scenes = {scene_of[t] for t in split["val"]}
    assert train_scenes.isdisjoint(val_scenes)
    assert len(split["train"]) + len(split["val"]) == len(nusc.sample)
    assert val_scenes == set(split["val_scenes"])
