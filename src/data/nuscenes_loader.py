"""
nuScenes camera/LiDAR pair dataset for contrastive training.

Each item is one keyframe: the front-camera image, a fixed-size LiDAR point
sample, and the sample token (so every embedding can be traced back to a scene).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def image_transform(image_size: int = 224) -> transforms.Compose:
    """Preprocessing shared by training, extraction and the API."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def sample_points(points: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample exactly n points (with replacement only if the sweep is smaller than n)."""
    replace = points.shape[0] < n
    idx = rng.choice(points.shape[0], n, replace=replace)
    return points[idx]


class NuScenesPairs(Dataset):
    """
    Args:
        dataroot: folder containing v1.0-mini/ (or v1.0-trainval/), samples/, sweeps/
        version: "v1.0-mini" or "v1.0-trainval"
        camera_channel: camera to pair with LIDAR_TOP
        image_size: square resize for the image encoder
        num_lidar_points: points sampled per sweep
        split_tokens: restrict to these sample tokens (see src.data.splits)
        deterministic: if True, LiDAR sampling is seeded per item so evaluation
            and embedding extraction are reproducible. Use False for training.
        nusc: optionally pass an already-loaded NuScenes object (loading is slow)
    """

    def __init__(
        self,
        dataroot: str,
        version: str = "v1.0-mini",
        camera_channel: str = "CAM_FRONT",
        image_size: int = 224,
        num_lidar_points: int = 4096,
        split_tokens: Iterable[str] | None = None,
        deterministic: bool = False,
        nusc=None,
    ):
        from nuscenes.nuscenes import NuScenes

        self.dataroot = Path(dataroot)
        self.version = version
        self.nusc = nusc or NuScenes(version=version, dataroot=str(dataroot), verbose=False)
        self.camera_channel = camera_channel
        self.num_lidar_points = num_lidar_points
        self.deterministic = deterministic
        self.transform = image_transform(image_size)

        if split_tokens is not None:
            keep = set(split_tokens)
            self.samples = [s for s in self.nusc.sample if s["token"] in keep]
        else:
            self.samples = list(self.nusc.sample)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, sample: dict) -> torch.Tensor:
        cam = self.nusc.get("sample_data", sample["data"][self.camera_channel])
        img = Image.open(self.dataroot / cam["filename"]).convert("RGB")
        return self.transform(img)

    def _load_lidar(self, sample: dict, idx: int) -> torch.Tensor:
        from nuscenes.utils.data_classes import LidarPointCloud

        lidar = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        pc = LidarPointCloud.from_file(str(self.dataroot / lidar["filename"]))
        rng = np.random.default_rng(idx if self.deterministic else None)
        points = sample_points(pc.points.T, self.num_lidar_points, rng)  # (N, 4)
        return torch.from_numpy(points).float()

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        return {
            "image": self._load_image(sample),
            "lidar": self._load_lidar(sample, idx),
            "token": sample["token"],
        }
