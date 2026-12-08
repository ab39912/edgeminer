"""
Dual encoder: camera tower + LiDAR tower projecting into one shared embedding space.

Camera tower: DINOv2 ViT-S/14 (frozen) + trainable MLP projection head.
LiDAR tower:  PointNet, trained end to end.
Both outputs are L2-normalised so inner product == cosine similarity.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV2_DIM = 384  # ViT-S/14 CLS embedding size


def load_dinov2(name: str = "dinov2_vits14") -> nn.Module:
    """Load DINOv2 via torch.hub (cached under TORCH_HOME after the first call)."""
    return torch.hub.load("facebookresearch/dinov2", name)


class ImageEncoder(nn.Module):
    """Image backbone + projection head.

    `backbone` can be injected (e.g. a small stub in tests); by default DINOv2 is loaded.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        freeze_backbone: bool = True,
        backbone: nn.Module | None = None,
        backbone_dim: int = DINOV2_DIM,
    ):
        super().__init__()
        self.backbone = backbone if backbone is not None else load_dinov2()
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, 512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # DINOv2 needs H, W divisible by 14; 224 = 16 * 14.
        features = self.backbone(images)          # (B, backbone_dim)
        return F.normalize(self.projection(features), dim=-1)


class PointNetEncoder(nn.Module):
    """Minimal PointNet. Input (B, N, C) points -> (B, embed_dim), permutation invariant."""

    def __init__(self, embed_dim: int = 256, input_channels: int = 4):
        super().__init__()
        layers, prev = [], input_channels
        for width in (64, 128, 256, 512):
            layers += [nn.Conv1d(prev, width, 1), nn.BatchNorm1d(width), nn.ReLU(inplace=True)]
            prev = width
        self.point_mlp = nn.Sequential(*layers)
        self.projection = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, embed_dim),
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        x = self.point_mlp(points.transpose(1, 2))   # (B, 512, N)
        x = x.max(dim=2).values                       # symmetric pooling
        return F.normalize(self.projection(x), dim=-1)


class DualEncoder(nn.Module):
    """Camera + LiDAR towers with a learnable CLIP-style temperature."""

    def __init__(
        self,
        embed_dim: int = 256,
        freeze_image_backbone: bool = True,
        image_backbone: nn.Module | None = None,
        image_backbone_dim: int = DINOV2_DIM,
    ):
        super().__init__()
        self.image_encoder = ImageEncoder(
            embed_dim=embed_dim,
            freeze_backbone=freeze_image_backbone,
            backbone=image_backbone,
            backbone_dim=image_backbone_dim,
        )
        self.lidar_encoder = PointNetEncoder(embed_dim=embed_dim)
        # log(1 / 0.07) ~= 2.66, the CLIP initialisation.
        self.logit_scale = nn.Parameter(torch.tensor(2.66))

    def forward(self, images: torch.Tensor, points: torch.Tensor) -> dict:
        return {
            "image_emb": self.image_encoder(images),
            "lidar_emb": self.lidar_encoder(points),
            "logit_scale": self.logit_scale.exp().clamp(max=100.0),
        }
