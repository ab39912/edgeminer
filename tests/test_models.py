"""Model, loss and quantization tests. Use a tiny stub backbone, so no DINOv2 download."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from src.models.dual_encoder import DualEncoder  # noqa: E402
from src.training.contrastive_loss import info_nce_loss, recall_at_k  # noqa: E402


class StubBackbone(nn.Module):
    """(B, 3, H, W) -> (B, 384): global average pool + linear. Stands in for DINOv2."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 384)

    def forward(self, x):
        return self.fc(x.mean(dim=(2, 3)))


def tiny_model():
    torch.manual_seed(0)
    return DualEncoder(embed_dim=32, image_backbone=StubBackbone()).eval()


def test_shapes_and_normalisation():
    model = tiny_model()
    out = model(torch.randn(4, 3, 56, 56), torch.randn(4, 512, 4))
    assert out["image_emb"].shape == (4, 32) and out["lidar_emb"].shape == (4, 32)
    torch.testing.assert_close(out["image_emb"].norm(dim=-1), torch.ones(4))
    torch.testing.assert_close(out["lidar_emb"].norm(dim=-1), torch.ones(4))


def test_backbone_is_frozen():
    model = tiny_model()
    assert not any(p.requires_grad for p in model.image_encoder.backbone.parameters())
    assert all(p.requires_grad for p in model.image_encoder.projection.parameters())


def test_pointnet_is_permutation_invariant():
    model = tiny_model()
    pts = torch.randn(2, 256, 4)
    perm = pts[:, torch.randperm(256)]
    torch.testing.assert_close(model.lidar_encoder(pts), model.lidar_encoder(perm), atol=1e-5, rtol=1e-5)


def test_loss_is_near_log_b_at_init_and_low_for_perfect_pairs():
    emb = torch.nn.functional.normalize(torch.randn(8, 32), dim=-1)
    perfect = info_nce_loss(emb, emb, torch.tensor(100.0))
    assert perfect["loss"].item() < 0.1 and perfect["acc_i2l"] == 1.0
    rand = info_nce_loss(emb, torch.nn.functional.normalize(torch.randn(8, 32), dim=-1), torch.tensor(1.0))
    assert abs(rand["loss"].item() - np.log(8)) < 0.5


def test_recall_reports_chance_and_both_directions():
    emb = torch.eye(10)
    r = recall_at_k(emb, emb, k_values=(1, 5))
    assert r["recall@1"] == 1.0 and r["i2l_recall@1"] == 1.0 and r["l2i_recall@1"] == 1.0
    assert r["chance@5"] == pytest.approx(0.5)


def test_quantization_modes_run_and_report_scope():
    from PIL import Image

    from src.api.quantization import benchmark_all_modes, to_markdown

    model = tiny_model()
    rng = np.random.default_rng(0)
    images = [Image.fromarray(rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)) for _ in range(12)]
    res = benchmark_all_modes(model, images[:8], images[8:], batch_size=4)
    assert set(res) == {"fp32", "dynamic_head", "static_head", "dynamic_full"}
    assert res["fp32"]["cosine_to_fp32_mean"] == pytest.approx(1.0)
    assert res["dynamic_full"]["share_of_image_params_quantized"] > res["dynamic_head"]["share_of_image_params_quantized"]
    for row in res.values():
        assert np.isfinite(row["cosine_to_fp32_min"]) and row["speedup_vs_fp32"] > 0
    assert "dynamic_full" in to_markdown(res)
