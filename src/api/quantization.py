"""
INT8 quantization of the image tower, and an honest way to compare it with FP32.

Modes (CPU, PyTorch eager quantization):
    fp32          - baseline
    dynamic_head  - dynamic INT8 on the projection head only
    dynamic_full  - dynamic INT8 on every nn.Linear, including the DINOv2 ViT
    static_head   - static INT8 on the projection head, calibrated on real images

Comparing a "full" mode with a "head" mode mixes two variables, so the report
always lists what share of image-tower parameters each mode quantizes.

Quality is measured on real images, not a single synthetic frame:
    * cosine similarity of each embedding to its FP32 version (mean and worst case)
    * top-5 neighbour overlap with FP32 (does retrieval return the same frames?)
    * cross-modal Recall@K against FP32 LiDAR embeddings, if those are provided
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.api.inference import EdgeMinerInference


def _linear_param_share(module: nn.Module, scope: nn.Module) -> float:
    """Share of `module`'s parameters that live in nn.Linear layers inside `scope`."""
    total = sum(p.numel() for p in module.parameters())
    in_scope = sum(p.numel() for m in scope.modules() if isinstance(m, nn.Linear) for p in m.parameters())
    return in_scope / total if total else 0.0


def dynamic_head(model: nn.Module) -> nn.Module:
    model = copy.deepcopy(model).eval()
    model.image_encoder.projection = torch.ao.quantization.quantize_dynamic(
        model.image_encoder.projection, {nn.Linear}, dtype=torch.qint8)
    return model


def dynamic_full(model: nn.Module) -> nn.Module:
    model = copy.deepcopy(model).eval()
    model.image_encoder = torch.ao.quantization.quantize_dynamic(
        model.image_encoder, {nn.Linear}, dtype=torch.qint8)
    return model


class _QuantWrapped(nn.Module):
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.inner = inner
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        return self.dequant(self.inner(self.quant(x)))


def static_head(model: nn.Module, calibration_batches: Sequence[torch.Tensor], backend: str = "fbgemm") -> nn.Module:
    """Static INT8 projection head. `calibration_batches` are preprocessed real image tensors."""
    torch.backends.quantized.engine = backend
    model = copy.deepcopy(model).eval()
    wrapped = _QuantWrapped(model.image_encoder.projection).eval()
    wrapped.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(wrapped, inplace=True)
    with torch.no_grad():
        for batch in calibration_batches:
            wrapped(model.image_encoder.backbone(batch))
    torch.ao.quantization.convert(wrapped, inplace=True)
    model.image_encoder.projection = wrapped
    return model


def neighbour_overlap(ref: np.ndarray, test: np.ndarray, k: int = 5) -> float:
    """Mean |topk_ref ∩ topk_test| / k for image->image retrieval within the set (self excluded)."""
    def topk(e):
        sim = e @ e.T
        np.fill_diagonal(sim, -np.inf)
        return np.argsort(-sim, axis=1)[:, :k]
    a, b = topk(ref), topk(test)
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def cross_modal_recall(image_emb: np.ndarray, lidar_emb: np.ndarray, k_values=(1, 5)) -> dict[str, float]:
    sim = image_emb @ lidar_emb.T
    ranks = np.argsort(-sim, axis=1)
    target = np.arange(len(sim))[:, None]
    return {f"recall@{k}": float((ranks[:, :k] == target).any(axis=1).mean()) for k in k_values}


def benchmark_all_modes(
    model: nn.Module,
    images: Sequence,
    calibration_images: Sequence,
    lidar_embeddings: np.ndarray | None = None,
    batch_size: int = 16,
    modes: dict[str, tuple[Callable, float]] | None = None,
) -> dict[str, dict]:
    """
    Args:
        model: trained DualEncoder (FP32, CPU)
        images: real evaluation images (PIL / paths); keep separate from calibration_images
        calibration_images: real images used only to calibrate static quantization
        lidar_embeddings: optional FP32 LiDAR embeddings aligned with `images`
    """
    model = model.cpu().eval()
    base = EdgeMinerInference(model=model)
    calib = [
        torch.stack([base.preprocess_image(im) for im in calibration_images[i:i + batch_size]])
        for i in range(0, len(calibration_images), batch_size)
    ]
    enc = model.image_encoder
    builders = modes or {
        "fp32": (lambda m: m, 0.0),
        "dynamic_head": (dynamic_head, _linear_param_share(enc, enc.projection)),
        "static_head": (lambda m: static_head(m, calib), _linear_param_share(enc, enc.projection)),
        "dynamic_full": (dynamic_full, _linear_param_share(enc, enc)),
    }

    results, ref = {}, None
    for name, (build, share) in builders.items():
        engine = EdgeMinerInference(model=build(model))
        row = engine.benchmark(images, batch_size=batch_size)
        emb = engine.encode_images_batch(images, batch_size=batch_size)
        row["share_of_image_params_quantized"] = round(share, 4)
        if ref is None:
            ref = emb
        cos = np.sum(ref * emb, axis=1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(emb, axis=1))
        row["cosine_to_fp32_mean"] = float(cos.mean())
        row["cosine_to_fp32_min"] = float(cos.min())
        if len(images) > 5:
            row["top5_overlap_with_fp32"] = neighbour_overlap(ref, emb, k=5)
        if lidar_embeddings is not None:
            row.update(cross_modal_recall(emb, lidar_embeddings))
        results[name] = row

    fp32_tp = results["fp32"]["throughput_images_per_sec"]
    for row in results.values():
        row["speedup_vs_fp32"] = round(row["throughput_images_per_sec"] / fp32_tp, 2)
    return results


def to_markdown(results: dict[str, dict]) -> str:
    has_recall = any("recall@5" in r for r in results.values())
    head = "| Mode | Params quantized | ms/img | Speedup | Cosine mean / min | Top-5 overlap |"
    sep = "|---|---:|---:|---:|---:|---:|"
    if has_recall:
        head += " Recall@5 |"
        sep += "---:|"
    lines = [head, sep]
    for name, r in results.items():
        line = (f"| {name} | {100 * r['share_of_image_params_quantized']:.1f}% | {r['ms_per_image']:.1f} "
                f"| {r['speedup_vs_fp32']:.2f}x | {r['cosine_to_fp32_mean']:.4f} / {r['cosine_to_fp32_min']:.4f} "
                f"| {r.get('top5_overlap_with_fp32', float('nan')):.2f} |")
        if has_recall:
            line += f" {r.get('recall@5', float('nan')):.3f} |"
        lines.append(line)
    return "\n".join(lines) + "\n"
