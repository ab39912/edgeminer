"""
Inference engine: load a trained checkpoint, embed images, search the FAISS index.

Shared by the FastAPI service, the scripts and the tests.
"""

from __future__ import annotations

import io
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Union

import numpy as np
import torch
from PIL import Image

from src.data.nuscenes_loader import image_transform
from src.models.dual_encoder import DualEncoder

ImageLike = Union[Image.Image, bytes, str, Path]


class EdgeMinerInference:
    """
    engine = EdgeMinerInference("artifacts/checkpoints/best.pt", index_dir="artifacts/index")
    emb = engine.encode_image(pil_image)
    hits = engine.search(emb, k=5)
    """

    def __init__(
        self,
        checkpoint_path: str | None = None,
        index_dir: str | None = None,
        device: str = "cpu",
        image_size: int = 224,
        embed_dim: int = 256,
        model: torch.nn.Module | None = None,
    ):
        self.device = torch.device(device)
        self.transform = image_transform(image_size)
        if model is None:
            if checkpoint_path is None:
                raise ValueError("Pass either checkpoint_path or model")
            model = self._load_model(checkpoint_path, embed_dim)
        self.model = model.to(self.device).eval()
        self.checkpoint_path = checkpoint_path

        self.index = None
        if index_dir is not None:
            from src.retrieval.faiss_index import EdgeMinerIndex

            if not Path(index_dir).exists():
                raise FileNotFoundError(f"Index directory not found: {index_dir}")
            self.index = EdgeMinerIndex.load(index_dir)

    def _load_model(self, checkpoint_path: str, embed_dim: int) -> torch.nn.Module:
        # Our own checkpoints contain the config dict, so weights_only=False is needed.
        # Only load checkpoints you produced yourself.
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model_cfg = ckpt.get("config", {}).get("model", {"embed_dim": embed_dim})
        model = DualEncoder(**model_cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        return model

    # ---------- preprocessing ----------

    def preprocess_image(self, image: ImageLike) -> torch.Tensor:
        """PIL image, raw bytes or file path -> (3, H, W) normalised tensor."""
        if isinstance(image, bytes):
            image = Image.open(io.BytesIO(image))
        elif isinstance(image, (str, Path)):
            image = Image.open(image)
        elif not isinstance(image, Image.Image):
            raise TypeError(f"Unsupported image type: {type(image)}")
        return self.transform(image.convert("RGB"))

    # ---------- encoding ----------

    @torch.no_grad()
    def encode_image(self, image: ImageLike) -> np.ndarray:
        """One image -> (D,) L2-normalised embedding."""
        return self.encode_images_batch([image])[0]

    @torch.no_grad()
    def encode_images_batch(self, images: Sequence[ImageLike], batch_size: int = 16) -> np.ndarray:
        """N images -> (N, D) embeddings, processed in fixed-size chunks to bound memory."""
        out: list[np.ndarray] = []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.preprocess_image(im) for im in images[i:i + batch_size]])
            out.append(self.model.image_encoder(batch.to(self.device)).cpu().numpy())
        return np.concatenate(out, axis=0)

    # ---------- retrieval ----------

    def search(self, query_embedding: np.ndarray, k: int = 5, target_modality: str = "image") -> list[dict]:
        if self.index is None:
            raise RuntimeError("No FAISS index loaded; pass index_dir.")
        return self.index.query_with_vector(query_embedding, target_modality=target_modality, k=k)

    # ---------- diagnostics ----------

    def benchmark(self, images: Sequence[ImageLike], batch_size: int = 16, warmup: int = 1) -> dict:
        """Throughput/latency on the given (ideally real) images, after `warmup` batches."""
        for _ in range(warmup):
            self.encode_images_batch(images[:batch_size], batch_size=batch_size)
        start = time.perf_counter()
        self.encode_images_batch(images, batch_size=batch_size)
        elapsed = time.perf_counter() - start
        return {
            "num_images": len(images),
            "batch_size": batch_size,
            "throughput_images_per_sec": round(len(images) / elapsed, 2),
            "ms_per_image": round(1000 * elapsed / len(images), 2),
            "device": str(self.device),
            "threads": torch.get_num_threads(),
        }
