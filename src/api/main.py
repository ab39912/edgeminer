"""
FastAPI service: embed an uploaded camera image and find similar scenes.

    EDGEMINER_CHECKPOINT=artifacts/checkpoints/best.pt \
    EDGEMINER_INDEX=artifacts/index \
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000

Endpoints
    GET  /health           liveness + whether a model and index are loaded
    POST /embed            image file -> 256-d embedding
    POST /search?k=5       image file -> top-k similar scenes (target=image|lidar)
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_engine = None


def get_engine():
    if _engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    ckpt = os.environ.get("EDGEMINER_CHECKPOINT")
    if ckpt and _engine is None:
        from src.api.inference import EdgeMinerInference

        _engine = EdgeMinerInference(
            checkpoint_path=ckpt,
            index_dir=os.environ.get("EDGEMINER_INDEX"),
            device=os.environ.get("EDGEMINER_DEVICE", "cpu"),
        )
    yield


app = FastAPI(title="EdgeMiner", version="0.2.0", lifespan=lifespan)


class EmbedResponse(BaseModel):
    dim: int
    embedding: list[float]
    latency_ms: float


class Hit(BaseModel):
    sample_token: str
    similarity: float
    index: int


class SearchResponse(BaseModel):
    target: str
    hits: list[Hit]
    latency_ms: float


class Health(BaseModel):
    status: str
    model_loaded: bool
    index_loaded: bool
    index_size: int | None = None


async def _read_image(file: UploadFile) -> bytes:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 10 MB")
    if not data:
        raise HTTPException(status_code=400, detail="Empty upload")
    return data


def _encode(engine, data: bytes):
    try:
        return engine.encode_image(data)
    except Exception as exc:  # PIL raises several types for bad input
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc


@app.get("/health", response_model=Health)
def health() -> Health:
    index = getattr(_engine, "index", None)
    return Health(
        status="ok",
        model_loaded=_engine is not None,
        index_loaded=index is not None,
        index_size=len(index.sample_tokens) if index is not None else None,
    )


@app.post("/embed", response_model=EmbedResponse)
async def embed(file: UploadFile = File(...), engine=Depends(get_engine)) -> EmbedResponse:
    data = await _read_image(file)
    start = time.perf_counter()
    emb = _encode(engine, data)
    return EmbedResponse(dim=len(emb), embedding=[float(x) for x in emb],
                         latency_ms=round(1000 * (time.perf_counter() - start), 2))


@app.post("/search", response_model=SearchResponse)
async def search(
    file: UploadFile = File(...),
    k: int = Query(5, ge=1, le=100),
    target: Literal["image", "lidar"] = "image",
    engine=Depends(get_engine),
) -> SearchResponse:
    if getattr(engine, "index", None) is None:
        raise HTTPException(status_code=503, detail="Index not loaded (set EDGEMINER_INDEX)")
    data = await _read_image(file)
    start = time.perf_counter()
    hits = engine.search(_encode(engine, data), k=k, target_modality=target)
    return SearchResponse(target=target, hits=[Hit(**h) for h in hits],
                          latency_ms=round(1000 * (time.perf_counter() - start), 2))
