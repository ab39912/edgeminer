"""API tests with a stub engine (no checkpoint or index needed)."""

import io

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

import src.api.main as api  # noqa: E402


class StubIndex:
    sample_tokens = ["a", "b", "c"]


class StubEngine:
    index = StubIndex()

    def encode_image(self, data: bytes):
        Image.open(io.BytesIO(data)).verify()
        return np.ones(4) / 2

    def search(self, emb, k=5, target_modality="image"):
        return [{"sample_token": t, "similarity": 0.9, "index": i}
                for i, t in enumerate(StubIndex.sample_tokens[:k])]


def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "_engine", StubEngine())
    return TestClient(api.app)


def test_health(client):
    body = client.get("/health").json()
    assert body["model_loaded"] and body["index_loaded"] and body["index_size"] == 3


def test_embed(client):
    r = client.post("/embed", files={"file": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 200 and r.json()["dim"] == 4


def test_search(client):
    r = client.post("/search?k=2&target=lidar", files={"file": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    assert [h["sample_token"] for h in r.json()["hits"]] == ["a", "b"]


def test_bad_image_is_400(client):
    r = client.post("/embed", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_no_model_is_503(monkeypatch):
    monkeypatch.setattr(api, "_engine", None)
    r = TestClient(api.app).post("/embed", files={"file": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 503
