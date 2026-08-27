"""Тесты HTTP-сервиса.

Проверяют поведение и без модели (сервис должен отвечать понятной ошибкой,
а не падать), и с обученной моделью.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from defects import api  # noqa: E402
from defects.config import Config  # noqa: E402
from defects.train import train  # noqa: E402


def png_bytes(size: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (128, 128, 128)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def clear_model_cache():
    api.get_model.cache_clear()
    yield
    api.get_model.cache_clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(api.app)


def test_health_without_model(client, monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_CHECKPOINT", str(tmp_path / "нет-такого.pt"))
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is False
    assert body["classes"] == []


def test_predict_without_model_returns_503(client, monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_CHECKPOINT", str(tmp_path / "нет-такого.pt"))
    response = client.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    assert response.status_code == 503
    assert "Модель не загружена" in response.json()["detail"]


def test_index_page_is_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


@pytest.fixture(scope="module")
def trained_checkpoint(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("data") / "synthetic"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_synthetic.py"),
         "--out", str(data_dir), "--per-class", "12"],
        check=True, capture_output=True,
    )
    out = tmp_path_factory.mktemp("reports")
    cfg = Config(
        data_root=data_dir, image_size=64, batch_size=4, epochs=1,
        num_workers=0, pretrained=False, output_dir=out, run_name="api",
    )
    train(cfg)
    return out / "api" / "best.pt"


def test_predict_with_model(client, monkeypatch, trained_checkpoint):
    monkeypatch.setenv("MODEL_CHECKPOINT", str(trained_checkpoint))
    response = client.post("/predict", files={"file": ("d.png", png_bytes(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in body["probs"]
    assert 0.0 <= body["confidence"] <= 1.0
    assert abs(sum(body["probs"].values()) - 1.0) < 0.01


def test_predict_rejects_non_image(client, monkeypatch, trained_checkpoint):
    monkeypatch.setenv("MODEL_CHECKPOINT", str(trained_checkpoint))
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", "это не картинка".encode(), "text/plain")},
    )
    assert response.status_code == 400
