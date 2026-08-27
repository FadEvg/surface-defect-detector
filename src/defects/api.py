"""HTTP-сервис вокруг обученной модели.

Запуск:
    MODEL_CHECKPOINT=reports/baseline/best.pt uvicorn defects.api:app --reload

Эндпоинты:
    GET  /         простая форма для ручной проверки
    GET  /health   жив ли сервис и загружена ли модель
    POST /predict  multipart с полем file — фотография детали
"""

from __future__ import annotations

import io
import os
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

from .data import build_transforms
from .model import resolve_device
from .predict import load_checkpoint

DEFAULT_CHECKPOINT = "reports/baseline/best.pt"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title="Детекция дефектов поверхности",
    description="Принимает фотографию детали, возвращает тип дефекта и уверенность модели.",
    version="0.1.0",
)


@lru_cache(maxsize=1)
def get_model():
    """Модель грузится один раз при первом обращении и живёт в памяти процесса."""
    path = Path(os.getenv("MODEL_CHECKPOINT", DEFAULT_CHECKPOINT))
    if not path.exists():
        return None
    device = resolve_device()
    model, classes, cfg = load_checkpoint(path, device)
    _, eval_tf = build_transforms(cfg["image_size"])
    return model, classes, eval_tf, device


@app.get("/health")
def health() -> dict:
    loaded = get_model()
    return {
        "status": "ok",
        "model_loaded": loaded is not None,
        "checkpoint": os.getenv("MODEL_CHECKPOINT", DEFAULT_CHECKPOINT),
        "classes": loaded[1] if loaded else [],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    loaded = get_model()
    if loaded is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Модель не загружена. Обучите её (python -m defects.train) "
                "или укажите путь к чекпоинту в переменной MODEL_CHECKPOINT."
            ),
        )
    model, classes, eval_tf, device = loaded

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Пустой файл.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Файл больше 10 МБ.")

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400, detail="Не удалось прочитать файл как изображение."
        )

    with torch.no_grad():
        probs = torch.softmax(model(eval_tf(image).unsqueeze(0).to(device)), dim=1)[0]
    idx = int(probs.argmax())

    return {
        "filename": file.filename,
        "label": classes[idx],
        "confidence": round(float(probs[idx]), 4),
        "probs": {c: round(float(p), 4) for c, p in zip(classes, probs)},
    }


FORM = """<!doctype html>
<meta charset="utf-8"><title>Детекция дефектов</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:640px;margin:60px auto;padding:0 20px;line-height:1.6}
 h1{font-size:24px;margin:0 0 4px} p{color:#555;margin:0 0 24px}
 input[type=file]{display:block;margin:0 0 16px}
 button{font:inherit;padding:8px 18px;cursor:pointer}
 pre{background:#f4f4f2;padding:14px;border-radius:4px;overflow-x:auto;font-size:13px}
</style>
<h1>Детекция дефектов поверхности</h1>
<p>Загрузите фотографию детали — модель определит тип дефекта.</p>
<form id="f"><input type="file" name="file" accept="image/*" required><button>Проверить</button></form>
<pre id="out">Результат появится здесь.</pre>
<script>
document.getElementById('f').onsubmit = async (e) => {
  e.preventDefault();
  const out = document.getElementById('out');
  out.textContent = 'Считаю…';
  const r = await fetch('/predict', {method:'POST', body:new FormData(e.target)});
  out.textContent = JSON.stringify(await r.json(), null, 2);
};
</script>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return FORM
