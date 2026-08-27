"""Инференс на одном изображении или каталоге.

    python -m defects.predict --checkpoint reports/baseline/best.pt --input path/to/img.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from .data import IMAGE_SUFFIXES, build_transforms
from .model import build_model, resolve_device


def load_checkpoint(path: Path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    cfg = ckpt["config"]
    model = build_model(cfg["backbone"], len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, classes, cfg


@torch.no_grad()
def predict_paths(paths: list[Path], model, classes, image_size, device) -> list[dict]:
    _, eval_tf = build_transforms(image_size)
    results = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        tensor = eval_tf(image).unsqueeze(0).to(device)
        probs = torch.softmax(model(tensor), dim=1)[0].cpu()
        idx = int(probs.argmax())
        results.append(
            {
                "path": str(path),
                "label": classes[idx],
                "confidence": round(float(probs[idx]), 4),
                "probs": {c: round(float(p), 4) for c, p in zip(classes, probs)},
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Классификация дефекта на изображении")
    parser.add_argument("--checkpoint", default="reports/baseline/best.pt")
    parser.add_argument("--input", required=True, help="файл или каталог с изображениями")
    args = parser.parse_args()

    device = resolve_device()
    model, classes, cfg = load_checkpoint(Path(args.checkpoint), device)

    target = Path(args.input)
    paths = (
        [target]
        if target.is_file()
        else sorted(p for p in target.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    )
    if not paths:
        raise SystemExit(f"Не найдено изображений в {target}")

    for res in predict_paths(paths, model, classes, cfg["image_size"], device):
        print(f"{Path(res['path']).name:<40} {res['label']:<20} {res['confidence']:.3f}")


if __name__ == "__main__":
    main()
