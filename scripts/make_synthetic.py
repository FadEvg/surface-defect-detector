"""Синтетический датасет в формате NEU-CLS.

Нужен для двух вещей: прогнать пайплайн за минуту без скачивания данных
и проверить, что всё собрано правильно (см. tests/).

    python scripts/make_synthetic.py --out data/synthetic --per-class 40
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["clean", "scratch", "pitting", "inclusion"]
SIZE = 200


def base_texture(rng: random.Random) -> Image.Image:
    """Шероховатая поверхность: шум + лёгкий градиент."""
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(140, 18, (SIZE, SIZE))
    gradient = np.linspace(-12, 12, SIZE)[None, :]
    array = np.clip(noise + gradient, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="L").convert("RGB")


def draw_defect(image: Image.Image, kind: str, rng: random.Random) -> Image.Image:
    draw = ImageDraw.Draw(image)
    if kind == "scratch":
        for _ in range(rng.randint(1, 3)):
            x0, y0 = rng.randrange(SIZE), rng.randrange(SIZE)
            x1 = x0 + rng.randint(-90, 90)
            y1 = y0 + rng.randint(-20, 20)
            draw.line((x0, y0, x1, y1), fill=rng.randint(40, 80), width=rng.randint(1, 3))
    elif kind == "pitting":
        for _ in range(rng.randint(12, 30)):
            x, y = rng.randrange(SIZE), rng.randrange(SIZE)
            r = rng.randint(1, 4)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=rng.randint(30, 70))
    elif kind == "inclusion":
        x, y = rng.randrange(30, SIZE - 30), rng.randrange(30, SIZE - 30)
        r = rng.randint(10, 22)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=rng.randint(190, 235))
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description="Генерация синтетического датасета")
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    for name in CLASSES:
        (out / name).mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            image = base_texture(rng)
            if name != "clean":
                image = draw_defect(image, name, rng)
            image.save(out / name / f"{name}_{i:04d}.png")
    total = args.per_class * len(CLASSES)
    print(f"Готово: {total} изображений, {len(CLASSES)} классов → {out}")


if __name__ == "__main__":
    main()
