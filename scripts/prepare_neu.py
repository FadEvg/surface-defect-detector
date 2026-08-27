"""Подготовка датасета NEU-CLS к раскладке, которую ждёт defects.data.

NEU-CLS (Northeastern University, дефекты поверхности горячекатаного проката):
1800 изображений 200x200, 6 классов по 300 штук —
crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches.

Прямой ссылки, стабильной во времени, у датасета нет: он раздаётся
через страницу лаборатории и зеркала на Kaggle. Поэтому скрипт не качает
сам, а раскладывает то, что вы скачали руками.

Как пользоваться:
 1. Скачайте архив NEU-CLS (например, датасет "NEU Surface Defect Database"
    на Kaggle) и распакуйте куда угодно.
 2. python scripts/prepare_neu.py --src ~/Downloads/NEU-CLS --out data/neu-cls

Скрипт разложит файлы по каталогам классов, определяя класс по префиксу
имени файла (crazing_1.bmp -> crazing/).
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
KNOWN = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def class_of(path: Path) -> str | None:
    stem = path.stem.lower()
    for name in KNOWN:
        if stem.startswith(name.lower()):
            return name
    # запасной вариант: класс = имя родительского каталога
    parent = path.parent.name.lower()
    return parent if parent in {k.lower() for k in KNOWN} else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Разложить NEU-CLS по классам")
    parser.add_argument("--src", required=True, help="каталог с распакованным датасетом")
    parser.add_argument("--out", default="data/neu-cls")
    parser.add_argument("--move", action="store_true", help="переносить, а не копировать")
    args = parser.parse_args()

    src, out = Path(args.src).expanduser(), Path(args.out)
    if not src.exists():
        raise SystemExit(f"Не найден каталог {src}")

    counts: Counter[str] = Counter()
    skipped = 0
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() not in SUFFIXES:
            continue
        name = class_of(path)
        if name is None:
            skipped += 1
            continue
        target_dir = out / name
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / path.name
        if args.move:
            shutil.move(str(path), target)
        else:
            shutil.copy2(path, target)
        counts[name] += 1

    if not counts:
        raise SystemExit(
            "Ни одного файла не распознано. Проверьте, что в --src лежат "
            "изображения NEU-CLS с именами вида crazing_1.bmp."
        )
    print(f"Разложено в {out}:")
    for name, n in sorted(counts.items()):
        print(f"  {name:<18} {n:>5}")
    if skipped:
        print(f"Пропущено файлов с неопознанным классом: {skipped}")


if __name__ == "__main__":
    main()
