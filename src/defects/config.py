"""Конфигурация эксперимента: читается из YAML, всё в одном месте."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml


@dataclass
class Config:
    # данные
    data_root: Path = Path("data/neu-cls")
    image_size: int = 200
    val_fraction: float = 0.2
    test_fraction: float = 0.2

    # модель
    backbone: str = "resnet18"
    pretrained: bool = True
    freeze_backbone: bool = False

    # обучение
    epochs: int = 10
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2

    # доля размеченных примеров на класс: ключевой параметр для темы
    # «детекция при малой обучающей выборке». None — использовать всё.
    samples_per_class: int | None = None

    # прочее
    seed: int = 42
    device: str = "auto"
    run_name: str = "baseline"
    output_dir: Path = Path("reports")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Неизвестные ключи в конфиге: {sorted(unknown)}")
        raw["data_root"] = Path(raw.get("data_root", cls.data_root))
        raw["output_dir"] = Path(raw.get("output_dir", cls.output_dir))
        return cls(**raw)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["data_root"] = str(self.data_root)
        d["output_dir"] = str(self.output_dir)
        return d

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run_name
