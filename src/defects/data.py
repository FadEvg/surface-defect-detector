"""Загрузка датасета дефектов.

Ожидается раскладка вида:
    data_root/<имя_класса>/<файл>.(jpg|png|bmp)

В этом формате лежит NEU-CLS и синтетический датасет из scripts/make_synthetic.py.
Разбиение на train/val/test делается детерминированно от seed, чтобы
результаты воспроизводились.
"""

from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


class DefectDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], classes: list[str], tf):
        self.items = items
        self.classes = classes
        self.tf = tf

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        # дефекты — почти всегда grayscale; приводим к 3 каналам ради ImageNet-весов
        image = Image.open(path).convert("RGB")
        return self.tf(image), label


def scan_classes(data_root: Path) -> tuple[list[str], dict[str, list[Path]]]:
    """Возвращает отсортированный список классов и файлы по классам."""
    if not data_root.exists():
        raise FileNotFoundError(
            f"Не найден каталог с данными: {data_root}. "
            "Скачайте датасет (scripts/download_neu.py) или сгенерируйте "
            "синтетический (scripts/make_synthetic.py)."
        )
    per_class: dict[str, list[Path]] = {}
    for class_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        files = sorted(
            p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES
        )
        if files:
            per_class[class_dir.name] = files
    if not per_class:
        raise FileNotFoundError(f"В {data_root} нет подкаталогов с изображениями.")
    return sorted(per_class), per_class


def split_items(
    per_class: dict[str, list[Path]],
    classes: list[str],
    val_fraction: float,
    test_fraction: float,
    seed: int,
    samples_per_class: int | None = None,
) -> dict[str, list[tuple[Path, int]]]:
    """Стратифицированное разбиение: доли считаются внутри каждого класса.

    samples_per_class ограничивает ТОЛЬКО обучающую часть — так моделируется
    работа при малой размеченной выборке, при этом val и test остаются полными
    и метрики сравнимы между запусками.
    """
    rng = random.Random(seed)
    splits: dict[str, list[tuple[Path, int]]] = {"train": [], "val": [], "test": []}

    for label, name in enumerate(classes):
        files = list(per_class[name])
        rng.shuffle(files)
        n = len(files)
        n_test = max(1, int(round(n * test_fraction)))
        n_val = max(1, int(round(n * val_fraction)))
        test, val, train = files[:n_test], files[n_test : n_test + n_val], files[n_test + n_val :]
        if samples_per_class is not None:
            train = train[:samples_per_class]
        for part, chunk in (("train", train), ("val", val), ("test", test)):
            splits[part].extend((p, label) for p in chunk)

    for part in splits:
        rng.shuffle(splits[part])
    return splits


def build_transforms(image_size: int) -> tuple:
    """Аугментации намеренно скромные: дефект — это локальный признак,
    агрессивные преобразования его разрушают."""
    norm = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            norm,
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            norm,
        ]
    )
    return train_tf, eval_tf


def build_dataloaders(cfg) -> tuple[dict[str, DataLoader], list[str]]:
    classes, per_class = scan_classes(Path(cfg.data_root))
    splits = split_items(
        per_class,
        classes,
        cfg.val_fraction,
        cfg.test_fraction,
        cfg.seed,
        cfg.samples_per_class,
    )
    train_tf, eval_tf = build_transforms(cfg.image_size)

    loaders = {}
    for part, items in splits.items():
        tf = train_tf if part == "train" else eval_tf
        dataset = DefectDataset(items, classes, tf)
        loaders[part] = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=(part == "train"),
            num_workers=cfg.num_workers,
            generator=torch.Generator().manual_seed(cfg.seed),
        )
    return loaders, classes
