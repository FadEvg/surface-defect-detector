"""Смоук-тесты: пайплайн должен собираться и обучаться на крошечных данных.

    pytest -q
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from defects.config import Config  # noqa: E402
from defects.data import build_dataloaders, scan_classes, split_items  # noqa: E402
from defects.model import build_model  # noqa: E402
from defects.train import train  # noqa: E402


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("data") / "synthetic"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_synthetic.py"),
         "--out", str(out), "--per-class", "12"],
        check=True, capture_output=True,
    )
    return out


def test_synthetic_generator_creates_classes(tiny_dataset):
    classes, per_class = scan_classes(tiny_dataset)
    assert len(classes) == 4
    assert all(len(files) == 12 for files in per_class.values())


def test_split_is_stratified_and_deterministic(tiny_dataset):
    classes, per_class = scan_classes(tiny_dataset)
    a = split_items(per_class, classes, 0.2, 0.2, seed=1)
    b = split_items(per_class, classes, 0.2, 0.2, seed=1)
    assert a == b, "разбиение должно быть воспроизводимым при одном seed"

    everything = [p for part in a.values() for p, _ in part]
    assert len(everything) == len(set(everything)), "изображение не должно попасть в два сплита"

    train_labels = {label for _, label in a["train"]}
    assert train_labels == set(range(len(classes))), "в train должны быть все классы"


def test_samples_per_class_limits_only_train(tiny_dataset):
    classes, per_class = scan_classes(tiny_dataset)
    full = split_items(per_class, classes, 0.2, 0.2, seed=1)
    limited = split_items(per_class, classes, 0.2, 0.2, seed=1, samples_per_class=3)
    assert len(limited["train"]) == 3 * len(classes)
    assert len(limited["val"]) == len(full["val"])
    assert len(limited["test"]) == len(full["test"])


def test_model_output_shape():
    model = build_model("resnet18", num_classes=4, pretrained=False)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 4)


def test_dataloader_batch_shape(tiny_dataset):
    cfg = Config(data_root=tiny_dataset, image_size=64, batch_size=4, num_workers=0)
    loaders, classes = build_dataloaders(cfg)
    images, labels = next(iter(loaders["train"]))
    assert images.shape[1:] == (3, 64, 64)
    assert labels.max() < len(classes)


def test_training_runs_end_to_end(tiny_dataset, tmp_path):
    cfg = Config(
        data_root=tiny_dataset,
        image_size=64,
        batch_size=4,
        epochs=1,
        num_workers=0,
        pretrained=False,
        output_dir=tmp_path,
        run_name="smoke",
    )
    metrics = train(cfg)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert (tmp_path / "smoke" / "best.pt").exists()
    assert (tmp_path / "smoke" / "metrics.json").exists()
    assert (tmp_path / "smoke" / "confusion_matrix.png").exists()
