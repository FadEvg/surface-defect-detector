"""Обучение baseline-классификатора дефектов.

Запуск:
    python -m defects.train --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import Config
from .data import build_dataloaders
from .evaluate import (
    collect_predictions,
    compute_metrics,
    save_confusion_matrix,
    save_metrics,
)
from .model import build_model, resolve_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, criterion, optimizer=None) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)

    if seen == 0:
        return 0.0, 0.0
    return total_loss / seen, correct / seen


def train(cfg: Config) -> dict:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    loaders, classes = build_dataloaders(cfg)
    print(f"Классы ({len(classes)}): {', '.join(classes)}")
    for part, loader in loaders.items():
        print(f"  {part:<5} {len(loader.dataset):>5} изображений")
    print(f"Устройство: {device}")

    model = build_model(cfg.backbone, len(classes), cfg.pretrained, cfg.freeze_backbone).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    best_val_acc, history = -1.0, []
    started = time.time()

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = run_epoch(model, loaders["train"], device, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, loaders["val"], device, criterion)
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
             "val_loss": val_loss, "val_acc": val_acc}
        )
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {"state_dict": model.state_dict(), "classes": classes,
                 "config": cfg.to_dict()},
                run_dir / "best.pt",
            )
            marker = "  <- лучшая"
        print(
            f"эпоха {epoch:>2}/{cfg.epochs}  "
            f"train loss {train_loss:.4f} acc {train_acc:.3f}  |  "
            f"val loss {val_loss:.4f} acc {val_acc:.3f}{marker}"
        )

    # финальная оценка — на тесте, лучшим чекпоинтом
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    y_true, y_pred = collect_predictions(model, loaders["test"], device)
    metrics = compute_metrics(y_true, y_pred, classes)
    metrics["train_minutes"] = round((time.time() - started) / 60, 2)
    metrics["samples_per_class"] = cfg.samples_per_class
    metrics["n_train"] = len(loaders["train"].dataset)

    save_metrics(metrics, run_dir / "metrics.json")
    save_confusion_matrix(metrics["confusion_matrix"], classes, run_dir / "confusion_matrix.png")
    (run_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"\nТест: accuracy {metrics['accuracy']:.3f}, "
        f"macro-F1 {metrics['f1_macro']:.3f}  →  {run_dir}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение классификатора дефектов")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--epochs", type=int, help="переопределить число эпох")
    parser.add_argument("--samples-per-class", type=int, help="ограничить обучающую выборку")
    parser.add_argument("--run-name", help="имя запуска (каталог в reports/)")
    parser.add_argument("--data-root", help="переопределить путь к данным")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    if args.epochs:
        cfg.epochs = args.epochs
    if args.samples_per_class:
        cfg.samples_per_class = args.samples_per_class
    if args.run_name:
        cfg.run_name = args.run_name
    if args.data_root:
        cfg.data_root = Path(args.data_root)
    train(cfg)


if __name__ == "__main__":
    main()
