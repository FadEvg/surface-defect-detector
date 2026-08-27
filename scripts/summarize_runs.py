"""Сводная таблица по всем прогонам из reports/.

Читает reports/<run>/metrics.json и собирает их в одну таблицу — чтобы
сравнивать эксперименты в одном месте, а не открывать папки по очереди.
Именно отсюда берутся числа для кривой «качество от объёма выборки».

    python scripts/summarize_runs.py
    python scripts/summarize_runs.py --reports reports --out reports/summary
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

COLUMNS = ["run", "samples_per_class", "n_train", "accuracy", "f1_macro", "train_minutes"]


def collect(reports_dir: Path) -> list[dict]:
    rows = []
    for metrics_path in sorted(reports_dir.glob("*/metrics.json")):
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "run": metrics_path.parent.name,
                "samples_per_class": data.get("samples_per_class") or "все",
                "n_train": data.get("n_train", ""),
                "accuracy": round(data.get("accuracy", 0), 4),
                "f1_macro": round(data.get("f1_macro", 0), 4),
                "train_minutes": data.get("train_minutes", ""),
            }
        )
    # прогоны с меньшей выборкой — выше, так таблица читается как кривая
    def sort_key(row):
        value = row["samples_per_class"]
        return (float("inf"), row["run"]) if value == "все" else (value, row["run"])

    return sorted(rows, key=sort_key)


def to_markdown(rows: list[dict]) -> str:
    header = "| " + " | ".join(COLUMNS) + " |"
    sep = "|" + "|".join(["---"] * len(COLUMNS)) + "|"
    body = ["| " + " | ".join(str(row[c]) for c in COLUMNS) + " |" for row in rows]
    return "\n".join([header, sep, *body])


def main() -> None:
    parser = argparse.ArgumentParser(description="Свести прогоны в одну таблицу")
    parser.add_argument("--reports", default="reports")
    parser.add_argument("--out", default="reports/summary", help="без расширения")
    args = parser.parse_args()

    reports_dir = Path(args.reports)
    rows = collect(reports_dir)
    if not rows:
        raise SystemExit(
            f"В {reports_dir} нет ни одного metrics.json. Сначала обучите модель."
        )

    table = to_markdown(rows)
    print(table)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nСохранено: {out.with_suffix('.md')} и {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
