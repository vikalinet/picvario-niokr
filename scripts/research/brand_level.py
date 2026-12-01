"""Метрики на уровне брендов: варианты написания сводятся к базовому имени.

Протокол определяет 47 брендов и 62 варианта написания (`adidas`, `adidas1`,
`adidas_text`). Пайплайн регистрирует варианты как отдельные классы, поэтому
его mAP строже протокольного: ошибка между `adidas` и `adidas1` считается
ошибкой класса. Для отчёта нужны обе величины:

* вариант-уровень — как считает пайплайн, строгая оценка;
* бренд-уровень — как в цели ТЗ и в estimand, 47 классов.

Пересчёт идёт по уже сохранённым `predictions_*.json` и `truth_*.json`,
поэтому повторный прогон не нужен. Зависимостей кроме стандартной библиотеки
и `logo_service.metrics` нет: сводку можно пересобрать без torch.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from logo_service.metrics import mean_ap  # noqa: E402


def brand_base(label: str) -> str:
    """Базовое имя бренда: «adidas1» и «adidas_text» — это «adidas»."""
    return re.sub(r"\d+$", "", label.split("_")[0])


def merge(predictions: list[dict], truth: dict) -> tuple[list[dict], dict]:
    merged_predictions = [{**item, "class_name": brand_base(item["class_name"])} for item in predictions]
    merged_truth = {
        file: [{**obj, "label": brand_base(obj["label"])} for obj in objects] for file, objects in truth.items()
    }
    return merged_predictions, merged_truth


def metrics_from_files(predictions_path: Path, truth_path: Path, iou: float = 0.5) -> dict:
    predictions = json.loads(Path(predictions_path).read_text(encoding="utf-8"))
    truth = json.loads(Path(truth_path).read_text(encoding="utf-8"))
    merged_predictions, merged_truth = merge(predictions, truth)
    return {
        "mAP@0.5 (VOC)": round(mean_ap(merged_predictions, merged_truth, iou, "voc"), 4),
        "brands": len({obj["label"] for objects in merged_truth.values() for obj in objects}),
        "variants": len(
            {obj["label"] for objects in truth.values() for obj in objects}
            | {item["class_name"] for item in predictions}
        ),
    }


def metrics_for_run(run_results_dir: Path, tag: str) -> dict:
    """Бренд-уровень для прогона; пустой словарь, если сырых файлов нет."""
    predictions = run_results_dir / f"predictions_{tag}.json"
    truth = run_results_dir / f"truth_{tag}.json"
    if not predictions.exists() or not truth.exists():
        return {}
    return metrics_from_files(predictions, truth)
