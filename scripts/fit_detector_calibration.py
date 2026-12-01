"""Калибровка уверенности детекторов для объединения через WBF/ProbEn.

Зачем: у OWL-ViT оценка — сходство с запросом «логотип» (обычно 0,05–0,3), у
дообученного Faster R-CNN — вероятность класса. Складывать их без перевода в
общую шкалу нельзя. Здесь обе оценки переводятся в вероятность «здесь есть
логотип» логистической функцией p = σ(a·s + b); параметры подбираются на dev
QMUL-P, а не на тесте, и сохраняются до прогона L19.

Метка для калибровки класс-агностична: предложение положительно, если
перекрывает любой размеченный логотип при IoU ≥ 0,5. Бренд при этом не важен —
калибруется вопрос «логотип или фон», а не «какой бренд».

    python scripts/fit_detector_calibration.py \
        --manifest data/raw/qmul_openlogo/subset_manifest.json \
        --images-dir data/raw/qmul_openlogo/JPEGImages \
        --finetuned-weights models/detector_new.pt \
        --out-dir models/calibration

Результат: calibration_owlvit.json и calibration_finetuned.json в формате
`{"a": ..., "b": ..., "prior": ...}`, который читает
`logo_service.detector.ensemble_proposals.Calibration`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[0] + first[2], second[0] + second[2])
    y1 = min(first[1] + first[3], second[1] + second[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return intersection / union if union > 0 else 0.0


def absolute_boxes(entry: dict) -> list[tuple[float, float, float, float]]:
    """Разметка кадра в абсолютных координатах.

    В манифесте QMUL-P рамки относительные; на всякий случай поддерживаются и
    абсолютные: если координаты больше 1,5, они уже в пикселях.
    """
    width, height = entry["width"], entry["height"]
    boxes = []
    for detection in entry.get("detections", []):
        x, y, w, h = detection["bbox_rel"]
        if max(abs(x), abs(y), abs(w), abs(h)) <= 1.5:
            x, y, w, h = x * width, y * height, w * width, h * height
        boxes.append((float(x), float(y), float(w), float(h)))
    return boxes


def fit_logistic(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Логистическая регрессия с одним признаком: p = σ(a·s + b).

    Реализовано методом Ньютона, без sklearn: на сервере не нужен лишний
    пакет, а задача на два параметра решается за десяток итераций.
    """
    labels = labels.astype(float)
    if labels.min() == labels.max():
        return 1.0, 0.0
    design = np.column_stack([scores, np.ones_like(scores)])
    weights = np.zeros(2)
    for _ in range(100):
        logits = np.clip(design @ weights, -35, 35)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        gradient = design.T @ (probabilities - labels)
        curvature = (design * (probabilities * (1 - probabilities))[:, None]).T @ design
        curvature += np.eye(2) * 1e-9
        step = np.linalg.solve(curvature, gradient)
        weights -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return float(weights[0]), float(weights[1])


def collect(proposer, entries: list[dict], images_dir: Path, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    scores: list[float] = []
    labels: list[int] = []
    for index, entry in enumerate(entries, start=1):
        path = images_dir / entry["file"]
        with Image.open(path) as raw:
            image = raw.convert("RGB")
        proposals = proposer.propose(image, top_k=top_k, max_area_fraction=0.9)
        truth = absolute_boxes(entry)
        for proposal in proposals:
            x, y, w, h = proposal.bbox
            best = max((iou((x, y, w, h), box) for box in truth), default=0.0)
            scores.append(float(proposal.objectness))
            labels.append(int(best >= 0.5))
        if index % 50 == 0:
            print(f"  {index}/{len(entries)}", flush=True)
    return np.array(scores, dtype=float), np.array(labels, dtype=int)


def save(name: str, scores: np.ndarray, labels: np.ndarray, entry: dict, out_dir: Path) -> dict:
    a, b = fit_logistic(scores, labels)
    prior = float(labels.mean()) if labels.size else 0.5
    payload = {
        "a": round(a, 6),
        "b": round(b, 6),
        "prior": round(min(max(prior, 1e-6), 1 - 1e-6), 6),
        "n_proposals": int(scores.size),
        "positives": int(labels.sum()),
        "frames": entry.get("frames"),
        "manifest_sha256": entry.get("manifest_sha256"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "калибровка на dev QMUL-P; метка — предложение перекрывает любой логотип при IoU ≥ 0,5",
    }
    path = out_dir / f"calibration_{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  {path}: a={a:.4f} b={b:.4f} prior={prior:.4f} (n={scores.size})")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--finetuned-weights", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "models" / "calibration")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="ограничить число dev-кадров")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest.get("dev") or []
    if args.limit:
        entries = entries[: args.limit]
    if not entries:
        print("В манифесте нет dev-кадров: калибровать не на чем.", file=sys.stderr)
        return 2

    import hashlib

    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    meta = {"frames": len(entries), "manifest_sha256": digest}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from logo_service.detector.finetuned_proposals import FinetunedProposer
    from logo_service.detector.owlvit_proposals import OwlVitProposer

    print(f"OWL-ViT, dev-кадров: {len(entries)}", flush=True)
    scores, labels = collect(OwlVitProposer(), entries, args.images_dir, args.top_k)
    save("owlvit", scores, labels, meta, args.out_dir)

    print(f"Faster R-CNN, dev-кадров: {len(entries)}", flush=True)
    scores, labels = collect(
        FinetunedProposer(args.finetuned_weights), entries, args.images_dir, args.top_k
    )
    save("finetuned", scores, labels, meta, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
