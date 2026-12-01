"""Версия пайплайна, замер разрыва между подгруппами (не живые данные), история запросов."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from face_service.gallery import RESULTS_DIR
from face_service.pipeline import ROOT

router = APIRouter(tags=["demo"])

VERSION = json.loads((Path(__file__).resolve().parents[1] / "version.json").read_text(encoding="utf-8"))


@router.get("/api/version")
def version() -> dict:
    return VERSION


@router.get("/api/gap")
def gap() -> dict:
    """Разрыв TAR@FAR=10⁻³ между подгруппами BFW по трём моделям — замер
    experiments/2026-10-17_backbones_bfw, не живые данные (подгрупп у
    загруженных пользователем фото не знаем)."""
    path = ROOT / "scripts" / "bfw_subgroup_tar.json"
    if not path.exists():
        raise HTTPException(404, "файл замера не найден: scripts/bfw_subgroup_tar.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    model_names = ["MobileFaceNet", "ResNet50", "ResNet100"]
    gaps = {m: round(max(data[m]) - min(data[m]), 1) for m in model_names}
    return {"groups": data["groups"], "models": {m: data[m] for m in model_names},
            "gap_pp": gaps, "target_pp": 2.0,
            "source": "experiments/2026-10-17_backbones_bfw (A10, BFW, 20 тыс. фото)"}


@router.get("/api/results")
def results(limit: int = 30) -> dict:
    if not RESULTS_DIR.exists():
        return {"results": []}
    files = sorted(RESULTS_DIR.glob("*.json"), reverse=True)[:limit]
    out = []
    for f in files:
        r = json.loads(f.read_text(encoding="utf-8"))
        out.append({"timestamp": r["timestamp"], "kind": r["kind"], "summary": r["summary"],
                    "model_version": r["model_version"], "thumb_b64": r.get("thumb_b64")})
    return {"results": out}


DEMO_DIR = ROOT / "work" / "demo"


@router.get("/api/demo/samples")
def demo_samples() -> dict:
    """Готовые демо-ассеты: фото-запросы и ролик (собирает scripts/make_demo_assets.py).

    Нужны, чтобы показать сервис без подготовки файлов: лицо на демо-фото
    ищется в галерее, а в демо-ролике видно, кто и когда появился. Если
    ассетов нет (свежая установка) — отдаём пустой список, интерфейс
    покажет обычные формы загрузки."""
    index = DEMO_DIR / "index.json"
    if not index.exists():
        return {"photos": [], "video": None}
    data = json.loads(index.read_text(encoding="utf-8"))
    return {"photos": data.get("photos", []), "video": data.get("video")}
