"""Персистентная галерея на диске (work/ — не в git, демо-данные, не продукт).

Формат: {"photos": {photo_id: {image_id, filename}}, "faces": [{face_id, name,
photo_id, bbox_frac, crop_id, emb}]} — галерея по кадрам, не по лицам: один
загруженный файл хранится один раз, даже если на нём много лиц.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from face_service.pipeline import MODELS, ROOT, to_b64_jpeg

GALLERY_DIR = ROOT / "work" / "gallery"
GALLERY_INDEX = GALLERY_DIR / "index.json"

RESULTS_DIR = ROOT / "work" / "webapp_results"


def load_gallery() -> dict:
    if not GALLERY_INDEX.exists():
        return {"photos": {}, "faces": []}
    return json.loads(GALLERY_INDEX.read_text(encoding="utf-8"))


def save_gallery(data: dict) -> None:
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    GALLERY_INDEX.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def gallery_by_name(data: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for f in data["faces"]:
        out.setdefault(f["name"], []).append(f)
    return out


def gallery_thumb(face: dict) -> str | None:
    img = cv2.imread(str(GALLERY_DIR / face["crop_id"]))
    return to_b64_jpeg(img) if img is not None else None


def rank_against_gallery(emb: dict, data: dict, heavy_model: str, include_thumb: bool = True) -> list[dict]:
    """Сходство лица со всеми людьми галереи (эталон — среднее по их лицам), по убыванию тяжёлой модели.

    include_thumb=False — без чтения/перекодирования миниатюры (видео вызывает
    это на каждое лицо каждого взятого кадра, миниатюра там не нужна)."""
    ranking = []
    for gal_name, faces in gallery_by_name(data).items():
        sims = {}
        for label in MODELS:
            templ = np.mean([np.array(f["emb"][label]) for f in faces], axis=0)
            templ /= np.linalg.norm(templ)
            sims[label] = round(float(np.dot(emb[label], templ)), 4)
        thumb = gallery_thumb(faces[0]) if include_thumb else None
        ranking.append({"name": gal_name, "n_photos": len(faces), "sims": sims, "crop_b64": thumb})
    ranking.sort(key=lambda r: r["sims"][heavy_model], reverse=True)
    return ranking


def save_result(kind: str, summary: str, thumb_b64: str | None, payload: dict, version: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%f")
    record = {"kind": kind, "timestamp": ts, "summary": summary, "model_version": version,
               "thumb_b64": thumb_b64, **payload}
    (RESULTS_DIR / f"{ts}_{kind}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
