"""Галерея по КАДРАМ (не по лицам): один загруженный файл = одна карточка,
все лица на нём — рамки с текущими именами."""

from __future__ import annotations

import csv
import io
import uuid

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from face_service.api.routes_demo import VERSION
from face_service.gallery import (
    GALLERY_DIR,
    gallery_by_name,
    gallery_thumb,
    load_gallery,
    rank_against_gallery,
    save_gallery,
    save_result,
)
from face_service.pipeline import HEAVY_MODEL, MODELS, b64_to_bytes, process_image, to_b64_jpeg

router = APIRouter(prefix="/api/gallery", tags=["gallery"])


@router.get("")
def gallery_list() -> dict:
    data = load_gallery()
    photos_out = []
    for photo_id, meta in data["photos"].items():
        img = cv2.imread(str(GALLERY_DIR / meta["image_id"]))
        frame_b64 = to_b64_jpeg(img) if img is not None else None
        faces_out = [
            {"face_id": f["face_id"], "name": f["name"], "bbox_frac": f["bbox_frac"], "crop_b64": gallery_thumb(f)}
            for f in data["faces"] if f["photo_id"] == photo_id
        ]
        photos_out.append({"photo_id": photo_id, "filename": meta["filename"],
                            "frame_b64": frame_b64, "faces": faces_out})
    return {"photos": photos_out}


@router.post("/add")
async def gallery_add(
    name: str | None = Form(None),
    threshold: float = Form(0.35),
    files: list[UploadFile] = File(...),
) -> dict:
    """Имя задано -> регистрация человека: берём самое уверенное лицо с каждого
    фото (если их несколько — предупреждаем), все усредняются в один эталон.
    Имя не задано -> разбор архива: каждое лицо сверяется с уже известными
    людьми в галерее (сходство >= порога — тот же смысл, что в группировке,
    не откалиброван под FAR); похожий найден -> лицо добавляется к нему, не
    найден -> заводится новая персона со сгенерированным id (person_xxxxxx),
    переименовать её можно через /api/gallery/rename, когда станет известно, кто это."""
    if not files:
        raise HTTPException(400, "нужно хотя бы 1 фото")
    name = (name or "").strip()

    data = load_gallery()
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    added, errors = 0, []
    touched_names: set[str] = set()
    last_frame_b64 = None
    for f in files:
        p = process_image(f.filename, await f.read())
        if p.get("error"):
            errors.append({"filename": p["filename"], "error": p["error"]})
            continue
        last_frame_b64 = p["frame_b64"]
        photo_id = uuid.uuid4().hex
        image_id = f"{photo_id}.jpg"
        (GALLERY_DIR / image_id).write_bytes(b64_to_bytes(p["frame_b64"]))
        data["photos"][photo_id] = {"image_id": image_id, "filename": p["filename"]}

        faces = p["faces"]
        if name:
            if len(faces) > 1:
                errors.append({"filename": p["filename"],
                                "error": f"найдено {len(faces)} лиц, добавлено самое уверенное"})
            plan = [(faces[0], name)]
        else:
            plan = []
            for face in faces:
                ranking = rank_against_gallery(face["emb"], data, HEAVY_MODEL)
                match = ranking[0] if ranking and ranking[0]["sims"][HEAVY_MODEL] >= threshold else None
                entry_name = match["name"] if match else f"person_{uuid.uuid4().hex[:6]}"
                plan.append((face, entry_name))

        for face, entry_name in plan:
            crop_id = f"{uuid.uuid4().hex}.jpg"
            (GALLERY_DIR / crop_id).write_bytes(b64_to_bytes(face["crop_b64"]))
            emb_as_lists = {label: face["emb"][label].tolist() for label in MODELS}
            data["faces"].append({
                "face_id": uuid.uuid4().hex, "name": entry_name, "photo_id": photo_id,
                "bbox_frac": face["bbox_frac"], "crop_id": crop_id, "emb": emb_as_lists,
            })
            touched_names.add(entry_name)
            added += 1
    save_gallery(data)
    counts = gallery_by_name(data)
    touched = {n: len(counts[n]) for n in touched_names}
    save_result("gallery_add", f"{added} лиц: {', '.join(touched) or '—'}", last_frame_b64, {"names": touched},
                VERSION["version"])
    return {"added": added, "errors": errors, "names": touched}


@router.post("/rename")
def gallery_rename(old_name: str = Form(...), new_name: str = Form(...)) -> dict:
    """Переименовать всех лиц с именем old_name — для авто-id (person_xxxxxx),
    когда стало известно, кто это. Если new_name уже встречается — объединяются."""
    old_name, new_name = old_name.strip(), new_name.strip()
    if not old_name or not new_name:
        raise HTTPException(400, "нужны оба имени")
    data = load_gallery()
    matched = [f for f in data["faces"] if f["name"] == old_name]
    if not matched:
        raise HTTPException(404, f"«{old_name}» нет в галерее")
    merged = old_name != new_name and any(f["name"] == new_name for f in data["faces"])
    for f in matched:
        f["name"] = new_name
    save_gallery(data)
    total = sum(1 for f in data["faces"] if f["name"] == new_name)
    return {"ok": True, "merged": merged, "total": total}


@router.post("/delete")
def gallery_delete(name: str = Form(...)) -> dict:
    """Удалить персону и все её эталонные лица. Кадр остаётся, пока на нём есть
    лица других людей: галерея хранит фото отдельно от лиц."""
    name = name.strip()
    if not name:
        raise HTTPException(400, "нужно имя персоны")
    data = load_gallery()
    matched = [f for f in data["faces"] if f["name"] == name]
    if not matched:
        raise HTTPException(404, f"«{name}» нет в галерее")

    for f in matched:
        (GALLERY_DIR / f["crop_id"]).unlink(missing_ok=True)
    removed = {f["face_id"] for f in matched}
    data["faces"] = [f for f in data["faces"] if f["face_id"] not in removed]

    kept_photos = {f["photo_id"] for f in data["faces"]}
    dropped = 0
    for photo_id in list(data["photos"]):
        if photo_id in kept_photos:
            continue
        (GALLERY_DIR / data["photos"].pop(photo_id)["image_id"]).unlink(missing_ok=True)
        dropped += 1
    save_gallery(data)
    return {"ok": True, "removed_faces": len(matched), "removed_photos": dropped}


@router.post("/clear")
def gallery_clear() -> dict:
    save_gallery({"photos": {}, "faces": []})
    if GALLERY_DIR.exists():
        for f in GALLERY_DIR.glob("*.jpg"):
            f.unlink()
    return {"ok": True}



def _photo_filename(data: dict, photo_id: str) -> str:
    meta = data["photos"].get(photo_id)
    return meta["filename"] if meta else ""


@router.get("/export.json")
def export_json() -> dict:
    data = load_gallery()
    faces = [
        {"face_id": f["face_id"], "name": f["name"], "photo_id": f["photo_id"],
         "filename": _photo_filename(data, f["photo_id"]), "bbox_frac": f["bbox_frac"], "emb": f["emb"]}
        for f in data["faces"]
    ]
    return {"models": MODELS, "faces": faces}


@router.get("/export.csv")
def export_csv() -> StreamingResponse:
    """Аннотации без эмбеддингов (те — в export_embeddings.{csv,npz}, иначе
    512 чисел на модель на строку делают файл нечитаемым)."""
    data = load_gallery()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["face_id", "name", "photo_id", "filename", "x1", "y1", "x2", "y2"])
    for f in data["faces"]:
        writer.writerow([f["face_id"], f["name"], f["photo_id"], _photo_filename(data, f["photo_id"]), *f["bbox_frac"]])
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="gallery_annotations.csv"'},
    )


@router.get("/export_embeddings.csv")
def export_embeddings_csv(model: str = HEAVY_MODEL) -> StreamingResponse:
    if model not in MODELS:
        raise HTTPException(400, f"неизвестная модель: {model}")
    data = load_gallery()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    dim = len(data["faces"][0]["emb"][model]) if data["faces"] else 512
    writer.writerow(["face_id", "name", *[f"e{i}" for i in range(dim)]])
    for f in data["faces"]:
        writer.writerow([f["face_id"], f["name"], *f["emb"][model]])
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="gallery_embeddings_{model.split()[0]}.csv"'},
    )


@router.get("/export_embeddings.npz")
def export_embeddings_npz(model: str = HEAVY_MODEL) -> StreamingResponse:
    """npz (контейнер numpy с несколькими массивами) — face_id/name рядом с
    embedding в одном файле, без отдельного файла-указателя порядка строк."""
    if model not in MODELS:
        raise HTTPException(400, f"неизвестная модель: {model}")
    data = load_gallery()
    face_ids = np.array([f["face_id"] for f in data["faces"]])
    names = np.array([f["name"] for f in data["faces"]])
    embeddings = np.array([f["emb"][model] for f in data["faces"]], dtype=np.float32)

    buffer = io.BytesIO()
    np.savez(buffer, face_id=face_ids, name=names, embedding=embeddings, model=np.array(model))
    buffer.seek(0)
    return StreamingResponse(
        buffer, media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="gallery_embeddings_{model.split()[0]}.npz"'},
    )
