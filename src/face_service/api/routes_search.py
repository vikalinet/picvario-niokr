"""Поиск по персистентной галерее (work/gallery)."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from face_service.api.routes_demo import VERSION
from face_service.gallery import load_gallery, rank_against_gallery, save_result
from face_service.pipeline import HEAVY_MODEL, MODELS, process_image

router = APIRouter(tags=["search"])


@router.post("/api/search")
async def search(
    query: UploadFile = File(...),
    threshold: float = Form(0.35),
    model: str = Form(HEAVY_MODEL),
) -> dict:
    if model not in MODELS:
        raise HTTPException(400, f"неизвестная модель: {model}")
    data = load_gallery()
    if not data["faces"]:
        raise HTTPException(400, "галерея пуста — сначала добавь людей")

    q = process_image(query.filename, await query.read())
    if q.get("error"):
        out = {"filename": q["filename"], "error": q["error"], "frame_b64": None, "faces": []}
        save_result("search", f"{q['filename']}: {q['error']}", None, out, VERSION["version"])
        return out

    face_results = []
    for face in q["faces"]:
        ranking = rank_against_gallery(face["emb"], data, model)
        best = ranking[0] if ranking and ranking[0]["sims"][model] >= threshold else None
        face_results.append({"bbox_frac": face["bbox_frac"], "score": face["score"], "match": best})

    out = {"filename": q["filename"], "frame_b64": q["frame_b64"], "threshold": threshold,
           "heavy_model": model, "faces": face_results}
    tops = [f"{r['match']['name']} ({r['match']['sims'][model]})" for r in face_results if r["match"]]
    save_result("search", f"{q['filename']} ({len(face_results)} лиц) → {', '.join(tops) or 'не найдено'} (модель {model})",
                q["frame_b64"], out, VERSION["version"])
    return out
