"""Группировка отдельных ЛИЦ архива по персоналиям (прикидка, порог не откалиброван под FAR)."""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from face_service.api.routes_demo import VERSION
from face_service.gallery import save_result
from face_service.pipeline import HEAVY_MODEL, MODELS, process_image

router = APIRouter(tags=["group"])


@router.post("/api/group")
async def group(
    files: list[UploadFile] = File(...),
    threshold: float = Form(0.35),
    model: str = Form(HEAVY_MODEL),
) -> dict:
    """Группирует отдельные ЛИЦА, не целые фото — один файл может дать
    несколько кандидатов в разные группы (групповой снимок)."""
    if model not in MODELS:
        raise HTTPException(400, f"неизвестная модель: {model}")
    photos = [process_image(f.filename, await f.read()) for f in files]

    flat: list[tuple[int, int]] = [
        (pi, fi) for pi, p in enumerate(photos) for fi in range(len(p.get("faces", [])))
    ]
    parent = list(range(len(flat)))

    def find(x: int) -> int:
        while parent[x] != x:
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a in range(len(flat)):
        pa, fa = flat[a]
        for b in range(a + 1, len(flat)):
            pb, fb = flat[b]
            sim = float(np.dot(photos[pa]["faces"][fa]["emb"][model], photos[pb]["faces"][fb]["emb"][model]))
            if sim >= threshold:
                union(a, b)

    buckets: dict[int, list[int]] = {}
    for idx in range(len(flat)):
        buckets.setdefault(find(idx), []).append(idx)
    group_list = sorted(buckets.values(), key=len, reverse=True)

    group_of: dict[tuple[int, int], int] = {}
    for gi, members in enumerate(group_list, start=1):
        for m in members:
            group_of[flat[m]] = gi

    groups_out = [
        [
            {"filename": photos[pi]["filename"], "score": photos[pi]["faces"][fi]["score"],
             "crop_b64": photos[pi]["faces"][fi]["crop_b64"]}
            for pi, fi in (flat[m] for m in members)
        ]
        for members in group_list
    ]
    photos_out = [
        {
            "filename": p["filename"], "frame_b64": p.get("frame_b64"), "error": p.get("error"),
            "faces": [
                {"bbox_frac": face["bbox_frac"], "group": group_of[(pi, fi)]}
                for fi, face in enumerate(p.get("faces", []))
            ],
        }
        for pi, p in enumerate(photos)
    ]
    out = {"model": model, "threshold": threshold, "photos": photos_out, "groups": groups_out}
    thumb = next((p["frame_b64"] for p in photos_out if p.get("frame_b64")), None)
    save_result("group", f"{len(flat)} лиц на {len(photos)} фото → {len(group_list)} групп (порог {threshold})",
                thumb, out, VERSION["version"])
    return out
