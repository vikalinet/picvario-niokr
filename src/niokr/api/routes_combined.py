"""POST /api/combined/search — один запрос в обе галереи: люди и бренды.

Страница «Объединённый поиск» (frontend/src/app/search) показывает кадр с
рамками обоих доменов и карточки находок. Возможны три сценария: кадр ищёт
людей и логотипы, текстовое описание ищет бренды, либо то и другое сразу.

Запрос выполняется в пуле потоков (функция обычная, не async): конвейеры обоих
доменов тяжёлые и держат собственные блокировки, а событийный цикл освобождается
для остальных запросов — тот же приём, что у /detect/compare.

Маршрут живёт в корне (не под /faces), потому что обращается к обоим доменам
сразу; для фронтенда это один вызов вместо двух.
"""

from __future__ import annotations

import base64
import io

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

# ── лица ────────────────────────────────────────────────────────────────────
from face_service.gallery import load_gallery as load_face_gallery, rank_against_gallery
from face_service.pipeline import HEAVY_MODEL, MODELS, process_image

# ── логотипы ────────────────────────────────────────────────────────────────
from logo_service.brands import BrandDictionary
from logo_service.pipeline import LogoPipeline, get_pipeline
from logo_service.store import store
from logo_service.video.processing import to_detection

router = APIRouter(tags=["combined"])

# Сторона кадра для показа — та же, что у раздела лиц (face_service.pipeline
# resize_for_display): иначе один и тот же кадр весил бы по-разному на разных
# страницах.
DISPLAY_SIDE = 480


def _display_frame(image: Image.Image) -> str:
    """Уменьшенный кадр как data URI — когда раздел лиц в запросе не участвовал
    и готового frame_b64 от него нет."""
    preview = image.convert("RGB")
    preview.thumbnail((DISPLAY_SIDE, DISPLAY_SIDE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _bbox_frac(bbox: tuple[int, int, int, int], size: tuple[int, int]) -> list[float]:
    """Пиксельный (x, y, w, h) → доли [x1, y1, x2, y2] исходного кадра.

    Формат — как у лиц (face_service.pipeline process_frame): рамки обоих
    доменов рисуются одним компонентом поверх уменьшенного кадра и не должны
    зависеть от масштаба показа.
    """
    width, height = size
    x, y, box_w, box_h = bbox
    return [
        max(0.0, min(1.0, x / width)),
        max(0.0, min(1.0, y / height)),
        max(0.0, min(1.0, (x + box_w) / width)),
        max(0.0, min(1.0, (y + box_h) / height)),
    ]


def _exemplar_preview(class_id: str) -> str | None:
    """Превью первого эталона бренда — карточке находки нужно что-то показывать."""
    previews = store.exemplar_previews.get(class_id) or []
    return previews[0] if previews else None


def _class_id(class_name: str) -> str:
    return next((c.class_id for c in store.classes.values() if c.name == class_name), class_name)


def _search_faces(
    filename: str, data: bytes, threshold: float, model: str, notes: list[str]
) -> tuple[list[dict], str | None]:
    """Лица на кадре и их близость к галерее людей. Возвращает (находки, кадр для показа)."""
    found = process_image(filename, data)
    frame_b64 = found.get("frame_b64")
    error = found.get("error")
    # «лицо не найдено» — обычный результат поиска, остальные — ошибка чтения.
    if error and error != "лицо не найдено":
        notes.append(f"Лица: {error}.")
    faces = [
        {"bbox_frac": face["bbox_frac"], "score": face["score"], "crop_b64": face.get("crop_b64"), "match": None}
        for face in found["faces"]
    ]
    if not found["faces"]:
        notes.append("Лиц на кадре не найдено.")
        return [], frame_b64

    gallery = load_face_gallery()
    if not gallery["faces"]:
        # Рамки всё равно показываем: оператор видит, что детектор сработал и
        # дело не в кадре, а в пустой галерее.
        notes.append("Галерея людей пуста — добавьте людей в разделе «Лица».")
        return faces, frame_b64

    for face, match in zip(found["faces"], faces, strict=True):
        ranking = rank_against_gallery(face["emb"], gallery, model)
        if ranking and ranking[0]["sims"][model] >= threshold:
            match["match"] = ranking[0]
    return faces, frame_b64


def _search_logos(
    image: Image.Image, pipeline: LogoPipeline, threshold: float, notes: list[str]
) -> list[dict]:
    """Логотипы на кадре — тем же конвейером и тем же режимом, что страница «Проверка»."""
    try:
        found = pipeline.detect(image)
    except RuntimeError as error:
        # Галерея пуста: вторая ступень сопоставлять не с чем.
        notes.append(f"Логотипы: {error}.")
        return []
    dictionary = BrandDictionary.load()
    logos = []
    for detection in found:
        if threshold and detection.score < threshold:
            continue
        item = to_detection(detection, dictionary).model_dump()
        item["bbox_frac"] = _bbox_frac(detection.bbox, (image.width, image.height))
        item["preview_b64"] = _exemplar_preview(item["class_id"])
        logos.append(item)
    return logos


def _search_brands_by_text(text: str, pipeline: LogoPipeline, threshold: float, limit: int) -> list[dict]:
    """Бренды по описанию: запрос против галереи эталонов (кросс-модально)."""
    dictionary = BrandDictionary.load()
    results = []
    for class_name, similarity in pipeline.search_text(text, limit=limit):
        if threshold and similarity < threshold:
            continue
        brand_id, brand_name = dictionary.resolve(class_name)
        class_id = _class_id(class_name)
        results.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "brand_id": brand_id,
                "brand_name": brand_name,
                "similarity": similarity,
                "preview_b64": _exemplar_preview(class_id),
            }
        )
    return results


@router.post("/api/combined/search")
def combined_search(
    query: UploadFile | None = File(None),
    text: str = Form(""),
    search_faces: bool = Form(True),
    search_logos: bool = Form(True),
    face_threshold: float = Form(0.35),
    face_model: str = Form(""),
    logo_threshold: float = Form(0.0),
    limit: int = Form(8),
    pipeline: LogoPipeline = Depends(get_pipeline),
) -> dict:
    """Один запрос — люди из галереи лиц, логотипы на кадре и бренды по описанию.

    Порог логотипов по умолчанию 0: конвейер уже отобрал находки порогами
    выбранного режима, и второй порог поверх них был бы скрытой настройкой.
    """
    text = text.strip()
    data = query.file.read() if query else b""
    if not data and not text:
        raise HTTPException(status_code=422, detail="Нужен кадр или текстовое описание — хотя бы одно")
    if not search_faces and not search_logos:
        raise HTTPException(status_code=422, detail="Выбери, где искать: люди, логотипы или оба домена")

    image: Image.Image | None = None
    if data:
        try:
            image = Image.open(io.BytesIO(data)).convert("RGB")
        except UnidentifiedImageError as error:
            raise HTTPException(status_code=422, detail="Файл не является изображением") from error

    filename = query.filename if query else ""
    notes: list[str] = []
    frame_b64: str | None = None
    faces: list[dict] = []
    logos: list[dict] = []
    text_matches: list[dict] = []

    model = face_model or HEAVY_MODEL
    if face_model and face_model not in MODELS:
        raise HTTPException(status_code=400, detail=f"неизвестная модель: {face_model}")

    if image is not None and search_faces:
        if not MODELS:
            notes.append("Модели распознавания лиц не найдены — поиск по людям пропущен.")
        elif not model:
            notes.append("Модель сравнения лиц не выбрана — поиск по людям пропущен.")
        else:
            faces, frame_b64 = _search_faces(filename, data, face_threshold, model, notes)

    if image is not None and search_logos:
        logos = _search_logos(image, pipeline, logo_threshold, notes)
    if text and search_logos:
        try:
            text_matches = _search_brands_by_text(text, pipeline, logo_threshold, max(1, min(limit, 50)))
        except RuntimeError as error:
            notes.append(f"Поиск по описанию: {error}.")
    elif text and not search_logos:
        notes.append("Поиск по логотипам выключен — описание не использовано.")

    # Кадр для показа: готовый из раздела лиц либо свой — иначе на странице не
    # по чему рисовать рамки логотипов.
    if frame_b64 is None and image is not None:
        frame_b64 = _display_frame(image)

    return {
        "filename": filename,
        "frame_b64": frame_b64,
        "faces": faces,
        "logos": logos,
        "text_matches": text_matches,
        "search_faces": search_faces and bool(MODELS),
        "search_logos": search_logos,
        "face_model": model,
        "face_threshold": face_threshold,
        "logo_threshold": logo_threshold,
        "text_query": text,
        "notes": notes,
    }
