"""Сбор собственного набора для дообучения: загрузка, полуавтоматическая разметка, прогресс.

Форма ответов повторяет API страницы разметки `/api/annotate/...`, чтобы её же
холст (annotate.js) размечал и этот набор: отличаются источник картинок,
обязательная отметка права при загрузке и подсказка, которая здесь приходит
сама при открытии кадра, а не по кнопке.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import uuid
from typing import cast

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import ImageDraw
from pydantic import BaseModel, Field

from logo_service.annotation.archive_ingest import ArchiveIngestor, get_archive_ingestor
from logo_service.annotation.autosort import LOGONESS_THRESHOLD, TOP_K, AutoSorter, get_autosorter
from logo_service.annotation.corrections import MATCH_IOU, iou
from logo_service.annotation.dataset import (
    GENERIC_CLASS,
    LICENCES,
    Dataset,
    DatasetError,
    build_coco,
    check_licence,
)
from logo_service.annotation.issues import current_issues
from logo_service.annotation.naming import NameMemory, get_name_memory
from logo_service.annotation.priority import next_to_annotate
from logo_service.annotation.report import build_report, discrepancy_rows, to_csv, to_markdown
from logo_service.annotation.store import Box, Status
from logo_service.embedder.clip_gallery import BACKGROUND_CLASS
from logo_service.pipeline import LogoPipeline, get_pipeline

# Столько же областей, сколько берёт сортировка: сохранённые ею области
# подходят подсказке без повторного прогона.
SUGGEST_TOP_K = TOP_K
# Режим подсказок, если разметчик не выбрал другой: см. suggest().
SUGGEST_DEFAULT_PRESET = "recall"

router = APIRouter(tags=["dataset"])


def get_dataset() -> Dataset:
    """Перечитывается на каждый запрос — правки извне и параллельные вкладки не теряются."""
    return Dataset()


def resolve(dataset: Dataset, key: str) -> None:
    if not dataset.exists(key):
        raise HTTPException(status_code=404, detail="Картинка не найдена")


def to_original(bbox, scale: float) -> list[int]:
    """Рамка из координат рабочей копии в координаты оригинала."""
    return [round(v / scale) for v in bbox]


class BoxPayload(BaseModel):
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    class_name: str
    angle: float = 0.0  # поворот вокруг центра, градусы по часовой стрелке


class SavePayload(BaseModel):
    status: str
    boxes: list[BoxPayload] = Field(default_factory=list)


class GoalsPayload(BaseModel):
    images: int
    boxes: int


class RenamePayload(BaseModel):
    old: str = Field(..., max_length=120)
    new: str = Field(..., max_length=120)


class BulkRejectPayload(BaseModel):
    keys: list[str] = Field(..., min_length=1, max_length=1000)


class PurgePayload(BaseModel):
    # Пустой список — вся корзина. confirm обязателен: удаление необратимо,
    # и случайный запрос без него ничего не стирает.
    keys: list[str] | None = None
    confirm: bool = False


# Идентификатор партии приходит от интерфейса: одна загрузка уходит многими
# порциями, и все они должны попасть в одну партию.
BATCH_PATTERN = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def log_correction(dataset: Dataset, key: str, width: int, height: int, boxes: list[Box]) -> dict | None:
    """Журнал правок: что из подсказки оператор оставил, сдвинул, удалил,
    дорисовал. Сбой журнала не должен терять уже сохранённую разметку."""
    try:
        # Подсказки конвейера — прямые рамки, сравниваем с прямой описанной.
        confirmed = [{"bbox": list(b.envelope(width, height)), "class_name": b.class_name} for b in boxes]
        entry = dataset.corrections.record(key, width, height, confirmed)
        return entry.to_dict() if entry else None
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


@router.get("/api/dataset/licences", include_in_schema=False)
async def licences() -> dict:
    return {"licences": LICENCES}


@router.post("/api/dataset/upload", include_in_schema=False)
async def upload(
    files: list[UploadFile] = File(...),
    licence: str = Form(...),
    note: str = Form(""),
    batch: str = Form(""),
    dataset: Dataset = Depends(get_dataset),
    sorter: AutoSorter = Depends(get_autosorter),
    ingestor: ArchiveIngestor = Depends(get_archive_ingestor),
) -> dict:
    """Пачка картинок с одной отметкой права на всю пачку.

    Отказ по одному файлу не прерывает остальные: оператор увидит, какие
    именно не приняты и почему. batch — идентификатор партии, общий для всех
    порций одной загрузки; без него порция становится отдельной партией.

    Одиночный ZIP-архив — особый случай: сам приём (сеть) и разбор (распаковка,
    запись в хранилище — по два обращения на фото) разнесены. Здесь архив
    только сохраняется на диск и уходит в фоновый разбор (archive_ingest.py);
    ответ возвращается сразу, а ход виден через
    `GET /api/dataset/upload/status/{batch}`. Иначе интерфейс ждал бы минуты
    без всякой обратной связи — именно так и было до этого разделения.
    """
    try:
        check_licence(licence, note)
    except DatasetError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if batch and not BATCH_PATTERN.match(batch):
        raise HTTPException(status_code=422, detail="Неверный идентификатор партии")
    batch = batch or uuid.uuid4().hex[:16]

    if len(files) == 1 and (files[0].filename or "").lower().endswith(".zip"):
        name = files[0].filename or "архив.zip"
        tmp_dir = dataset.root / "_tmp_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / f"{batch}-{uuid.uuid4().hex[:8]}.zip"
        with tmp_path.open("wb") as out:
            shutil.copyfileobj(files[0].file, out)
        # Фабрика привязана к уже разрешённым root/storage этого запроса, а не
        # к самой функции get_dataset: в обход неё (как здесь, из фонового
        # потока) переопределение зависимости в тестах не сработало бы, и
        # разбор ушёл бы в боевой каталог набора вместо тестового.
        root, storage = dataset.root, dataset.storage
        ingestor.start(
            lambda: Dataset(root, storage=storage),
            tmp_path,
            name,
            licence,
            note,
            batch,
            on_done=lambda: sorter.start(get_dataset, get_pipeline),
        )
        return {
            "batch": batch,
            "processing": True,
            "accepted": 0,
            "duplicates": 0,
            "refused": 0,
            "results": [],
        }

    results = []
    for upload_file in files:
        name = upload_file.filename or "без имени"
        try:
            if name.lower().endswith(".zip"):
                # Архив не читается в память целиком: FastAPI уже держит
                # крупную загрузку во временном файле, zipfile читает оттуда.
                results.extend(dataset.add_archive(upload_file.file, name, licence, note, batch))
                continue
            added = dataset.add(await upload_file.read(), name, licence, note, batch)
            results.append(
                {"name": name, "key": added.key, "status": "дубль" if added.duplicate else "принят"}
            )
        except DatasetError as error:
            results.append({"name": name, "status": "отклонён", "reason": str(error)})
    accepted = sum(1 for item in results if item["status"] == "принят")
    dataset.record_batch(
        batch,
        licence,
        note,
        [f.filename or "без имени" for f in files],
        accepted,
        sum(1 for item in results if item["status"] == "дубль"),
        sum(1 for item in results if item["status"] == "отклонён"),
    )
    # Первый этап — сортировка «есть логотип / нет» — начинается сам сразу
    # после загрузки и идёт в фоне; ход виден через /api/dataset/autosort.
    if accepted:
        sorter.start(get_dataset, get_pipeline)
    return {
        "batch": batch,
        "accepted": accepted,
        "duplicates": sum(1 for item in results if item["status"] == "дубль"),
        "refused": sum(1 for item in results if item["status"] == "отклонён"),
        # Для архива на тысячи файлов полный перечень не нужен — только отказы.
        "results": [item for item in results if item["status"] == "отклонён"][:200],
    }


@router.get("/api/dataset/upload/status/{batch}", include_in_schema=False)
async def upload_status(batch: str, ingestor: ArchiveIngestor = Depends(get_archive_ingestor)) -> dict:
    """Ход фонового разбора архива этой партии — опрос, пока идёт загрузка."""
    status = ingestor.status(batch)
    if status is None:
        detail = "Партия не найдена — разбор не запускался или сервис перезапускался"
        raise HTTPException(status_code=404, detail=detail)
    return status


@router.get("/api/dataset/autosort", include_in_schema=False)
async def autosort_status(
    dataset: Dataset = Depends(get_dataset),
    sorter: AutoSorter = Depends(get_autosorter),
) -> dict:
    return {"job": sorter.status(), "stats": dataset.sorting_stats()}


@router.post("/api/dataset/autosort", include_in_schema=False)
async def autosort_start(sorter: AutoSorter = Depends(get_autosorter)) -> dict:
    """Досортировать всё, что ещё не рассортировано (например, после перезапуска сервиса)."""
    return {"started": sorter.start(get_dataset, get_pipeline), "job": sorter.status()}


@router.get("/api/dataset/images", include_in_schema=False)
async def list_images(dataset: Dataset = Depends(get_dataset)) -> dict:
    return {"images": dataset.listing(), "brands": [], "stats": dataset.annotations.stats()}


@router.get("/api/dataset/file/{key}", include_in_schema=False)
def get_file(key: str, dataset: Dataset = Depends(get_dataset)) -> Response:
    # Отдаётся рабочая копия: поворот по EXIF применён, размер ограничен.
    # Холст масштабирует её под размер оригинала, в котором хранятся рамки.
    resolve(dataset, key)
    return Response(
        dataset.work_bytes(key), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"}
    )


@router.get("/api/dataset/thumb/{key}", include_in_schema=False)
def get_thumb(key: str, dataset: Dataset = Depends(get_dataset)) -> Response:
    # Обычная, не async: уменьшение занимает доли секунды, и FastAPI выполнит
    # его в пуле потоков, не останавливая остальные запросы.
    resolve(dataset, key)
    return Response(
        dataset.thumbnail(key), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"}
    )


@router.get("/api/dataset/batches", include_in_schema=False)
async def batches(dataset: Dataset = Depends(get_dataset)) -> dict:
    return {"batches": dataset.batch_history()}


@router.post("/api/dataset/bulk-reject", include_in_schema=False)
async def bulk_reject(payload: BulkRejectPayload, dataset: Dataset = Depends(get_dataset)) -> dict:
    """Отметка «логотипа нет» сразу для многих кадров — проверка сеткой.

    Трогаются только ещё не решённые кадры: уже размеченный кадр массовым
    действием не стирается. Журнал правок пишется так же, как при отметке по
    одному: подсказки, отвергнутые оператором, — это лишние срабатывания.
    """
    done, skipped = [], []
    for key in dict.fromkeys(payload.keys):
        if not dataset.exists(key):
            skipped.append({"key": key, "reason": "не найдена"})
            continue
        record = dataset.annotations.get(key)
        if record and record.status != "pending":
            skipped.append({"key": key, "reason": "уже решено оператором"})
            continue
        source = dataset.sources[key]
        width, height = source["ширина"], source["высота"]
        dataset.annotations.put(key, width, height, "rejected", [])
        log_correction(dataset, key, width, height, [])
        done.append(key)
    return {"rejected": done, "skipped": skipped, "stats": dataset.annotations.stats()}


@router.post("/api/dataset/trash", include_in_schema=False)
async def trash(payload: BulkRejectPayload, dataset: Dataset = Depends(get_dataset)) -> dict:
    """В корзину — только кадры, уже подтверждённые как «логотипа нет»."""
    done, skipped = dataset.trash(payload.keys)
    return {"trashed": done, "skipped": skipped}


@router.post("/api/dataset/remove", include_in_schema=False)
async def remove(payload: BulkRejectPayload, dataset: Dataset = Depends(get_dataset)) -> dict:
    """Любой кадр — в корзину (загружен по ошибке). Вернуть или удалить навсегда — из корзины."""
    done, skipped = dataset.trash(payload.keys, any_status=True)
    return {"trashed": done, "skipped": skipped}


@router.post("/api/dataset/restore", include_in_schema=False)
async def restore(payload: BulkRejectPayload, dataset: Dataset = Depends(get_dataset)) -> dict:
    return {"restored": dataset.restore(payload.keys)}


@router.post("/api/dataset/purge", include_in_schema=False)
async def purge(payload: PurgePayload, dataset: Dataset = Depends(get_dataset)) -> dict:
    """Удалить навсегда из корзины: файлы, миниатюры и разметку."""
    if not payload.confirm:
        raise HTTPException(status_code=422, detail="Удаление необратимо — нужно подтверждение")
    return {"deleted": dataset.purge(payload.keys)}


@router.get("/api/dataset/record/{key}", include_in_schema=False)
async def get_record(key: str, dataset: Dataset = Depends(get_dataset)) -> dict:
    resolve(dataset, key)
    record = dataset.annotations.get(key)
    if record:
        return {"key": key, **record.to_dict(), "saved": True}
    source = dataset.sources[key]
    return {
        "key": key,
        "width": source["ширина"],
        "height": source["высота"],
        "status": "pending",
        "boxes": [],
        "updated": None,
        "saved": False,
    }


def name_from_dataset(
    dataset: Dataset, key: str, image, scale: float, shown: list[dict], pipeline, names: NameMemory
) -> int:
    """Неназванным подсказкам — название по похожим подписанным рамкам набора.

    Сбой здесь не должен лишать разметчика самих рамок: без названия подсказка
    всё равно полезна. Возвращает, скольким подсказкам дано название.
    """
    embed = getattr(pipeline.gallery, "embed", None)
    unnamed = [item for item in shown if item["class_name"] == GENERIC_CLASS]
    if embed is None or not unnamed:
        return 0
    try:
        found = names.name_regions(dataset, key, image, scale, [item["bbox"] for item in unnamed], embed)
    except Exception as error:
        print(f"[dataset] автоназвание не удалось для {key}: {error}")
        return 0
    named = 0
    for item, guess in zip(unnamed, found, strict=True):
        if guess:
            item["class_name"], item["name_score"], item["name_source"] = (
                guess[0],
                round(guess[1], 4),
                "разметка",
            )
            named += 1
    return named


@router.post("/api/dataset/suggest/{key}", include_in_schema=False)
async def suggest(
    key: str,
    preset: str = SUGGEST_DEFAULT_PRESET,
    dataset: Dataset = Depends(get_dataset),
    pipeline: LogoPipeline = Depends(get_pipeline),
    names: NameMemory = Depends(get_name_memory),
) -> dict:
    """Авторазметка: сначала распознаёт конвейер, потом правит оператор.

    Две части подсказки. Находки полного конвейера — с названием бренда, если
    бренд зарегистрирован в галерее. К ним добавляются области первой ступени,
    не перекрытые находками, с подписью «логотип»: незарегистрированный бренд
    конвейер по имени не назовёт, а детектору для обучения нужна рамка, а не
    имя. Лишнее оператор удалит — и каждое удаление попадёт в журнал правок.

    preset — режим, выбранный разметчиком; режим всего сервиса не меняется.
    Для разметки по умолчанию «Полнота»: лишнюю рамку удалить — щелчок, а
    пропущенную приходится рисовать самому. В «Полноте» области первой
    ступени предлагаются все, без отсева по логотипности; в остальных режимах
    — только похожие на логотип. Это правило разметки, а не измеренная
    рабочая точка: что лучше, покажет журнал правок, где режим записан при
    каждой подсказке.
    """
    if preset not in pipeline.config.get("presets", {}):
        raise HTTPException(status_code=422, detail=f"Неизвестный режим «{preset}»")
    resolve(dataset, key)
    # Конвейер работает по рабочей копии, рамки возвращаются в координатах
    # оригинала — в них их хранит разметка.
    image, scale = dataset.work_image(key)
    width, height = dataset.sources[key]["ширина"], dataset.sources[key]["высота"]

    shown: list[dict] = []
    has_brands = any(name != BACKGROUND_CLASS for name in pipeline.gallery.entries)
    if has_brands:
        with pipeline.using_preset(preset):
            found_all = pipeline.detect(image)
        for found in found_all:
            shown.append(
                {
                    "bbox": to_original(found.bbox, scale),
                    "class_name": found.class_name,
                    "score": round(found.score, 4),
                    "name_source": "галерея",
                }
            )
    # Области первой ступени: готовые из сортировки, если фото уже
    # рассортировано (без повторного прогона модели), иначе — прогоном сейчас.
    # Сортировка уже знает их логотипность: вне «Полноты» заведомый фон не
    # предлагается.
    min_logoness = None if preset == "recall" else LOGONESS_THRESHOLD
    cached = dataset.autosort().get(key, {}).get("области")
    if cached is not None:
        candidates = [
            {"bbox": area["bbox"], "objectness": area["objectness"], "logoness": area["logoness"]}
            for area in cached
            if min_logoness is None or area["logoness"] >= min_logoness
        ]
    else:
        candidates = [
            {"bbox": to_original(p.bbox, scale), "objectness": round(p.objectness, 6)}
            for p in pipeline.proposer.propose(image, top_k=SUGGEST_TOP_K)
        ]
    for candidate in candidates:
        if all(iou(tuple(candidate["bbox"]), tuple(item["bbox"])) < MATCH_IOU for item in shown):
            shown.append({**candidate, "class_name": GENERIC_CLASS})
    named_from_dataset = name_from_dataset(dataset, key, image, scale, shown, pipeline, names)

    dataset.corrections.remember_suggestion(
        key,
        shown,
        {
            "detector": pipeline.detector_name,
            "encoder": pipeline.encoder_name,
            "preset": preset,
            "brands_registered": has_brands,
            "named_from_dataset": named_from_dataset,
            "top_k": SUGGEST_TOP_K,
        },
    )
    return {"width": width, "height": height, "preset": preset, "proposals": shown}


@router.put("/api/dataset/record/{key}", include_in_schema=False)
async def save_record(
    key: str,
    payload: SavePayload,
    dataset: Dataset = Depends(get_dataset),
) -> dict:
    resolve(dataset, key)
    source = dataset.sources[key]
    width, height = source["ширина"], source["высота"]
    try:
        boxes = [Box.parse(item.model_dump(), width, height) for item in payload.boxes]
        # Допустимость статуса проверяет само хранилище — здесь только тип.
        record = dataset.annotations.put(key, width, height, cast(Status, payload.status), boxes)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    correction = log_correction(dataset, key, width, height, boxes)

    return {"key": key, **record.to_dict(), "stats": dataset.annotations.stats(), "correction": correction}


@router.get("/api/dataset/provenance", include_in_schema=False)
async def provenance(dataset: Dataset = Depends(get_dataset)) -> dict:
    """Право использования у каждой картинки — видно прямо на холсте разметки."""
    files = {}
    for key, source in dataset.sources.items():
        licence = LICENCES.get(source["право"], {})
        label = licence.get("название", source["право"])
        if not licence.get("поставка"):
            label += " — не для поставки"
        if source.get("пометка"):
            label += f" · {source['пометка']}"
        files[key] = {"license": label, "description_url": None}
    return {"available": True, "files": files}


@router.get("/api/dataset/stats", include_in_schema=False)
async def stats(dataset: Dataset = Depends(get_dataset)) -> dict:
    return dataset.stats()


@router.get("/api/dataset/brands", include_in_schema=False)
async def brand_names(dataset: Dataset = Depends(get_dataset)) -> list[dict]:
    return dataset.brand_names()


@router.post("/api/dataset/brands/rename", include_in_schema=False)
async def rename_brand(payload: RenamePayload, dataset: Dataset = Depends(get_dataset)) -> dict:
    """Переименование во всех кадрах; на существующее название — слияние."""
    try:
        return dataset.rename_brand(payload.old, payload.new)
    except DatasetError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/api/dataset/next", include_in_schema=False)
async def next_frames(limit: int = 10, dataset: Dataset = Depends(get_dataset)) -> dict:
    """Что размечать следующим: неразмеченные кадры по пользе для модели, с причинами."""
    return next_to_annotate(dataset, max(1, min(limit, 100)))


@router.get("/api/dataset/issues", include_in_schema=False)
async def issues(dataset: Dataset = Depends(get_dataset)) -> dict:
    """Актуальные проблемы: что не так, что делать, пример кадра."""
    return current_issues(dataset)


@router.get("/api/dataset/example/{key}", include_in_schema=False)
def example_frame(key: str, bbox: str, dataset: Dataset = Depends(get_dataset)) -> Response:
    """Кадр с обведённой областью — пример к проблеме. Рамка — в координатах оригинала."""
    resolve(dataset, key)
    try:
        x, y, w, h = (float(v) for v in bbox.split(","))
    except ValueError as error:
        raise HTTPException(status_code=422, detail="bbox: x,y,ширина,высота") from error
    image, scale = dataset.work_image(key)
    # Сначала уменьшить, потом рисовать: рамка, нарисованная до уменьшения,
    # на узких и больших кадрах истончается до невидимой.
    work_width = image.width
    image.thumbnail((720, 720))
    factor = scale * image.width / work_width
    width = 4
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        [x * factor - width, y * factor - width, (x + w) * factor + width, (y + h) * factor + width],
        outline=(230, 57, 70),
        width=width,
    )
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return Response(content=buffer.getvalue(), media_type="image/jpeg")


@router.post("/api/dataset/test-images/trash", include_in_schema=False)
async def trash_test_images(dataset: Dataset = Depends(get_dataset)) -> dict:
    """Все картинки «только для проверки» — в корзину (вернуть или удалить — там же)."""
    return {"trashed": dataset.trash_test_images()}


@router.get("/api/dataset/report", include_in_schema=False)
async def report(dataset: Dataset = Depends(get_dataset)) -> dict:
    """Отчёт для аналитика по журналу правок: где ошибки и каких кадров добрать."""
    return build_report(dataset)


@router.get("/api/dataset/report.md", include_in_schema=False)
async def report_markdown(dataset: Dataset = Depends(get_dataset)) -> Response:
    return Response(
        content=to_markdown(build_report(dataset)),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="corrections_report.md"'},
    )


@router.get("/api/dataset/report.csv", include_in_schema=False)
async def report_csv(dataset: Dataset = Depends(get_dataset)) -> Response:
    """Все расхождения журнала построчно — для своего анализа в таблице."""
    return Response(
        content=to_csv(discrepancy_rows(dataset)),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="corrections.csv"'},
    )


@router.put("/api/dataset/goals", include_in_schema=False)
async def set_goals(payload: GoalsPayload, dataset: Dataset = Depends(get_dataset)) -> dict:
    try:
        return dataset.set_goals(payload.images, payload.boxes)
    except DatasetError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/api/dataset/export", include_in_schema=False)
async def export(
    deliverable: bool = True,
    dataset: Dataset = Depends(get_dataset),
) -> Response:
    """Выгрузка в COCO. По умолчанию — только картинки, пригодные для поставки."""
    coco = build_coco(dataset, deliverable_only=deliverable)
    name = "dataset_delivery.json" if deliverable else "dataset_research.json"
    return Response(
        content=json.dumps(coco, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )
