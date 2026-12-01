"""Обработка видеозаписи целиком: разбор, детекция, сведение экспозиции.

Вынесено из маршрута, потому что работа длительная и выполняется в фоне: минута
записи при прореживании до 2,5 кадра в секунду — это около 150 проходов
конвейера. На видеокарте порядка 30 секунд, на процессоре — минуты.

Задача исполняется в том же процессе фоновой задачей FastAPI. Техническое
задание предполагает оркестратор с очередью, и для промышленной установки он
нужен; здесь же важнее, чтобы функция работала и её показатели можно было
измерить. Граница вынесена так, чтобы замена исполнителя не затронула ни
контракт, ни расчёт экспозиции.
"""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path

from PIL import Image

from logo_service import video_history
from logo_service.brands import BrandDictionary
from logo_service.pipeline import LogoPipeline, PipelineDetection
from logo_service.schemas import (
    BBox,
    BrandExposure,
    BrandExposureReport,
    Detection,
    FrameProgress,
    JobStatus,
    JobStatusEnum,
)
from logo_service.store import store
from logo_service.video.exposure import ExposureAccumulator
from logo_service.video.frames import iter_frames, probe, step_for
from logo_service.video.preview import encode_preview

# Сторона превью кадра хода обработки. Превью — то, что оператор смотрит в
# проигрывателе, поэтому оно должно быть крупным: при 360 px кадр в интерфейсе
# выходил мелким, а растягивать такую копию бессмысленно — она размыта.
# Раздувания ответа не происходит: опрос /jobs/{id}?frames_from=N забирает
# только новые кадры, а не все накопленные заново.
PROGRESS_PREVIEW_SIDE = 960


def to_detection(found: PipelineDetection, dictionary: BrandDictionary) -> Detection:
    """PipelineDetection → Detection контракта. Общее для /detect/image и
    построчного хода /detect/video — расхождение между ними означало бы, что
    оператор видит на кадре не то, что вернул бы обычный запрос по картинке."""
    brand_id, brand_name = dictionary.resolve(found.class_name)
    return Detection(
        class_id=next(
            (c.class_id for c in store.classes.values() if c.name == found.class_name),
            found.class_name,
        ),
        class_name=found.class_name,
        brand_id=brand_id,
        brand_name=brand_name,
        bbox=BBox(x=found.bbox[0], y=found.bbox[1], width=found.bbox[2], height=found.bbox[3]),
        confidence=found.score,
    )


def _preview(image: Image.Image, side: int = PROGRESS_PREVIEW_SIDE) -> str:
    preview = image.convert("RGB")
    preview.thumbnail((side, side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


# Сколько кадров в секунду обрабатывать. Значение выбрано измерением, а не на
# глаз: конвейер тратит 0,203 с на кадр, а ТЗ требует обрабатывать вдвое быстрее
# реального времени, то есть минуту записи за 30 секунд. При 2,5 кадра в секунду
# минута даёт 150 проходов и 30,5 секунды работы — ровно в требование.
#
# Логотип держится в кадре секундами, поэтому такой частоты достаточно, чтобы
# присутствие не пропустить. Расплата — точность длительности около 0,4 секунды,
# и она указывается в отчёте.
DEFAULT_SAMPLED_FPS = 2.5


def process_video(
    path: Path,
    job_id: str,
    media_id: str,
    pipeline: LogoPipeline,
    sampled_fps: float = DEFAULT_SAMPLED_FPS,
    max_frames: int = 0,
) -> None:
    """Разбирает запись и складывает отчёт в хранилище. Исключения не поднимает:
    работа фоновая, и об отказе сообщается состоянием задачи."""
    started = time.perf_counter()
    job = JobStatus(job_id=job_id, status=JobStatusEnum.processing, media_id=media_id)
    store.jobs[job_id] = job
    try:
        info = probe(path)
        step = step_for(info.fps, sampled_fps)
        step_ms = int(step / info.fps * 1000)
        job.log.append(
            f"Запись {info.duration_ms / 1000:.1f} с, {info.width}×{info.height}, "
            f"{info.fps:.2f} к/с — берём каждый {step}-й кадр (~{step_ms} мс)."
        )
        # Словарь читается на каждую запись, а не кэшируется: он правится через
        # API, и обработка должна идти по действующей редакции.
        dictionary = BrandDictionary.load()
        accumulator = ExposureAccumulator(info.width, info.height, step_ms, resolve=dictionary.resolve)

        for frame in iter_frames(path, step=step, limit=max_frames):
            found = pipeline.detect(frame.image)
            accumulator.add_frame(frame.timestamp_ms, found)

            detections = [to_detection(item, dictionary) for item in found]
            # Строка лога и превью-кадр добавляются на каждый обработанный кадр —
            # не переписывая прежние, а дописывая: опрашивающий должен увидеть
            # весь ход разбора с начала, даже если сам подключился с запаздыванием.
            summary = (
                ", ".join(f"{d.class_name} {d.confidence:.2f}" for d in detections) if detections else "—"
            )
            job.log.append(f"{frame.timestamp_ms} мс: {summary}")
            job.frames.append(
                FrameProgress(
                    timestamp_ms=frame.timestamp_ms,
                    width=frame.image.width,
                    height=frame.image.height,
                    image=_preview(frame.image),
                    detections=detections,
                )
            )

        # Идентификаторы классов подставляются по имени: галерея хранит имена, а
        # наружу контракт отдаёт идентификаторы зарегистрированных классов.
        by_name = {c.name: c.class_id for c in store.classes.values()}
        summaries = accumulator.summarize()
        exposures = [
            BrandExposure(
                class_id=by_name.get(summary.class_name, summary.class_name),
                class_name=summary.class_name,
                brand_id=summary.class_name,
                brand_name=summary.brand_name,
                source_classes=list(summary.source_classes),
                duration_ms=summary.duration_ms,
                avg_frame_area_share=summary.avg_frame_area_share,
                max_frame_area_share=summary.max_frame_area_share,
                appearances=summary.appearances,
                first_seen_ms=summary.first_seen_ms,
                last_seen_ms=summary.last_seen_ms,
                frames_present=summary.frames_present,
                best_confidence=summary.best_score,
            )
            for summary in summaries
        ]
        forbidden = dictionary.forbidden_pairs(s.class_name for s in summaries)

        store.exposure_reports[job_id] = BrandExposureReport(
            job_id=job_id,
            media_id=media_id,
            exposures=exposures,
            video_duration_ms=info.duration_ms,
            source_fps=round(info.fps, 2),
            sampled_fps=round(info.fps / step, 2),
            frames_processed=accumulator.frames_seen,
            duration_granularity_ms=step_ms,
            seconds_spent=round(time.perf_counter() - started, 2),
            forbidden_pairs=[list(pair) for pair in forbidden],
        )
        # Компактная копия записи — для плавного просмотра в истории. Кадры
        # разбора идут 2,5 в секунду, и плавный показ из них не собрать.
        # Кодируем до статуса done: клиент сохраняет результат в историю сразу
        # после него и передаёт media_id — превью к этому моменту уже на диске.
        if encode_preview(path, video_history.preview_path(media_id)):
            job.log.append("Превью записи для истории готово.")
        else:
            job.log.append("Превью записи не сделано — в истории будет покадровый просмотр.")
        job.log.append(f"Готово: {accumulator.frames_seen} кадров, найдено брендов: {len(exposures)}.")
        job.status = JobStatusEnum.done
    except Exception as error:
        # Статус и строка ошибки — на тот же объект, а не на новый: замена
        # объекта стёрла бы весь накопленный лог и превью, и оператор увидел бы
        # отказ без единой подсказки о том, что происходило до него.
        job.status = JobStatusEnum.failed
        job.error = f"{type(error).__name__}: {error}"
        job.log.append(f"Ошибка: {job.error}")
    finally:
        # Загруженный файл — временный: держать копии чужого видео дольше
        # обработки незачем, и ТЗ этого не требует.
        path.unlink(missing_ok=True)
