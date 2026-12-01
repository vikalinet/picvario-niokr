"""Фоновый разбор ZIP-архива для страницы «Проверка».

Та же задача, что выбор нескольких картинок или папки: прогнать каждый файл
через конвейер и сохранить в историю одной загрузкой. Архив — третий способ
дать то же самое через один и тот же выбор файла (ImageDetect.tsx, isZip),
без отдельной кнопки «выбрать папку».

Разбор уходит в фоновый поток по тем же причинам, что и
annotation/archive_ingest.py: детекция на сотнях картинок — минуты, не
секунды, и ответ на запрос не должен ждать её целиком. В отличие от того
модуля, здесь нет лицензии и дедупа — это не накопление обучающего набора, а
проверка, повтор в истории никому не вредит.
"""

from __future__ import annotations

import contextlib
import io
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from logo_service import check_history, model_info
from logo_service.brands import BrandDictionary
from logo_service.pipeline import LogoPipeline
from logo_service.video.processing import to_detection

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
# Проверка — не накопление набора: архив на тысячи фото сюда не для этого
# (annotation/archive_ingest.py — для того, с лимитом в 20 000).
MAX_FILES = 2000
MAX_BYTES = 30 * 1024 * 1024


class CheckArchiveIngestor:
    """Фоновый разбор архивов для истории проверок — задание на партию (batch),
    тем же приёмом, что ArchiveIngestor (archive_ingest.py): состояние по
    блокировке, опрос через GET."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _idle_state() -> dict[str, Any]:
        return {
            "running": True,
            "total": None,
            "done": 0,
            "found": 0,
            "refused": 0,
            "current": None,
            "started": time.time(),
            "error": None,
        }

    def status(self, batch: str) -> dict[str, Any] | None:
        with self._lock:
            state = self._jobs.get(batch)
            return dict(state) if state is not None else None

    def start(self, pipeline: LogoPipeline, tmp_path: Path, archive_name: str, batch: str) -> None:
        """Запустить разбор в фоне. `tmp_path` — архив уже на диске целиком;
        файл удаляется по завершении, успешном или нет. `pipeline` — общий
        конвейер сервиса (как и в /detect/video — process_video получает его
        так же, напрямую, не фабрикой): конфигурация не меняется посреди
        разбора, а значит захватывать её на старте безопасно."""
        with self._lock:
            self._jobs[batch] = self._idle_state()
        thread = threading.Thread(
            target=self._run,
            args=(pipeline, tmp_path, archive_name, batch),
            daemon=True,
            name=f"check-archive-{batch}",
        )
        thread.start()

    def _run(self, pipeline: LogoPipeline, tmp_path: Path, archive_name: str, batch: str) -> None:
        try:
            self._process(pipeline, tmp_path, archive_name, batch)
        except Exception as error:
            with self._lock:
                self._jobs[batch]["error"] = str(error)
        finally:
            with self._lock:
                state = self._jobs[batch]
                state["running"] = False
                state["current"] = None
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)

    def _process(self, pipeline: LogoPipeline, tmp_path: Path, archive_name: str, batch: str) -> None:
        try:
            archive = zipfile.ZipFile(tmp_path)
        except zipfile.BadZipFile as error:
            raise ValueError("Файл не является ZIP-архивом или повреждён") from error

        dictionary = BrandDictionary.load()
        with archive:
            members = [
                info
                for info in archive.infolist()
                if not info.is_dir()
                and not info.filename.startswith("__MACOSX/")
                and not Path(info.filename).name.startswith(".")
                and info.filename.lower().endswith(IMAGE_SUFFIXES)
            ]
            if not members:
                raise ValueError("В архиве нет картинок (JPEG/PNG/WEBP)")
            if len(members) > MAX_FILES:
                raise ValueError(f"В архиве больше {MAX_FILES} картинок — разделите его на части")

            with self._lock:
                self._jobs[batch]["total"] = len(members)

            # Снимок моделей — только для первого сохранённого кадра; батч уже
            # существует к следующему, check_history.save() его не трогает
            # (см. model_info.describe_models — тот же приём, что в
            # routes_checks.py::save_check).
            models_snapshot: dict[str, Any] | None = model_info.describe_models(pipeline)
            for index, info in enumerate(members, start=1):
                name = Path(info.filename).name
                with self._lock:
                    self._jobs[batch]["current"] = name
                self._handle_member(
                    archive, info, name, pipeline, dictionary, batch, archive_name, models_snapshot
                )
                models_snapshot = None
                with self._lock:
                    self._jobs[batch]["done"] = index

    def _handle_member(
        self,
        archive: zipfile.ZipFile,
        info: zipfile.ZipInfo,
        name: str,
        pipeline: LogoPipeline,
        dictionary: BrandDictionary,
        batch: str,
        archive_name: str,
        models_snapshot: dict[str, Any] | None,
    ) -> None:
        if info.file_size > MAX_BYTES:
            with self._lock:
                self._jobs[batch]["refused"] += 1
            return
        data = archive.read(info)
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except UnidentifiedImageError:
            with self._lock:
                self._jobs[batch]["refused"] += 1
            return

        detections = [to_detection(found, dictionary) for found in pipeline.detect(image.convert("RGB"))]
        check_history.save(
            image=data,
            image_format=image.format,
            width=image.width,
            height=image.height,
            source_name=name,
            detector=pipeline.detector_name,
            encoder=pipeline.encoder_name,
            preset=pipeline.preset_name,
            detections=[item.model_dump() for item in detections],
            batch_id=batch,
            batch_name=archive_name,
            models=models_snapshot,
        )
        if detections:
            with self._lock:
                self._jobs[batch]["found"] += 1


_ingestor = CheckArchiveIngestor()


def get_check_archive_ingestor() -> CheckArchiveIngestor:
    """Зависимость FastAPI: один разборщик на процесс, задания — по партиям."""
    return _ingestor


__all__ = ["CheckArchiveIngestor", "get_check_archive_ingestor"]
