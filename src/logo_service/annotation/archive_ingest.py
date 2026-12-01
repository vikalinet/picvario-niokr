"""Фоновый разбор загруженного ZIP-архива.

Приём тела запроса (сетевая передача) и сам разбор архива — разные по
длительности вещи: сеть зависит от канала оператора, а разбор — от числа
фото и обращений к хранилищу (по два на фото: оригинал и рабочая копия).
Раньше оба шага шли одним синхронным вызовом внутри обработчика запроса, и
ответ не возвращался, пока не обработан весь архив — на тысячах фото это
минуты, в течение которых интерфейс не показывает никакого хода и выглядит
зависшим.

Здесь разбор уходит в фоновый поток сразу после того, как архив целиком лёг
на диск (сам приём уже завершён к этому моменту — раньше этого шага ответ
всё равно не отдать). Приём запроса делает маршрут (api/routes_dataset.py):
сохраняет файл во временный путь и передаёт его сюда. Интерфейс опрашивает
`GET /api/dataset/upload/status/{batch}` и показывает ход, как при
автосортировке (autosort.py — тот же приём: состояние по блокировке, одно
задание на партию).
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from pathlib import Path

from logo_service.annotation.dataset import DatasetError

# Сколько последних отказов хранить для показа в опросе — без ограничения
# список на архиве в тысячи файлов раздул бы ответ.
MAX_REFUSAL_EXAMPLES = 20


class ArchiveIngestor:
    """Фоновый разбор архивов — задание на партию (batch), не на процесс:
    несколько операторов могут грузить архивы одновременно, и статус каждой
    загрузки виден отдельно."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}

    @staticmethod
    def _idle_state() -> dict:
        return {
            "running": True,
            "total": None,
            "done": 0,
            "accepted": 0,
            "duplicates": 0,
            "refused": 0,
            "current": None,
            "started": time.time(),
            "seconds_per_file": None,
            "error": None,
            "refused_examples": [],
        }

    def status(self, batch: str) -> dict | None:
        """Состояние задания партии; None — такой партии не было или сервис
        перезапускался (состояние не переживает перезапуск, в отличие от уже
        сохранённых в базу результатов)."""
        with self._lock:
            state = self._jobs.get(batch)
            if state is None:
                return None
            state = dict(state)
        remaining = (state["total"] - state["done"]) if state["total"] is not None else None
        state["eta_seconds"] = (
            round(remaining * state["seconds_per_file"])
            if state["running"] and state["seconds_per_file"] and remaining is not None
            else None
        )
        return state

    def start(
        self,
        dataset_factory: Callable,
        tmp_path: Path,
        archive_name: str,
        licence: str,
        note: str,
        batch: str,
        on_done: Callable[[], object] | None = None,
    ) -> None:
        """Запустить разбор в фоне. `tmp_path` — архив уже на диске целиком;
        файл удаляется по завершении, успешном или нет."""
        with self._lock:
            self._jobs[batch] = self._idle_state()
        thread = threading.Thread(
            target=self._run,
            args=(dataset_factory, tmp_path, archive_name, licence, note, batch, on_done),
            daemon=True,
            name=f"dataset-archive-{batch}",
        )
        thread.start()

    def _run(
        self,
        dataset_factory: Callable,
        tmp_path: Path,
        archive_name: str,
        licence: str,
        note: str,
        batch: str,
        on_done: Callable[[], object] | None,
    ) -> None:
        began_member = time.time()

        def progress(done: int, total: int, result: dict) -> None:
            nonlocal began_member
            now = time.time()
            elapsed = now - began_member
            began_member = now
            with self._lock:
                state = self._jobs[batch]
                state["total"] = total
                state["done"] = done
                state["current"] = result.get("name")
                if result["status"] == "принят":
                    state["accepted"] += 1
                elif result["status"] == "дубль":
                    state["duplicates"] += 1
                else:
                    state["refused"] += 1
                    state["refused_examples"] = (state["refused_examples"] + [result])[-MAX_REFUSAL_EXAMPLES:]
                previous = state["seconds_per_file"]
                state["seconds_per_file"] = elapsed if previous is None else 0.8 * previous + 0.2 * elapsed

        try:
            dataset = dataset_factory()
            with tmp_path.open("rb") as fileobj:
                results = dataset.add_archive(
                    fileobj, archive_name, licence, note, batch, on_progress=progress
                )
            accepted = sum(1 for item in results if item["status"] == "принят")
            duplicates = sum(1 for item in results if item["status"] == "дубль")
            refused = sum(1 for item in results if item["status"] == "отклонён")
            files = [f"{archive_name} ({len(results)} файлов)"]
            dataset.record_batch(batch, licence, note, files, accepted, duplicates, refused)
            if accepted and on_done is not None:
                on_done()
        except DatasetError as error:
            with self._lock:
                self._jobs[batch]["error"] = str(error)
        except Exception as error:
            with self._lock:
                self._jobs[batch]["error"] = f"{type(error).__name__}: {error}"
        finally:
            with self._lock:
                state = self._jobs[batch]
                state["running"] = False
                state["current"] = None
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


_ingestor = ArchiveIngestor()


def get_archive_ingestor() -> ArchiveIngestor:
    """Зависимость FastAPI: один разборщик на процесс, задания — по партиям."""
    return _ingestor


__all__ = ["ArchiveIngestor", "get_archive_ingestor"]
