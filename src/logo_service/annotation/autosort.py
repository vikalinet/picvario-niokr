"""Первый этап сбора набора: автоматическая сортировка «есть логотип / нет».

Оператор загружает архив в сотни и тысячи фотографий; размечать их подряд
незачем — в большой доле логотипа нет вовсе. Конвейер заранее делит набор на
две группы, и разметка (второй этап) начинается с тех, где логотип вероятен.

**Признак — «логотипность» областей первой ступени**, а не распознавание
бренда: бренды в наборе в основном не зарегистрированы, а вопрос здесь «есть ли
логотип вообще». Фото относится к группе «с логотипом», если хоть одна область
проходит тот же порог, которым логотипность отсекает области в самом конвейере
(0,015 в пресетах «Полнота» и «Баланс»). Для отдельной области этот порог
измерен (логотипы в среднем +0,026, фон −0,011); **для решения по целому фото
он не измерен** — поэтому сортировка лишь предварительная: окончательно решает
оператор, а совпадение его решений с сортировкой считается (`agreement`) и
служит замером её качества. Ошибка выбрана в сторону полноты: лишнее фото в
группе «с логотипом» стоит оператору секунды, пропущенное — потерю примера.

Попутно сохраняются найденные области — подсказка на втором этапе берёт их
готовыми, без повторного прогона модели при открытии кадра.

Результаты хранятся в отдельной таблице базы (`autosort`), а не в описи
картинок: сортировка идёт в фоне, пока оператор загружает новые архивы, и
запись в общий файл из двух мест теряла бы добавленное.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime

from PIL import Image

# Порог логотипности области — как в пресетах «Полнота» и «Баланс».
LOGONESS_THRESHOLD = 0.015
# Сколько областей-кандидатов рассматривать на фото. Столько же берёт
# подсказка на втором этапе, чтобы сохранённые области ей подходили.
TOP_K = 8


def score_image(pipeline, image: Image.Image) -> dict:
    """Решение по одному фото: есть ли область, похожая на логотип."""
    proposals = pipeline.proposer.propose(image, top_k=TOP_K)
    areas: list[dict] = []
    if proposals:
        crops = [image.crop((x, y, x + w, y + h)) for x, y, w, h in (p.bbox for p in proposals)]
        gallery = pipeline.gallery
        logoness = (gallery.embed(crops) @ gallery.logo_direction().T).squeeze(1).tolist()
        areas = [
            {"bbox": list(p.bbox), "objectness": round(p.objectness, 6), "logoness": round(value, 4)}
            for p, value in zip(proposals, logoness, strict=True)
        ]
        areas.sort(key=lambda area: area["logoness"], reverse=True)
    best = areas[0]["logoness"] if areas else None
    return {
        "логотип": best is not None and best >= LOGONESS_THRESHOLD,
        "оценка": best,
        "области": areas,
        "при": datetime.now(UTC).isoformat(timespec="seconds"),
    }


class AutoSorter:
    """Фоновая сортировка: одна на процесс, берёт все ещё не рассортированные.

    Задание не привязано к конкретной загрузке: запуск просто досортировывает
    всё, чего нет в результатах. Поэтому новая загрузка во время работы не
    теряется, а после перезапуска сервиса сортировка продолжается с места
    остановки одной командой.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.state = self._idle_state()

    @staticmethod
    def _idle_state() -> dict:
        return {
            "running": False,
            "total": 0,
            "done": 0,
            "with_logo": 0,
            "without_logo": 0,
            "failed": 0,
            "current": None,
            "started": None,
            "seconds_per_image": None,
            "error": None,
        }

    def status(self) -> dict:
        with self._lock:
            state = dict(self.state)
        remaining = state["total"] - state["done"]
        state["eta_seconds"] = (
            round(remaining * state["seconds_per_image"])
            if state["running"] and state["seconds_per_image"]
            else None
        )
        return state

    def start(self, dataset_factory: Callable, pipeline_factory: Callable) -> bool:
        """Запустить, если не идёт. Возвращает, было ли запущено новое задание."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                return False
            self.state = self._idle_state() | {"running": True, "started": time.time()}
            self._thread = threading.Thread(
                target=self._run,
                args=(dataset_factory, pipeline_factory),
                daemon=True,
                name="dataset-autosort",
            )
            self._thread.start()
            return True

    def _run(self, dataset_factory: Callable, pipeline_factory: Callable) -> None:
        try:
            pipeline = pipeline_factory()
            processed_before: set[str] = set()
            while True:
                # Набор перечитывается каждый круг: пока шла сортировка, могли
                # загрузить новые архивы — они досортируются в этом же задании.
                dataset = dataset_factory()
                store = dataset.autosort_store()
                queue = [
                    key for key in dataset.sources if key not in store.images and key not in processed_before
                ]
                with self._lock:
                    self.state["total"] = self.state["done"] + len(queue)
                if not queue:
                    break
                for key in queue:
                    processed_before.add(key)
                    self._sort_one(dataset, store, pipeline, key)
        except Exception as error:
            with self._lock:
                self.state["error"] = f"{type(error).__name__}: {error}"
        finally:
            with self._lock:
                self.state["running"] = False
                self.state["current"] = None

    def _sort_one(self, dataset, store, pipeline, key: str) -> None:
        with self._lock:
            self.state["current"] = dataset.sources[key]["имя"]
        began = time.time()
        try:
            # По рабочей копии (поворот по EXIF применён, размер ограничен);
            # области сохраняются в координатах оригинала, как и разметка.
            image, scale = dataset.work_image(key)
            result = score_image(pipeline, image)
            for area in result["области"]:
                area["bbox"] = [round(v / scale) for v in area["bbox"]]
        except Exception as error:
            with self._lock:
                self.state["failed"] += 1
                self.state["done"] += 1
            # Отметка о сбое сохраняется, чтобы фото не бралось в работу по кругу.
            store.images[key] = {"логотип": None, "ошибка": f"{type(error).__name__}: {error}"}
            store.save()
            return
        store.images[key] = result
        store.save()
        elapsed = time.time() - began
        with self._lock:
            state = self.state
            state["done"] += 1
            state["with_logo" if result["логотип"] else "without_logo"] += 1
            # Скользящее среднее — оценка оставшегося времени не скачет от фото к фото.
            previous = state["seconds_per_image"]
            state["seconds_per_image"] = elapsed if previous is None else 0.8 * previous + 0.2 * elapsed


_sorter = AutoSorter()


def get_autosorter() -> AutoSorter:
    """Зависимость FastAPI: один сортировщик на процесс."""
    return _sorter


__all__ = ["LOGONESS_THRESHOLD", "TOP_K", "AutoSorter", "get_autosorter", "score_image"]
