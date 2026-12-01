"""Заглушка хранилища состояния сервиса на время скелета API (Шаг 1).

На Шаге 3 регистрация класса будет означать реальное построение эмбеддингов
эталонов и добавление их в FAISS-галерею (см. src/logo_service/embedder/),
а не просто запись в словарь.
"""

from __future__ import annotations

from logo_service.schemas import BrandExposureReport, JobStatus, LogoClass


class InMemoryStore:
    def __init__(self) -> None:
        self.classes: dict[str, LogoClass] = {}
        self.jobs: dict[str, JobStatus] = {}
        self.exposure_reports: dict[str, BrandExposureReport] = {}
        # Превью по идентификатору класса. Нужны интерфейсу: без них
        # автогенерация происходит незаметно, а о составе галереи известно
        # только по названиям.
        self.exemplar_previews: dict[str, list[str]] = {}
        self.synthetic_previews: dict[str, list[dict[str, str]]] = {}
        self.generation_notes: dict[str, dict[str, str]] = {}
        # Исходные эталоны как они загружены, с прозрачностью. Нужны проверке
        # распознаваемости: она собирает проверочные кадры наложением логотипа
        # на фон, а превью для этого не годятся — они уменьшены до 220 точек и
        # приведены к RGB, то есть лишились и разрешения, и альфа-канала.
        # Пять изображений на класс; при промышленной установке им место в
        # объектном хранилище рядом с прочим состоянием, а не в памяти процесса.
        self.exemplar_originals: dict[str, list] = {}
        self.registration_seed: dict[str, int] = {}
        # Сколько синтетических вариантов просили на КАЖДЫЙ эталон: без этого
        # нельзя заново собрать полную галерею другим кодировщиком — в
        # LogoClass хранится только итоговое число.
        self.registration_synthetic: dict[str, int] = {}
        # Описание логотипа по бренду (английский, форма/цвет/видимые надписи).
        # Пустое — текстовое правило для бренда не применяется.
        self.class_descriptions: dict[str, str] = {}


store = InMemoryStore()
