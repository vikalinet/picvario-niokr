"""База демо-сервиса распознавания: зарегистрированные бренды и сохранённые
результаты проверки — отдельная от базы инструмента сбора набора.

Нарочно не та же база, что в annotation/db.py: датасет-инструмент — отдельная
система (партии, разметка, несколько операторов), и сброс/перенос его базы не
должен попутно стирать бренды демо-сервиса распознавания. Схема здесь
небольшая и вряд ли будет расти так же, как у набора, — обновляется прямым
`create_all`, без Alembic.

Подключение — LOGO_GALLERY_DATABASE_URL (SQLAlchemy URL):

    postgresql+psycopg://user:password@host:5432/logos_gallery   развёртывание
    sqlite:///путь/к/gallery.sqlite3                              по умолчанию

В отличие от annotation/db.py (там база обязательна — несколько операторов,
передача заказчику), здесь SQLite по умолчанию — не только для тестов: это
демонстрационный сервис (routes_web.py), а не поставляемый артефакт, и
требовать Postgres для локального запуска было бы лишним трением.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from sqlalchemy import (
    Column,
    Engine,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
)

ROOT = Path(__file__).resolve().parents[2]
GALLERY_DIR = ROOT / "data" / "gallery"

metadata = MetaData()

gallery_classes = Table(
    "gallery_classes",
    metadata,
    Column("class_id", String(64), primary_key=True),
    Column("name", String(255), nullable=False),
    Column("synthetic_variants", Integer, nullable=False),
    Column("seed", Integer, nullable=False),
    Column("created_at", String(32), nullable=False),
)

gallery_exemplars = Table(
    "gallery_exemplars",
    metadata,
    Column("class_id", String(64), primary_key=True),
    Column("position", Integer, primary_key=True),
    Column("data", LargeBinary, nullable=False),
    Column("image_format", String(16)),
)

# Описание логотипа, введённое оператором. Отдельной таблицей, а не колонкой
# gallery_classes: новая таблица создаётся create_all и на старой базе, без
# ALTER TABLE. Пустое описание просто отсутствует.
gallery_descriptions = Table(
    "gallery_descriptions",
    metadata,
    Column("class_id", String(64), primary_key=True),
    Column("description", Text, nullable=False),
)

# Сохранённые результаты проверки картинки («Проверка» → «Сохранить
# результат»). detections — JSON-список найденного, с уверенностью каждой
# находки: по нему строятся фильтры «найдено / не найдено» и «уверенность
# не ниже» на фронтенде, без обращения к базе на каждый фильтр.
check_results = Table(
    "check_results",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("created_at", String(32), nullable=False),
    Column("source_name", String(255), nullable=False),
    Column("width", Integer, nullable=False),
    Column("height", Integer, nullable=False),
    Column("image", LargeBinary, nullable=False),
    Column("image_format", String(16)),
    Column("detector", String(32), nullable=False),
    Column("encoder", String(32), nullable=False),
    Column("preset", String(32), nullable=False),
    Column("detections", Text, nullable=False),
    # Загрузка (пачка или одиночная проверка), к которой относится кадр.
    # Пусто у записей, сохранённых до появления загрузок.
    Column("batch_id", String(36), index=True),
)

# Загрузка — один выбор файлов/папки на странице «Проверка» (или одиночная
# проверка): группа кадров, прогнанных одной конфигурацией. models — снимок
# того, чем считали (JSON, см. model_info.describe_models): имя модели,
# версия весов и на чём они дообучены. Хранится снимком, а не ссылкой: веса
# потом заменят, а история должна помнить, с чем были получены её результаты.
check_batches = Table(
    "check_batches",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("created_at", String(32), nullable=False),
    Column("name", String(255), nullable=False),
    Column("models", Text, nullable=False),
)

# Сохранённые результаты проверки видео. Не хранит сам файл записи — только
# то, что уже посчитано при разборе: покадровые миниатюры (data URI) и
# находки на каждой (JobStatus.frames), плюс отчёт по экспозиции бренда.
# Миниатюры и так уменьшены (video/processing.py PROGRESS_PREVIEW_SIDE),
# поэтому результат на порядок легче исходной записи. video_name — имя
# компактного mp4-превью в каталоге галереи (video_history.py): без него
# история показывает запись покадрово.
video_checks = Table(
    "video_checks",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("created_at", String(32), nullable=False),
    Column("source_name", String(255), nullable=False),
    Column("detector", String(32), nullable=False),
    Column("encoder", String(32), nullable=False),
    Column("preset", String(32), nullable=False),
    Column("frames", Text, nullable=False),
    Column("exposure_report", Text),
    Column("video_name", String(64)),
)

_engines: dict[str, Engine] = {}
_engines_lock = threading.Lock()


def database_url() -> str:
    url = os.environ.get("LOGO_GALLERY_DATABASE_URL", "").strip()
    if url:
        return url
    return f"sqlite:///{(GALLERY_DIR / 'gallery.sqlite3').as_posix()}"


def get_engine() -> Engine:
    """Подключение к базе галереи — одно на процесс, схема создана при первом обращении."""
    url = database_url()
    with _engines_lock:
        engine = _engines.get(url)
        if engine is None:
            if url.startswith("sqlite"):
                GALLERY_DIR.mkdir(parents=True, exist_ok=True)
            engine = create_engine(url, future=True)
            if url.startswith("sqlite"):

                @event.listens_for(engine, "connect")
                def _sqlite_pragmas(connection, _record) -> None:
                    cursor = connection.cursor()
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA busy_timeout=10000")
                    cursor.close()

            metadata.create_all(engine)
            _add_missing_columns(engine)
            _engines[url] = engine
        return engine


def _add_missing_columns(engine: Engine) -> None:
    """create_all не дописывает колонки в уже существующие таблицы. Колонки
    появились позже своих таблиц — добавляем их в старые базы."""
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    check_columns = {column["name"] for column in inspector.get_columns("check_results")}
    if "batch_id" not in check_columns:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE check_results ADD COLUMN batch_id VARCHAR(36)"))
            connection.execute(
                text("CREATE INDEX IF NOT EXISTS ix_check_results_batch_id ON check_results (batch_id)")
            )
    # video_name появилась вместе с mp4-превью записи (video_history.py): у старых
    # сохранённых проверок видео нет, и это штатное состояние — пустое значение.
    video_columns = {column["name"] for column in inspector.get_columns("video_checks")}
    if "video_name" not in video_columns:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE video_checks ADD COLUMN video_name VARCHAR(64)"))
