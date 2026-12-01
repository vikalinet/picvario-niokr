"""База описи собственного набора: партии, картинки, разметка, сортировка, журнал правок.

Раньше всё лежало в JSON-файлах рядом с картинками. Их хватало одному
разметчику, но не нескольким сразу и не передаче заказчику «вместе с базой»:
файл переписывается целиком, и две одновременные правки теряют одна другую.

Схема — обычные таблицы с колонками, а не JSON в одной ячейке: после передачи
базу будут читать запросами. JSON остаётся только там, где данные по природе
вложенные (рамки кадра, области сортировки, расхождения журнала).

Подключение — LOGO_DATABASE_URL (SQLAlchemy URL):

    postgresql+psycopg://user:password@host:5432/logos   развёртывание
    sqlite:///путь/к/dataset.sqlite3                     по умолчанию, рядом с описью

Схема создаётся и обновляется миграциями Alembic (annotation/migrations) при
первом подключении процесса; девопсы могут выполнить их и заранее:
`alembic -c src/logo_service/annotation/migrations/alembic.ini upgrade head`.
"""

from __future__ import annotations

import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Engine,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    event,
    func,
    insert,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB

from logo_service.annotation.corrections import KIND_NAMES, KINDS, CorrectionRecord, compare
from logo_service.annotation.store import VALID_STATUSES, Box, ImageRecord, Status

# В Postgres — JSONB: по нему можно строить запросы и индексы.
Json = JSON().with_variant(JSONB(), "postgresql")

metadata = MetaData()

batches = Table(
    "batches",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("created_at", String(32), nullable=False),
    Column("updated_at", String(32)),
    Column("licence", String(32), nullable=False),
    Column("note", Text, nullable=False, default=""),
    Column("archives", Json, nullable=False, default=list),
    Column("loose_count", Integer, nullable=False, default=0),
    Column("accepted", Integer, nullable=False, default=0),
    Column("duplicates", Integer, nullable=False, default=0),
    Column("refused", Integer, nullable=False, default=0),
)

images = Table(
    "images",
    metadata,
    Column("key", String(32), primary_key=True),
    Column("sha256", String(64), nullable=False, unique=True),
    Column("original_file", Text, nullable=False),
    Column("work_file", Text),
    Column("work_scale", Float),
    Column("original_name", Text, nullable=False),
    Column("licence", String(32), nullable=False, index=True),
    Column("note", Text, nullable=False, default=""),
    # Размер — после поворота по EXIF: в этих координатах хранятся рамки.
    Column("width", Integer, nullable=False),
    Column("height", Integer, nullable=False),
    Column("split", String(16), nullable=False),
    Column("uploaded_at", String(32), nullable=False),
    Column("batch_id", String(64), index=True),
    Column("trashed_at", String(32)),
)

annotation_rows = Table(
    "annotations",
    metadata,
    Column("key", String(32), primary_key=True),
    Column("width", Integer, nullable=False),
    Column("height", Integer, nullable=False),
    Column("status", String(16), nullable=False, index=True),
    Column("boxes", Json, nullable=False, default=list),
    Column("updated_at", String(32)),
    # Кто разметил — заполняется, когда появятся учётные записи (этап 3).
    Column("updated_by", Text),
)

autosort = Table(
    "autosort",
    metadata,
    Column("key", String(32), primary_key=True),
    Column("has_logo", Boolean),
    Column("score", Float),
    Column("areas", Json, nullable=False, default=list),
    Column("sorted_at", String(32)),
    Column("error", Text),
)

pending_suggestions = Table(
    "pending_suggestions",
    metadata,
    Column("key", String(32), primary_key=True),
    Column("at", String(32), nullable=False),
    Column("proposals", Json, nullable=False),
    Column("setup", Json, nullable=False),
)

correction_records = Table(
    "correction_records",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("key", String(32), nullable=False, index=True),
    Column("at", String(32), nullable=False),
    Column("width", Integer, nullable=False),
    Column("height", Integer, nullable=False),
    Column("suggested", Integer, nullable=False),
    Column("confirmed", Integer, nullable=False),
    Column("counts", Json, nullable=False),
    Column("setup", Json, nullable=False),
    Column("discrepancies", Json, nullable=False),
)

deleted_images = Table(
    "deleted_images",
    metadata,
    Column("key", String(32), primary_key=True),
    Column("sha256", String(64), nullable=False),
    Column("original_name", Text, nullable=False),
    Column("licence", String(32), nullable=False),
    Column("batch_id", String(64)),
    Column("uploaded_at", String(32), nullable=False),
    Column("deleted_at", String(32), nullable=False),
)

settings = Table(
    "settings",
    metadata,
    Column("name", String(64), primary_key=True),
    Column("value", Json, nullable=False),
)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---- подключение -----------------------------------------------------------

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_engines: dict[str, Engine] = {}
_engines_lock = threading.Lock()


class DatabaseConfigError(RuntimeError):
    """База не задана или задана не PostgreSQL."""


def database_url(root: Path) -> str:
    """Адрес базы. Всегда PostgreSQL — и в разработке, и при развёртывании.

    Решено держать одну СУБД везде: различия диалектов (JSONB, блокировки,
    одновременная запись) проявлялись бы только у заказчика. SQLite — лишь в
    автотестах, где его явно разрешает LOGO_ALLOW_SQLITE=1 (tests/conftest.py).
    """
    url = os.environ.get("LOGO_DATABASE_URL", "").strip()
    allow_sqlite = os.environ.get("LOGO_ALLOW_SQLITE") == "1"
    if not url and allow_sqlite:
        return f"sqlite:///{(root / 'dataset.sqlite3').as_posix()}"
    if not url:
        raise DatabaseConfigError(
            "Не задан LOGO_DATABASE_URL — адрес базы PostgreSQL, например "
            "postgresql+psycopg://logos:пароль@localhost:5433/logos. Локально базу поднимает "
            "`docker compose -f deploy/logos/docker-compose.yml up -d postgres`."
        )
    if not url.startswith("postgresql") and not allow_sqlite:
        raise DatabaseConfigError(
            f"Набор работает только с PostgreSQL, а LOGO_DATABASE_URL = {url.split(':')[0]}:…"
        )
    return url


def migrate(engine: Engine) -> None:
    """Довести схему до последней версии миграциями Alembic."""
    from alembic import command
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")


def get_engine(root: Path) -> Engine:
    """Подключение к базе набора — одно на процесс и адрес, схема обновлена."""
    url = database_url(root)
    with _engines_lock:
        engine = _engines.get(url)
        if engine is None:
            if url.startswith("sqlite"):
                root.mkdir(parents=True, exist_ok=True)
            # Ограничение на установление соединения: healthcheck и запросы не
            # должны висеть минутами, если БД недоступна по сети.
            connect_args = {"connect_timeout": 3} if url.startswith("postgresql") else {}
            engine = create_engine(url, future=True, connect_args=connect_args)
            if url.startswith("sqlite"):
                # SQLite: внешние ключи и ожидание вместо ошибки при занятой базе
                # (фоновая сортировка пишет параллельно с запросами).
                @event.listens_for(engine, "connect")
                def _sqlite_pragmas(connection, _record) -> None:
                    cursor = connection.cursor()
                    cursor.execute("PRAGMA journal_mode=WAL")
                    cursor.execute("PRAGMA busy_timeout=10000")
                    cursor.close()

            migrate(engine)
            _engines[url] = engine
        return engine


def upsert(connection, table: Table, values: dict[str, Any], key_columns: tuple[str, ...]) -> None:
    """Вставить или обновить строку — переносимо между SQLite и Postgres."""
    condition = [table.c[name] == values[name] for name in key_columns]
    exists = connection.execute(select(func.count()).select_from(table).where(*condition)).scalar()
    if exists:
        connection.execute(table.update().where(*condition).values(**values))
    else:
        connection.execute(insert(table).values(**values))


# ---- преобразование строк ↔ записи описи ----------------------------------
#
# Остальной код набора работает со словарями описи (поля по-русски, как в
# прежнем sources.json): так переход на базу не тронул ни маршруты, ни
# расчёт сводки. Здесь — единственное место, где они встречаются с колонками.


def image_to_source(row) -> dict:
    source = {
        "файл": row.original_file,
        "имя": row.original_name,
        "право": row.licence,
        "пометка": row.note,
        "ширина": row.width,
        "высота": row.height,
        "выборка": row.split,
        "загружено": row.uploaded_at,
        "sha256": row.sha256,
    }
    if row.work_file:
        source["рабочая"] = row.work_file
        source["масштаб"] = row.work_scale
    if row.batch_id:
        source["партия"] = row.batch_id
    if row.trashed_at:
        source["в_корзине"] = row.trashed_at
    return source


def source_to_image(key: str, source: dict) -> dict:
    return {
        "key": key,
        "sha256": source["sha256"],
        "original_file": source["файл"],
        "work_file": source.get("рабочая"),
        "work_scale": source.get("масштаб"),
        "original_name": source["имя"],
        "licence": source["право"],
        "note": source.get("пометка", ""),
        "width": source["ширина"],
        "height": source["высота"],
        "split": source["выборка"],
        "uploaded_at": source["загружено"],
        "batch_id": source.get("партия") or None,
        "trashed_at": source.get("в_корзине") or None,
    }


def batch_to_entry(row) -> dict:
    entry = {
        "создана": row.created_at,
        "право": row.licence,
        "пометка": row.note,
        "файлы": list(row.archives or []),
        "картинок_отдельно": row.loose_count,
        "принято": row.accepted,
        "дубли": row.duplicates,
        "отклонено": row.refused,
    }
    if row.updated_at:
        entry["обновлена"] = row.updated_at
    return entry


def entry_to_batch(batch_id: str, entry: dict) -> dict:
    return {
        "id": batch_id,
        "created_at": entry["создана"],
        "updated_at": entry.get("обновлена"),
        "licence": entry["право"],
        "note": entry.get("пометка", ""),
        "archives": list(entry.get("файлы", [])),
        "loose_count": entry.get("картинок_отдельно", 0),
        "accepted": entry.get("принято", 0),
        "duplicates": entry.get("дубли", 0),
        "refused": entry.get("отклонено", 0),
    }


def deleted_to_trace(row) -> dict:
    return {
        "имя": row.original_name,
        "право": row.licence,
        "партия": row.batch_id or "",
        "sha256": row.sha256,
        "загружено": row.uploaded_at,
        "удалено": row.deleted_at,
    }


def trace_to_deleted(key: str, trace: dict) -> dict:
    return {
        "key": key,
        "sha256": trace["sha256"],
        "original_name": trace["имя"],
        "licence": trace["право"],
        "batch_id": trace.get("партия") or None,
        "uploaded_at": trace["загружено"],
        "deleted_at": trace["удалено"],
    }


# ---- хранилища поверх базы: тот же интерфейс, что у прежних JSON-классов ---


class DbAnnotationStore:
    """Разметка в базе. Интерфейс — как у store.AnnotationStore."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        with engine.connect() as connection:
            self.images: dict[str, ImageRecord] = {
                row.key: ImageRecord(
                    width=row.width,
                    height=row.height,
                    status=row.status,
                    boxes=[
                        Box(tuple(b["bbox"]), b["class_name"], float(b.get("angle", 0.0)))
                        for b in row.boxes or []
                    ],
                    updated=row.updated_at,
                )
                for row in connection.execute(select(annotation_rows))
            }

    def get(self, key: str) -> ImageRecord | None:
        return self.images.get(key)

    def put(
        self, key: str, width: int, height: int, status: Status, boxes: list[Box], by: str | None = None
    ) -> ImageRecord:
        if status not in VALID_STATUSES:
            raise ValueError(f"Недопустимый статус '{status}'")
        if status == "annotated" and not boxes:
            raise ValueError("Кадр отмечен как размеченный, но ни одной рамки не задано")
        if status == "rejected" and boxes:
            raise ValueError("Кадр отмечен как не содержащий логотип, но рамки заданы")
        record = ImageRecord(width=width, height=height, status=status, boxes=boxes, updated=now())
        with self.engine.begin() as connection:
            upsert(
                connection,
                annotation_rows,
                {
                    "key": key,
                    "width": width,
                    "height": height,
                    "status": status,
                    "boxes": [box.to_dict() for box in boxes],
                    "updated_at": record.updated,
                    "updated_by": by,
                },
                ("key",),
            )
        self.images[key] = record
        return record

    def remove(self, keys: list[str]) -> None:
        with self.engine.begin() as connection:
            connection.execute(delete(annotation_rows).where(annotation_rows.c.key.in_(keys)))
        for key in keys:
            self.images.pop(key, None)

    def stats(self) -> dict:
        counts = {status: 0 for status in VALID_STATUSES}
        boxes = 0
        for record in self.images.values():
            counts[record.status] = counts.get(record.status, 0) + 1
            boxes += len(record.boxes)
        return {**counts, "boxes": boxes}


class DbCorrectionLog:
    """Журнал правок в базе. Интерфейс — как у corrections.CorrectionLog."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    @property
    def records(self) -> list[dict]:
        with self.engine.connect() as connection:
            rows = connection.execute(select(correction_records).order_by(correction_records.c.id))
            return [
                {
                    "key": row.key,
                    "at": row.at,
                    "width": row.width,
                    "height": row.height,
                    "suggested": row.suggested,
                    "confirmed": row.confirmed,
                    "counts": row.counts,
                    "setup": row.setup,
                    "discrepancies": row.discrepancies,
                }
                for row in rows
            ]

    @property
    def pending(self) -> dict[str, dict]:
        with self.engine.connect() as connection:
            return {
                row.key: {"at": row.at, "proposals": row.proposals, "setup": row.setup}
                for row in connection.execute(select(pending_suggestions))
            }

    def remember_suggestion(self, key: str, proposals: list[dict], setup: dict) -> None:
        with self.engine.begin() as connection:
            upsert(
                connection,
                pending_suggestions,
                {"key": key, "at": now(), "proposals": proposals, "setup": setup},
                ("key",),
            )

    def record(
        self,
        key: str,
        width: int,
        height: int,
        corrected: list[dict],
        predictions: dict[int, tuple[str, float]] | None = None,
    ) -> CorrectionRecord | None:
        """Сравнить правку с последней подсказкой и записать расхождения.

        Подсказка забирается и запись журнала делается в одной транзакции:
        две одновременные правки одного кадра не запишут одну подсказку дважды.
        """
        with self.engine.begin() as connection:
            shown = connection.execute(
                select(pending_suggestions).where(pending_suggestions.c.key == key)
            ).first()
            if shown is None:
                return None
            connection.execute(delete(pending_suggestions).where(pending_suggestions.c.key == key))
            entry = CorrectionRecord(
                key=key,
                at=now(),
                width=width,
                height=height,
                suggested=len(shown.proposals),
                confirmed=len(corrected),
                discrepancies=compare(shown.proposals, corrected, predictions),
                setup=shown.setup or {},
            )
            payload = entry.to_dict()
            connection.execute(
                insert(correction_records).values(
                    key=key,
                    at=payload["at"],
                    width=width,
                    height=height,
                    suggested=payload["suggested"],
                    confirmed=payload["confirmed"],
                    counts=payload["counts"],
                    setup=payload["setup"],
                    discrepancies=payload["discrepancies"],
                )
            )
        return entry

    def summary(self) -> dict:
        records = self.records
        totals = {kind: 0 for kind in KINDS}
        suggested = confirmed = 0
        for item in records:
            for kind, count in item.get("counts", {}).items():
                totals[kind] = totals.get(kind, 0) + count
            suggested += item.get("suggested", 0)
            confirmed += item.get("confirmed", 0)
        errors = sum(totals.values())
        return {
            "кадров_размечено_с_подсказкой": len(records),
            "подсказано_областей": suggested,
            "подтверждено_областей": confirmed,
            "расхождений_всего": errors,
            "по_роду": {KIND_NAMES[k]: v for k, v in totals.items()},
            "доля_по_роду": (
                {KIND_NAMES[k]: round(v / errors, 3) for k, v in totals.items()} if errors else {}
            ),
            "ожидает_разметки": len(self.pending),
        }


class DbAutoSortStore:
    """Итоги автосортировки в базе. Интерфейс — как у autosort.AutoSortStore:
    словарь images и save(); save() пишет только изменённые записи."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.images: dict[str, dict] = {}
        with engine.connect() as connection:
            for row in connection.execute(select(autosort)):
                self.images[row.key] = self._to_entry(row)
        self._saved = {key: dict(value) for key, value in self.images.items()}

    @staticmethod
    def _to_entry(row) -> dict:
        if row.error:
            return {"логотип": None, "ошибка": row.error}
        return {
            "логотип": row.has_logo,
            "оценка": row.score,
            "области": row.areas or [],
            "при": row.sorted_at,
        }

    def save(self) -> None:
        changed = {key: value for key, value in self.images.items() if self._saved.get(key) != value}
        if not changed:
            return
        with self.engine.begin() as connection:
            for key, entry in changed.items():
                upsert(
                    connection,
                    autosort,
                    {
                        "key": key,
                        "has_logo": entry.get("логотип"),
                        "score": entry.get("оценка"),
                        "areas": entry.get("области", []),
                        "sorted_at": entry.get("при"),
                        "error": entry.get("ошибка"),
                    },
                    ("key",),
                )
        self._saved.update({key: dict(value) for key, value in changed.items()})


def read_setting(engine: Engine, name: str) -> Any:
    with engine.connect() as connection:
        return connection.execute(select(settings.c.value).where(settings.c.name == name)).scalar()


def write_setting(engine: Engine, name: str, value: Any) -> None:
    with engine.begin() as connection:
        upsert(connection, settings, {"name": name, "value": value}, ("name",))
