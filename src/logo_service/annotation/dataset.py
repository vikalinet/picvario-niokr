"""Собственный набор для дообучения детектора первой ступени.

Зачем отдельный набор, а не публичные: все подходящие публичные наборы
(QMUL-OpenLogo, LogoDet-3K, FlickrLogos-32) либо «только для некоммерческого
исследования», либо без лицензии вовсе. Веса, обученные на них, в поставку
заказчику не отдаются. Поэтому набор собирается свой, и главное его отличие от
публичных — **у каждой картинки записано, откуда она и на каком праве**.
Картинка без отметки права в набор не принимается.

Разметка — рамки «логотип», бренд необязателен: детектору первой ступени бренд
не нужен (он отвечает только на вопрос «похоже ли на логотип»), а разметка без
бренда в разы быстрее. Бренд пишется, если известен: пригодится для приёмочной
выборки и для второй ступени.

Файлы картинок — в хранилище (annotation/storage.py: каталог или S3):
оригинал байт в байт, рабочая копия с поворотом по EXIF, миниатюры.
**Координаты рамок — в пикселях оригинала после поворота по EXIF**; рабочая
копия меньше, и всё, что считается по ней, пересчитывается масштабом.

Опись, разметка, итоги сортировки, журнал правок и цели — в базе
(annotation/db.py: PostgreSQL при развёртывании, SQLite в каталоге
LOGO_DATASET_DIR по умолчанию). Прежние JSON-файлы описи переносятся в базу
автоматически при первом запуске и сохраняются с суффиксом .imported.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import statistics
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy import Engine, delete, func, insert, select

from logo_service.annotation import db
from logo_service.annotation.storage import Storage, StorageError, make_storage

ROOT = Path(__file__).resolve().parents[3]
# Каталог набора задаётся окружением: проверочная загрузка и настоящий сбор
# не должны делить один каталог, а на сервере набор лежит вне репозитория.
DATASET_DIR = Path(os.environ.get("LOGO_DATASET_DIR") or ROOT / "data" / "dataset")
# Сторона миниатюры для сетки просмотра, пикселей.
THUMB_SIDE = 360
# Длинная сторона рабочей копии. Детектор всё равно видит кадр не крупнее
# ~800–1300 px, а разметчику при увеличении хватает и этого: оригиналы по
# 20–30 МБ грузились бы в браузер секундами на каждый кадр.
WORK_SIDE = 2560
# Значения EXIF-поворота, при которых ширина и высота меняются местами.
TRANSPOSED_ORIENTATIONS = {5, 6, 7, 8}

# Подпись рамки, когда бренд не указан. Для детектора первой ступени все рамки
# — один класс, «логотип», независимо от этой подписи.
GENERIC_CLASS = "логотип"

# Право использования — отметка на каждой картинке. Составлено по условиям
# лицензий Creative Commons и типичным условиям стоков; это НЕ юридическое
# заключение — перед поставкой список показать юристу. Ключи хранятся в базе у
# загруженных картинок: старые не переименовывать, новые — только добавлять.
#
# «поставка» — можно ли обучать на картинке модель для заказчика; остальное —
# только замеры и исследование. «пометка» — что обязательно указать при
# загрузке (без этого не принимается). Не выбирается вовсе — «из интернета без
# лицензии» и «права неизвестны»: такие картинки не загружаются (в российском
# праве нет общего исключения для анализа данных, как в ЕС).
LICENCES: dict[str, dict] = {
    "own_shoot": {
        "название": "Своя съёмка",
        "поставка": True,
        "пояснение": "Снято нами — права наши, можно всё.",
    },
    "customer_archive": {
        "название": "Архив заказчика — право на обучение подтверждено",
        "поставка": True,
        "пояснение": "Заказчик письменно подтвердил право передать снимки для обучения.",
        "пометка": "чем подтверждено: письмо или договор, дата",
    },
    "cc0": {
        "название": "CC0 / общественное достояние",
        "поставка": True,
        "пояснение": "Можно всё, автора указывать не нужно.",
    },
    "cc_by": {
        "название": "CC BY",
        "поставка": True,
        "пояснение": "Можно для поставки при указании автора.",
        "пометка": "автор и ссылка на источник",
    },
    "customer_unconfirmed": {
        "название": "Архив заказчика — право на обучение не подтверждено",
        "поставка": False,
        "пояснение": "Снимки могут принадлежать клиентам и фотографам заказчика. Пока нет письменного "
        "подтверждения — только замеры; после подтверждения перенести в «подтверждено».",
    },
    "cc_by_sa": {
        "название": "CC BY-SA",
        "поставка": False,
        "пояснение": "Распространяется ли условие «на тех же условиях» на обученную модель, юридически "
        "не устоялось. До заключения юриста — только исследование.",
    },
    "cc_by_nc": {
        "название": "CC BY-NC и другие некоммерческие",
        "поставка": False,
        "пояснение": "Коммерческое использование запрещено — только исследование.",
    },
    "stock": {
        "название": "Стоковые фото",
        "поставка": False,
        "пояснение": "Многие стоки прямо запрещают обучение ИИ. Для поставки — только при явном "
        "разрешении в лицензии стока; иначе — только исследование.",
    },
    "research_only": {
        "название": "Наборы «только для исследований» (QMUL-OpenLogo, LogoDet-3K и т. п.)",
        "поставка": False,
        "пояснение": "Лицензия набора разрешает только некоммерческое исследование.",
    },
    # Для проверки инструмента и показа — любые картинки, в том числе без
    # лицензии. В обучение не идут никогда (ни в одну выгрузку), убираются
    # пачкой; держать только внутри, не выкладывать, удалить до передачи набора.
    "test_only": {
        "название": "Только для проверки — демо и тесты",
        "поставка": False,
        "проверка": True,
        "пояснение": "Любые картинки, чтобы проверить работу инструмента. В выгрузки для обучения не "
        "попадают — ни для поставки, ни для исследования. Убираются пачкой в разделе «Выгрузка»; "
        "до передачи набора заказчику — удалить.",
    },
}


def check_licence(licence: str, note: str) -> None:
    """Право указано и, где нужно, подкреплено пометкой — иначе картинка не принимается."""
    if licence not in LICENCES:
        raise DatasetError("Не указано право использования — без него картинка не принимается")
    required = LICENCES[licence].get("пометка")
    if required and not note.strip():
        raise DatasetError(f"Для «{LICENCES[licence]['название']}» укажите в пометке: {required}")


# Доля картинок, отложенных для замера прироста и не попадающих в обучение.
# Решается по содержимому файла, а не случайно и не по порядку загрузки: одна и
# та же картинка всегда попадает в одну и ту же часть, даже если набор
# пересобрать заново, — иначе замер однажды пошёл бы по кадрам, на которых
# учились.
HOLDOUT_EVERY = 10

# Ступени относительной высоты логотипа (доля высоты кадра). Именно
# относительной, а не в пикселях: детектор видит кадр, приведённый к своему
# размеру входа, и фото 4000 px и кадр 500 px сравнимы только в долях.
HEIGHT_BINS: tuple[tuple[float, float, str], ...] = (
    (0.0, 0.025, "до 2,5 %"),
    (0.025, 0.05, "2,5–5 %"),
    (0.05, 0.10, "5–10 %"),
    (0.10, 0.20, "10–20 %"),
    (0.20, 10.0, "свыше 20 %"),
)

# Эталонное распределение — контрольная часть QMUL-OpenLogo, 2125 объектов,
# медиана 8,4 % (посчитано 29.09.2026 по subset_manifest.json). Прошлая
# попытка дообучения (LogoDet-3K) не дала прироста именно из-за несовпадения
# распределения размеров с этим.
REFERENCE = {
    "источник": "QMUL-OpenLogo, контрольная часть: 2125 объектов",
    "медиана": 0.084,
    "доли": [0.115, 0.184, 0.267, 0.230, 0.204],
}

DEFAULT_GOALS = {
    "_о_целях": (
        "Цели первой вехи, не измеренные. Минимально достаточный объём никто не "
        "мерил: после вехи — пробное дообучение и кривая «объём — прирост», по ней "
        "цели пересматриваются. Ориентир сверху — обучающая часть QMUL-OpenLogo: "
        "22 989 изображений, 44 243 рамки."
    ),
    "изображений": 2000,
    # 1,92 рамки на изображение — соотношение обучающей части QMUL-OpenLogo.
    "рамок": 3850,
}

SUFFIX_BY_FORMAT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
MAX_BYTES = 30 * 1024 * 1024

# Архив распаковывается не на диск, а по одному файлу в память, — поэтому пути
# внутри архива (включая «../») ничего не могут перезаписать. Пределы ниже —
# защита от архива-бомбы: заявленный размер проверяется до чтения, а чтение
# ограничено тем же пределом, так что ложный заголовок не поможет.
ARCHIVE_MAX_FILES = 20_000
ARCHIVE_MAX_TOTAL_BYTES = 8 * 1024**3
ARCHIVE_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")


class DatasetError(ValueError):
    """Картинку нельзя принять — причина в тексте, для показа оператору."""


@dataclass
class Added:
    key: str
    name: str
    duplicate: bool


def _member_name(info: zipfile.ZipInfo) -> str:
    """Имя файла внутри архива с правильной кириллицей.

    Архиватор Windows пишет имена в кодировке DOS (cp866) и не ставит флаг
    UTF-8; Python тогда читает их как cp437, и «Витрина.jpg» превращается в
    «ÆΦΓαΦ¡á.jpg». Флаг 0x800 означает, что имя уже в UTF-8.
    """
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp866")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


class Dataset:
    def __init__(
        self, root: Path = DATASET_DIR, storage: Storage | None = None, engine: Engine | None = None
    ) -> None:
        self.root = root
        # Файлы — в хранилище; по умолчанию это тот же каталог, что и опись.
        self.storage = storage if storage is not None else make_storage(root)
        self.engine = engine if engine is not None else db.get_engine(root)
        import_legacy_json(self.engine, root)
        self.annotations = db.DbAnnotationStore(self.engine)
        self.corrections = db.DbCorrectionLog(self.engine)
        # Опись держится в памяти словарями (поля по-русски, как в прежнем
        # sources.json): так её читают сводка, выгрузка и маршруты. В базу
        # пишется точечно — изменённая запись, а не вся опись.
        self.sources: dict[str, dict] = {}
        # Партии загрузки: одна загрузка оператора, сколько бы порций и
        # архивов в ней ни было, с одним правом и пометкой. Нужны для аудита
        # прав: что, когда и откуда пришло в набор.
        self.batches: dict[str, dict] = {}
        # Следы картинок, удалённых через корзину навсегда: файла уже нет, а
        # запись осталась — чтобы та же картинка не вернулась повторной
        # загрузкой архива и чтобы в истории партий было видно, куда она делась.
        self.deleted: dict[str, dict] = {}
        with self.engine.connect() as connection:
            self.sources = {row.key: db.image_to_source(row) for row in connection.execute(select(db.images))}
            self.batches = {row.id: db.batch_to_entry(row) for row in connection.execute(select(db.batches))}
            self.deleted = {
                row.key: db.deleted_to_trace(row) for row in connection.execute(select(db.deleted_images))
            }

    # ---- запись в базу ------------------------------------------------------

    def _save_image(self, *keys: str) -> None:
        with self.engine.begin() as connection:
            for key in keys:
                db.upsert(connection, db.images, db.source_to_image(key, self.sources[key]), ("key",))

    def _save_batch(self, batch: str) -> None:
        with self.engine.begin() as connection:
            db.upsert(connection, db.batches, db.entry_to_batch(batch, self.batches[batch]), ("id",))

    # ---- приём картинок ----------------------------------------------------

    def add(self, data: bytes, original_name: str, licence: str, note: str = "", batch: str = "") -> Added:
        check_licence(licence, note)
        if len(data) > MAX_BYTES:
            raise DatasetError(f"Файл больше {MAX_BYTES // (1024 * 1024)} МБ")
        try:
            with Image.open(io.BytesIO(data)) as probe:
                image_format = probe.format
                width, height = probe.size
                probe.verify()
            # Размер — каким фото видит человек: телефон пишет снимок «лёжа» и
            # ставит метку поворота, браузер её применяет. Читается отдельным
            # открытием: verify() разрешён только сразу после открытия файла.
            with Image.open(io.BytesIO(data)) as probe:
                if probe.getexif().get(0x0112, 1) in TRANSPOSED_ORIENTATIONS:
                    width, height = height, width
        except (UnidentifiedImageError, OSError) as error:
            raise DatasetError("Файл не является изображением или повреждён") from error
        suffix = SUFFIX_BY_FORMAT.get(image_format or "")
        if not suffix:
            raise DatasetError(f"Формат {image_format} не принимается — нужен JPEG, PNG или WEBP")

        digest = hashlib.sha256(data).hexdigest()
        key = digest[:16]
        # Повтор той же картинки не добавляется второй раз: дубли раздули бы
        # набор и, попав в обе части, сделали бы замер на отложенной нечестным.
        if key in self.sources:
            return Added(key=key, name=self.sources[key]["имя"], duplicate=True)
        if key in self.deleted:
            raise DatasetError("Эта картинка уже была в наборе и удалена через корзину")

        original = f"originals/{key}{suffix}"
        self.storage.put(original, data, Image.MIME.get(image_format or "", "application/octet-stream"))
        work, scale = self._make_work_copy(key, data, width)
        self.sources[key] = {
            "файл": original,
            "рабочая": work,
            "масштаб": scale,
            "имя": original_name,
            "право": licence,
            "пометка": note.strip(),
            "ширина": width,
            "высота": height,
            "выборка": "отложенная" if int(digest[:8], 16) % HOLDOUT_EVERY == 0 else "обучение",
            "загружено": datetime.now(UTC).isoformat(timespec="seconds"),
            "sha256": digest,
        }
        if batch:
            self.sources[key]["партия"] = batch
        self._save_image(key)
        return Added(key=key, name=original_name, duplicate=False)

    def record_batch(
        self,
        batch: str,
        licence: str,
        note: str,
        files: list[str],
        accepted: int,
        duplicates: int,
        refused: int,
    ) -> dict:
        """Учёт одной порции загрузки в её партии. Порций у партии бывает
        много: интерфейс отправляет картинки по двадцать, архивы — по одному."""
        entry = self.batches.setdefault(
            batch,
            {
                "создана": datetime.now(UTC).isoformat(timespec="seconds"),
                "право": licence,
                "пометка": note.strip(),
                "файлы": [],
                "принято": 0,
                "дубли": 0,
                "отклонено": 0,
            },
        )
        archives = [name for name in files if name.lower().endswith(".zip")]
        loose = len(files) - len(archives)
        entry["файлы"].extend(archives)
        entry["картинок_отдельно"] = entry.get("картинок_отдельно", 0) + loose
        entry["принято"] += accepted
        entry["дубли"] += duplicates
        entry["отклонено"] += refused
        entry["обновлена"] = datetime.now(UTC).isoformat(timespec="seconds")
        self._save_batch(batch)
        return entry

    def batch_history(self) -> list[dict]:
        """Партии, новые сверху, с ходом разметки по каждой.

        Картинки, загруженные до появления учёта партий, сводятся в группы по
        праву, пометке и дню загрузки — точнее восстановить нельзя.
        """
        rows: dict[str, dict] = {}
        for batch, entry in self.batches.items():
            rows[batch] = {
                "id": batch,
                **entry,
                "картинок": 0,
                "размечено": 0,
                "без_логотипа": 0,
                "ожидает": 0,
                "восстановлена": False,
            }
        for key, source in self.sources.items():
            source_batch = source.get("партия")
            if not source_batch or source_batch not in rows:
                source_batch = self._legacy_batch(rows, source)
            row = rows[source_batch]
            row["картинок"] += 1
            if source.get("в_корзине"):
                row["в_корзине"] = row.get("в_корзине", 0) + 1
                continue
            record = self.annotations.get(key)
            status = record.status if record else "pending"
            row[{"annotated": "размечено", "rejected": "без_логотипа"}.get(status, "ожидает")] += 1
        for trace in self.deleted.values():
            if trace.get("партия") in rows:
                rows[trace["партия"]]["удалено"] = rows[trace["партия"]].get("удалено", 0) + 1
        for row in rows.values():
            licence = LICENCES.get(row["право"], {})
            row["право_название"] = licence.get("название", row["право"])
            row["поставка"] = bool(licence.get("поставка"))
        return sorted(rows.values(), key=lambda row: row["создана"], reverse=True)

    @staticmethod
    def _legacy_batch(rows: dict[str, dict], source: dict) -> str:
        """Группа для картинки, загруженной до учёта партий: по праву, дню и пометке."""
        batch = f"до-учёта:{source['право']}:{source['загружено'][:10]}:{source['пометка']}"
        row = rows.setdefault(
            batch,
            {
                "id": batch,
                "создана": source["загружено"],
                "право": source["право"],
                "пометка": source["пометка"],
                "файлы": [],
                "принято": 0,
                "дубли": 0,
                "отклонено": 0,
                "картинок": 0,
                "размечено": 0,
                "без_логотипа": 0,
                "ожидает": 0,
                "восстановлена": True,
            },
        )
        row["принято"] += 1
        if "/" in source["имя"]:
            archive = source["имя"].split("/", 1)[0]
            if archive not in row["файлы"]:
                row["файлы"].append(archive)
        row["создана"] = min(row["создана"], source["загружено"])
        return batch

    # ---- файлы: оригинал, рабочая копия, миниатюры --------------------------

    def _make_work_copy(self, key: str, data: bytes, width: int) -> tuple[str, float]:
        """Рабочая копия: поворот по EXIF применён, длинная сторона ≤ WORK_SIDE.

        Возвращает имя в хранилище и масштаб — во сколько раз копия меньше
        оригинала (после поворота). Рамки живут в координатах оригинала.
        """
        with Image.open(io.BytesIO(data)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((WORK_SIDE, WORK_SIDE), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=90)
        name = f"work/{key}.jpg"
        self.storage.put(name, buffer.getvalue(), "image/jpeg")
        return name, round(image.width / width, 6)

    @staticmethod
    def _original_name(source: dict) -> str:
        # Записи до появления хранилища: файл лежал в images/ под коротким именем.
        name = source["файл"]
        return name if "/" in name else f"images/{name}"

    def _ensure_work(self, key: str) -> dict:
        """Запись с рабочей копией. Для загруженных до появления рабочих копий
        копия делается при первом обращении — отдельный перенос не нужен."""
        source = self.sources.get(key)
        if source is None:
            raise StorageError(f"Нет картинки {key}")
        if not source.get("рабочая"):
            data = self.storage.get(self._original_name(source))
            work, scale = self._make_work_copy(key, data, source["ширина"])
            source.update({"рабочая": work, "масштаб": scale})
            self._save_image(key)
        return source

    def exists(self, key: str) -> bool:
        source = self.sources.get(key)
        return source is not None and self.storage.exists(self._original_name(source))

    def work_bytes(self, key: str) -> bytes:
        return self.storage.get(self._ensure_work(key)["рабочая"])

    def work_image(self, key: str) -> tuple[Image.Image, float]:
        """Рабочая копия и её масштаб: рамку из копии в оригинал — делением."""
        source = self._ensure_work(key)
        with Image.open(io.BytesIO(self.storage.get(source["рабочая"]))) as opened:
            return opened.convert("RGB"), source["масштаб"]

    def thumbnail(self, key: str, side: int = THUMB_SIDE) -> bytes:
        """Уменьшенная копия для сетки просмотра, с кэшем в хранилище.

        Делается из рабочей копии, где поворот по EXIF уже применён, —
        миниатюра выглядит как открытый кадр.
        """
        name = f"thumbs/{key}_{side}.jpg"
        if self.storage.exists(name):
            return self.storage.get(name)
        image, _ = self.work_image(key)
        image.thumbnail((side, side))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=82)
        self.storage.put(name, buffer.getvalue(), "image/jpeg")
        return buffer.getvalue()

    def add_archive(
        self,
        fileobj,
        archive_name: str,
        licence: str,
        note: str = "",
        batch: str = "",
        on_progress: Callable[[int, int, dict], None] | None = None,
    ) -> list[dict]:
        """Все картинки из ZIP-архива; право и пометка — на весь архив.

        Возвращает итог по каждому файлу, как пакетная загрузка: принят, дубль
        или отклонён с причиной. Служебное содержимое (папки, __MACOSX,
        скрытые файлы) пропускается молча, не-картинки — с причиной.

        `on_progress(сделано, всего, результат)` — вызывается после каждого
        файла, если передан: для фонового разбора большого архива
        (annotation/archive_ingest.py), где сам обработчик запроса этого не
        ждёт и ходу неоткуда взяться без этого колбэка.
        """
        check_licence(licence, note)
        try:
            archive = zipfile.ZipFile(fileobj)
        except zipfile.BadZipFile as error:
            raise DatasetError("Файл не является ZIP-архивом или повреждён") from error

        with archive:
            members = [
                info
                for info in archive.infolist()
                if not info.is_dir()
                and not info.filename.startswith("__MACOSX/")
                and not Path(info.filename).name.startswith(".")
            ]
            if len(members) > ARCHIVE_MAX_FILES:
                raise DatasetError(f"В архиве больше {ARCHIVE_MAX_FILES} файлов — разделите его на части")
            if sum(info.file_size for info in members) > ARCHIVE_MAX_TOTAL_BYTES:
                raise DatasetError("Распакованный архив больше 8 ГБ — разделите его на части")

            results = []
            total = len(members)
            for index, info in enumerate(members, start=1):
                name = f"{archive_name}/{_member_name(info)}"
                if not info.filename.lower().endswith(ARCHIVE_IMAGE_SUFFIXES):
                    results.append({"name": name, "status": "отклонён", "reason": "не картинка"})
                elif info.file_size > MAX_BYTES:
                    results.append(
                        {
                            "name": name,
                            "status": "отклонён",
                            "reason": f"больше {MAX_BYTES // (1024 * 1024)} МБ",
                        }
                    )
                else:
                    try:
                        with archive.open(info) as member:
                            data = member.read(MAX_BYTES + 1)
                        added = self.add(data, name, licence, note, batch)
                        status = "дубль" if added.duplicate else "принят"
                        results.append({"name": name, "key": added.key, "status": status})
                    except (DatasetError, zipfile.BadZipFile, OSError) as error:
                        results.append({"name": name, "status": "отклонён", "reason": str(error)})
                if on_progress is not None:
                    on_progress(index, total, results[-1])
            return results

    # ---- корзина -----------------------------------------------------------
    #
    # Фото «логотипа нет» сами по себе не мусор: в выгрузке они идут фоном и
    # учат детектор не срабатывать на пустом месте. Поэтому удаление в два
    # шага: в корзину — только то, что оператор уже подтвердил как «логотипа
    # нет»; навсегда — отдельным действием, с удалением файлов.

    def live(self) -> dict[str, dict]:
        """Картинки набора без тех, что в корзине: по ним считается всё."""
        return {key: source for key, source in self.sources.items() if not source.get("в_корзине")}

    def trash(self, keys: list[str], any_status: bool = False) -> tuple[list[str], list[dict]]:
        """В корзину. Массово — только подтверждённые «логотипа нет» (защита от ошибки
        в сетке); any_status — любой кадр, по одному из разметки: загружен по ошибке."""
        done, skipped = [], []
        for key in dict.fromkeys(keys):
            source = self.sources.get(key)
            record = self.annotations.get(key)
            if source is None:
                skipped.append({"key": key, "reason": "не найдена"})
            elif source.get("в_корзине"):
                skipped.append({"key": key, "reason": "уже в корзине"})
            elif not any_status and (record is None or record.status != "rejected"):
                skipped.append({"key": key, "reason": "в корзину — только подтверждённые «логотипа нет»"})
            else:
                source["в_корзине"] = datetime.now(UTC).isoformat(timespec="seconds")
                done.append(key)
        if done:
            self._save_image(*done)
        return done, skipped

    def trash_test_images(self) -> list[str]:
        """Все картинки «только для проверки» — в корзину, независимо от разметки.

        Обычная корзина принимает только кадры «логотипа нет»; тестовые
        убираются целиком, это не данные набора. Из корзины их можно вернуть или
        удалить навсегда.
        """
        now = datetime.now(UTC).isoformat(timespec="seconds")
        keys = [
            key for key, source in self.live().items() if LICENCES.get(source["право"], {}).get("проверка")
        ]
        for key in keys:
            self.sources[key]["в_корзине"] = now
        if keys:
            self._save_image(*keys)
        return keys

    def restore(self, keys: list[str]) -> list[str]:
        done = [key for key in dict.fromkeys(keys) if self.sources.get(key, {}).pop("в_корзине", None)]
        if done:
            self._save_image(*done)
        return done

    def purge(self, keys: list[str] | None = None) -> list[str]:
        """Удалить навсегда: файл, миниатюры, разметку. Только из корзины."""
        trashed = [key for key, source in self.sources.items() if source.get("в_корзине")]
        targets = trashed if keys is None else [key for key in dict.fromkeys(keys) if key in trashed]
        now = datetime.now(UTC).isoformat(timespec="seconds")
        for key in targets:
            source = self.sources.pop(key)
            self.storage.delete(self._original_name(source))
            if source.get("рабочая"):
                self.storage.delete(source["рабочая"])
            self.storage.delete(f"thumbs/{key}_{THUMB_SIDE}.jpg")
            if LICENCES.get(source["право"], {}).get("проверка"):
                # Тестовую картинку можно загрузить снова — запрет на повторную
                # загрузку нужен только для удалённых данных набора.
                continue
            self.deleted[key] = {
                "имя": source["имя"],
                "право": source["право"],
                "партия": source.get("партия", ""),
                "sha256": source["sha256"],
                "загружено": source["загружено"],
                "удалено": now,
            }
        if targets:
            self.annotations.remove(targets)
            with self.engine.begin() as connection:
                connection.execute(delete(db.images).where(db.images.c.key.in_(targets)))
                connection.execute(delete(db.autosort).where(db.autosort.c.key.in_(targets)))
                for key in targets:
                    if key not in self.deleted:
                        continue  # тестовая картинка — следа об удалении не оставляем
                    connection.execute(
                        insert(db.deleted_images).values(**db.trace_to_deleted(key, self.deleted[key]))
                    )
        return targets

    # ---- доступ ------------------------------------------------------------

    def autosort_store(self) -> db.DbAutoSortStore:
        """Итоги первого этапа — автоматической сортировки (annotation/autosort.py)."""
        return db.DbAutoSortStore(self.engine)

    def autosort(self) -> dict[str, dict]:
        return self.autosort_store().images

    def listing(self) -> list[dict]:
        sorted_images = self.autosort()
        items = []
        for key, source in sorted(self.sources.items(), key=lambda item: item[1]["загружено"]):
            record = self.annotations.get(key)
            auto = sorted_images.get(key)
            items.append(
                {
                    "key": key,
                    "brand": "",
                    "name": source["имя"],
                    "status": record.status if record else "pending",
                    "box_count": len(record.boxes) if record else 0,
                    "licence": source["право"],
                    "split": source["выборка"],
                    "batch": source.get("партия", ""),
                    "trashed": bool(source.get("в_корзине")),
                    # None — ещё не рассортировано (или сортировка не справилась с файлом).
                    "auto_logo": auto.get("логотип") if auto else None,
                    "auto_score": auto.get("оценка") if auto else None,
                }
            )
        return items

    def sorting_stats(self) -> dict:
        """Итог первого этапа и его сверка с решениями оператора.

        Сверка — единственный замер качества сортировки: порог для решения по
        целому фото не измерялся, и пока оператор не разметил часть фото, о
        точности сортировки ничего не известно.
        """
        sorted_images = self.autosort()
        counts = {"с_логотипом": 0, "без_логотипа": 0, "не_рассортировано": 0, "сбой": 0}
        agreement = {"оба_да": 0, "оба_нет": 0, "лишнее_в_группе": 0, "пропущено": 0}
        for key in self.live():
            auto = sorted_images.get(key)
            if auto is None:
                counts["не_рассортировано"] += 1
                continue
            verdict = auto.get("логотип")
            if verdict is None:
                counts["сбой"] += 1
                continue
            counts["с_логотипом" if verdict else "без_логотипа"] += 1
            record = self.annotations.get(key)
            if record is None or record.status == "pending":
                continue
            actual = record.status == "annotated"
            if verdict and actual:
                agreement["оба_да"] += 1
            elif not verdict and not actual:
                agreement["оба_нет"] += 1
            elif verdict:
                agreement["лишнее_в_группе"] += 1
            else:
                agreement["пропущено"] += 1
        checked = sum(agreement.values())
        with_logo_checked = agreement["оба_да"] + agreement["пропущено"]
        return {
            **counts,
            "сверка": agreement,
            "проверено_оператором": checked,
            "доля_верных": round((agreement["оба_да"] + agreement["оба_нет"]) / checked, 3)
            if checked
            else None,
            # Главное для сортировки: какую долю фото с логотипом она не упустила.
            "полнота": round(agreement["оба_да"] / with_logo_checked, 3) if with_logo_checked else None,
        }

    # ---- цели и прогресс ---------------------------------------------------

    def goals(self) -> dict:
        return {**DEFAULT_GOALS, **(db.read_setting(self.engine, "цели") or {})}

    def set_goals(self, images: int, boxes: int) -> dict:
        if images <= 0 or boxes <= 0:
            raise DatasetError("Цели должны быть положительными")
        goals = {**self.goals(), "изображений": images, "рамок": boxes}
        db.write_setting(self.engine, "цели", {"изображений": images, "рамок": boxes})
        return goals

    def stats(self) -> dict:
        statuses = {"pending": 0, "annotated": 0, "rejected": 0}
        heights: list[float] = []
        brands: set[str] = set()
        boxes_total = 0
        by_licence: dict[str, dict] = {
            key: {
                "название": value["название"],
                "поставка": value["поставка"],
                "картинок": 0,
                "размечено": 0,
                "рамок": 0,
            }
            for key, value in LICENCES.items()
        }
        split = {"обучение": {"картинок": 0, "рамок": 0}, "отложенная": {"картинок": 0, "рамок": 0}}
        deliverable = {"картинок": 0, "рамок": 0}

        live = self.live()
        for key, source in live.items():
            record = self.annotations.get(key)
            status = record.status if record else "pending"
            statuses[status] += 1
            # Право, которого нет в нынешнем перечне (перечень правили после
            # загрузки), не должно ронять сводку — показываем его как есть.
            row = by_licence.setdefault(
                source["право"],
                {
                    "название": source["право"],
                    "поставка": False,
                    "картинок": 0,
                    "размечено": 0,
                    "рамок": 0,
                },
            )
            row["картинок"] += 1
            split[source["выборка"]]["картинок"] += 1
            if status != "annotated" or record is None:
                continue
            count = len(record.boxes)
            boxes_total += count
            row["размечено"] += 1
            row["рамок"] += count
            split[source["выборка"]]["рамок"] += count
            if LICENCES.get(source["право"], {}).get("поставка"):
                deliverable["картинок"] += 1
                deliverable["рамок"] += count
            for box in record.boxes:
                # Размер — по описанной прямой рамке: её и видит детектор.
                heights.append(box.envelope(record.width, record.height)[3] / record.height)
                if box.class_name and box.class_name != GENERIC_CLASS:
                    brands.add(box.class_name)

        shares = []
        for low, high, _ in HEIGHT_BINS:
            n = sum(1 for h in heights if low <= h < high)
            shares.append(round(n / len(heights), 3) if heights else 0.0)

        goals = self.goals()
        return {
            "картинок": len(live),
            "в_корзине": len(self.sources) - len(live),
            "по_статусу": statuses,
            "рамок": boxes_total,
            "брендов": sorted(brands),
            "цели": {
                "изображений": goals["изображений"],
                "рамок": goals["рамок"],
                "_о_целях": goals.get("_о_целях", ""),
            },
            "для_поставки": deliverable,
            "по_праву": by_licence,
            "по_выборке": split,
            "размеры": {
                "ступени": [label for _, _, label in HEIGHT_BINS],
                "доли": shares,
                "медиана": round(statistics.median(heights), 4) if heights else None,
                "эталон": REFERENCE,
            },
            "автоматика": self.automation(),
            "сортировка": self.sorting_stats(),
        }

    def brand_names(self) -> list[dict]:
        """Названия в разметке: сколько рамок и кадров у каждого. Подпись «логотип» —
        не название, её нет в списке."""
        boxes: dict[str, int] = {}
        frames: dict[str, int] = {}
        for key in self.live():
            record = self.annotations.get(key)
            if record is None or record.status != "annotated":
                continue
            names = [box.class_name for box in record.boxes if box.class_name != GENERIC_CLASS]
            for name in names:
                boxes[name] = boxes.get(name, 0) + 1
            for name in set(names):
                frames[name] = frames.get(name, 0) + 1
        return [
            {"название": name, "рамок": boxes[name], "кадров": frames[name]}
            for name in sorted(boxes, key=lambda n: (-boxes[n], n.lower()))
        ]

    def rename_brand(self, old: str, new: str) -> dict:
        """Переименовать название во всех кадрах.

        Если новое название уже есть — это слияние: похожие логотипы, подписанные
        по-разному, сводятся под одно имя. «Логотип» переименовывать нельзя: это
        все неподписанные рамки разом, а не один бренд. Отдельную рамку от общего
        названия «открепляют» правкой названия в ней самой — на холсте.
        """
        old, new = old.strip(), new.strip()
        if not old or not new:
            raise DatasetError("Название не может быть пустым")
        if old == GENERIC_CLASS:
            raise DatasetError(f"«{GENERIC_CLASS}» — подпись всех неназванных рамок, её не переименовывают")
        changed_boxes = changed_frames = 0
        for key in self.live():
            record = self.annotations.get(key)
            if record is None or not any(box.class_name == old for box in record.boxes):
                continue
            boxes = [replace(box, class_name=new) if box.class_name == old else box for box in record.boxes]
            changed_boxes += sum(1 for box in record.boxes if box.class_name == old)
            changed_frames += 1
            self.annotations.put(key, record.width, record.height, record.status, boxes)
        if not changed_boxes:
            raise DatasetError(f"Названия «{old}» в разметке нет")
        return {"рамок": changed_boxes, "кадров": changed_frames, "было": old, "стало": new}

    def automation(self) -> dict:
        """Сколько ручного труда экономят подсказки конвейера.

        Рамка считается принятой без правки, если оператор оставил подсказку,
        сдвинув её не больше, чем допускает критерий верности (перекрытие ≥ 0,5).
        """
        suggested = confirmed = accepted = 0
        kinds = {"missed": 0, "spurious": 0, "imprecise": 0, "mislabelled": 0}
        for item in self.corrections.records:
            counts = item.get("counts", {})
            suggested += item.get("suggested", 0)
            confirmed += item.get("confirmed", 0)
            accepted += max(
                0, item.get("confirmed", 0) - counts.get("missed", 0) - counts.get("imprecise", 0)
            )
            for kind in kinds:
                kinds[kind] += counts.get(kind, 0)
        return {
            "кадров": len(self.corrections.records),
            "подсказано": suggested,
            "в_итоговой_разметке": confirmed,
            "принято_без_правки": accepted,
            # Доля итоговых рамок, которые оператору не пришлось рисовать или
            # поправлять, — прямая мера сэкономленного труда.
            "доля_без_правки": round(accepted / confirmed, 3) if confirmed else None,
            "по_роду": kinds,
        }


LEGACY_FILES = ("sources.json", "annotations.json", "autosort.json", "corrections.json", "goals.json")


def import_legacy_json(engine: Engine, root: Path) -> int:
    """Перенос описи из прежних JSON-файлов в базу — один раз.

    Срабатывает, только если база пуста, а в каталоге набора лежит
    sources.json. После переноса файлы переименовываются в *.imported: они
    остаются как резервная копия, но второй раз не переносятся. Возвращает
    число перенесённых картинок.
    """
    if not (root / "sources.json").exists():
        return 0
    with engine.connect() as connection:
        if connection.execute(select(func.count()).select_from(db.images)).scalar():
            return 0

    def read(name: str) -> dict:
        path = root / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    sources = read("sources.json")
    with engine.begin() as connection:
        _import_sources(connection, sources)
        marked = read("annotations.json").get("images", {})
        _import_marks(connection, marked, read("autosort.json").get("images", {}))
        _import_journal(connection, read("corrections.json"))
        goals = read("goals.json")
        if goals:
            value = {k: goals[k] for k in ("изображений", "рамок") if k in goals}
            db.upsert(connection, db.settings, {"name": "цели", "value": value}, ("name",))
    for name in LEGACY_FILES:
        path = root / name
        if path.exists():
            path.replace(path.with_name(name + ".imported"))
    return len(sources.get("images", {}))


def _import_sources(connection, sources: dict) -> None:
    for batch, entry in sources.get("партии", {}).items():
        connection.execute(insert(db.batches).values(**db.entry_to_batch(batch, entry)))
    for key, source in sources.get("images", {}).items():
        connection.execute(insert(db.images).values(**db.source_to_image(key, source)))
    for key, trace in sources.get("удалены", {}).items():
        connection.execute(insert(db.deleted_images).values(**db.trace_to_deleted(key, trace)))


def _import_marks(connection, marked: dict, sorted_images: dict) -> None:
    for key, record in marked.items():
        connection.execute(
            insert(db.annotation_rows).values(
                key=key,
                width=record["width"],
                height=record["height"],
                status=record["status"],
                boxes=record.get("boxes", []),
                updated_at=record.get("updated"),
                updated_by=None,
            )
        )
    for key, entry in sorted_images.items():
        connection.execute(
            insert(db.autosort).values(
                key=key,
                has_logo=entry.get("логотип"),
                score=entry.get("оценка"),
                areas=entry.get("области", []),
                sorted_at=entry.get("при"),
                error=entry.get("ошибка"),
            )
        )


def _import_journal(connection, journal: dict) -> None:
    for item in journal.get("records", []):
        connection.execute(
            insert(db.correction_records).values(
                key=item["key"],
                at=item["at"],
                width=item["width"],
                height=item["height"],
                suggested=item["suggested"],
                confirmed=item["confirmed"],
                counts=item.get("counts", {}),
                setup=item.get("setup", {}),
                discrepancies=item.get("discrepancies", []),
            )
        )
    for key, shown in journal.get("pending_suggestions", {}).items():
        connection.execute(
            insert(db.pending_suggestions).values(
                key=key, at=shown["at"], proposals=shown["proposals"], setup=shown.get("setup", {})
            )
        )


def build_coco(dataset: Dataset, deliverable_only: bool = True) -> dict:
    """Набор в формате COCO для обучения детектора первой ступени.

    Один класс — «логотип»: детектору первой ступени бренд не нужен. Бренд,
    если оператор его указал, сохраняется отдельным полем рамки, не категорией.

    Кадры с отметкой «логотипа нет» входят в выгрузку без рамок: для детектора
    это примеры фона, на которых он учится ничего не находить, а не брак.
    Неразмеченные — не входят: про них неизвестно, есть ли там логотипы.

    У каждой картинки — часть выборки (обучение / отложенная) и право: делить
    на части при обучении надо по этому полю, а не заново, иначе замер пойдёт по
    кадрам, на которых учились.
    """
    coco: dict = {
        "info": {
            "description": "Собственный набор для дообучения детектора логотипов",
            "только_для_поставки": deliverable_only,
            "выгружено": datetime.now(UTC).isoformat(timespec="seconds"),
        },
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": GENERIC_CLASS}],
    }
    image_id = annotation_id = 0
    for key, source in sorted(dataset.live().items()):
        record = dataset.annotations.get(key)
        if record is None or record.status == "pending":
            continue
        licence = LICENCES.get(source["право"], {})
        if licence.get("проверка"):
            continue  # картинки для проверки в обучение не идут ни при какой выгрузке
        if deliverable_only and not licence.get("поставка"):
            continue
        image_id += 1
        coco["images"].append(
            {
                "id": image_id,
                # Путь к оригиналу в хранилище. Координаты рамок — после
                # поворота по EXIF: загрузчику нужен ImageOps.exif_transpose.
                "file_name": Dataset._original_name(source),
                "width": record.width,
                "height": record.height,
                "split": "holdout" if source["выборка"] == "отложенная" else "train",
                "licence": source["право"],
                "original_name": source["имя"],
            }
        )
        for box in record.boxes:
            annotation_id += 1
            # bbox — прямая рамка, описанная вокруг повёрнутой: COCO и детекторы
            # понимают только прямые. Точная форма идёт рядом — углом и
            # многоугольником из четырёх углов в поле segmentation, которое
            # стандартные загрузчики COCO читают.
            x, y, w, h = box.envelope(record.width, record.height)
            item = {
                "id": annotation_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0,
            }
            if box.angle:
                rx, ry, rw, rh = box.bbox
                item["rotated_bbox"] = {
                    "cx": rx + rw / 2,
                    "cy": ry + rh / 2,
                    "w": rw,
                    "h": rh,
                    "angle": box.angle,
                }
                item["segmentation"] = [[round(v, 1) for corner in box.corners() for v in corner]]
                item["area"] = rw * rh
            if box.class_name and box.class_name != GENERIC_CLASS:
                item["brand"] = box.class_name
            coco["annotations"].append(item)
    return coco


__all__ = [
    "DATASET_DIR",
    "GENERIC_CLASS",
    "HEIGHT_BINS",
    "HOLDOUT_EVERY",
    "LICENCES",
    "REFERENCE",
    "Dataset",
    "DatasetError",
    "build_coco",
]
