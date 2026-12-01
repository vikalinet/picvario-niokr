"""Хранилище файлов собственного набора: локальный каталог или S3-совместимое.

Оригиналы фото весят по 2–30 МБ, и набор в тысячи фото не помещается на диск
небольшого сервера. Поэтому файлы хранятся отдельно от описи, а где именно —
выбирается переменными окружения, без правки кода: на машине разработчика
это каталог, при развёртывании — S3 (Beget S3, MinIO, Yandex Object Storage
или хранилище заказчика).

Раскладка одинакова в обоих вариантах:

    originals/<ключ>.<ext>   файл ровно как загружен, байт в байт — для
                             проверки происхождения и переобучения
    work/<ключ>.jpg          рабочая копия: поворот по EXIF применён, длинная
                             сторона не больше WORK_SIDE; по ней размечают и
                             её же видит конвейер
    thumbs/<ключ>_<px>.jpg   миниатюры для сетки просмотра

Переменные окружения:

    LOGO_STORAGE        local (по умолчанию) или s3
    LOGO_S3_BUCKET      корзина S3
    LOGO_S3_PREFIX      префикс ключей внутри корзины (необязательно)
    LOGO_S3_ENDPOINT    адрес S3-совместимого хранилища (для не-AWS)
    LOGO_S3_REGION      регион (необязательно)
    AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY — учётные данные, стандартные
                        переменные клиента boto3
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Protocol


class StorageError(OSError):
    """Файла нет или хранилище недоступно."""


def _check_name(name: str) -> str:
    """Имя внутри хранилища: относительный путь без выхода наверх."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise StorageError(f"Недопустимое имя в хранилище: {name!r}")
    return str(path)


class Storage(Protocol):
    def put(self, name: str, data: bytes, content_type: str = "application/octet-stream") -> None: ...
    def get(self, name: str) -> bytes: ...
    def exists(self, name: str) -> bool: ...
    def delete(self, name: str) -> None: ...
    def describe(self) -> str: ...


class LocalStorage:
    """Каталог на диске. Запись атомарная: оборванная запись не оставляет
    половину файла под настоящим именем."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, name: str) -> Path:
        return self.root / _check_name(name)

    def put(self, name: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        path = self._path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as handle:
            handle.write(data)
            temporary = Path(handle.name)
        temporary.replace(path)

    def get(self, name: str) -> bytes:
        try:
            return self._path(name).read_bytes()
        except FileNotFoundError as error:
            raise StorageError(f"Нет файла {name}") from error

    def exists(self, name: str) -> bool:
        return self._path(name).is_file()

    def delete(self, name: str) -> None:
        self._path(name).unlink(missing_ok=True)

    def describe(self) -> str:
        return f"каталог {self.root}"


class S3Storage:
    """S3-совместимое хранилище. Клиент boto3 подключается лениво: без S3
    сервис не тянет за собой его зависимость."""

    def __init__(
        self, bucket: str, prefix: str = "", endpoint: str | None = None, region: str | None = None
    ) -> None:
        import boto3

        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.client = boto3.client("s3", endpoint_url=endpoint or None, region_name=region or None)

    def _key(self, name: str) -> str:
        name = _check_name(name)
        return f"{self.prefix}/{name}" if self.prefix else name

    def put(self, name: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        self.client.put_object(Bucket=self.bucket, Key=self._key(name), Body=data, ContentType=content_type)

    def get(self, name: str) -> bytes:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self._key(name))
        except self.client.exceptions.NoSuchKey as error:
            raise StorageError(f"Нет файла {name}") from error
        return response["Body"].read()

    def exists(self, name: str) -> bool:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(name))
        except ClientError as error:
            # «Нет такого файла» — это ответ; всё прочее (нет доступа, нет
            # корзины) — неисправность, и молча считать файл удалённым нельзя.
            if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise StorageError(f"S3: {error}") from error
        except BotoCoreError as error:
            raise StorageError(f"S3 недоступно: {error}") from error
        return True

    def delete(self, name: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self._key(name))

    def describe(self) -> str:
        return f"S3 {self.bucket}/{self.prefix}" if self.prefix else f"S3 {self.bucket}"


def make_storage(local_root: Path) -> Storage:
    """Хранилище по переменным окружения; по умолчанию — каталог local_root."""
    kind = os.environ.get("LOGO_STORAGE", "local").strip().lower()
    if kind == "local":
        return LocalStorage(local_root)
    if kind == "s3":
        bucket = os.environ.get("LOGO_S3_BUCKET", "").strip()
        if not bucket:
            raise StorageError("LOGO_STORAGE=s3, но не задан LOGO_S3_BUCKET")
        return S3Storage(
            bucket,
            prefix=os.environ.get("LOGO_S3_PREFIX", ""),
            endpoint=os.environ.get("LOGO_S3_ENDPOINT"),
            region=os.environ.get("LOGO_S3_REGION"),
        )
    raise StorageError(f"Неизвестный LOGO_STORAGE={kind!r}: ожидается local или s3")
