"""Превью записи для истории: mp4, который умеет играть браузер.

Покадровый просмотр в истории — не выбор интерфейса, а следствие того, что
сам файл записи не хранится (video_history.py): остаются только превью
2,5 кадра в секунду, и плавным такой ряд быть не может. Здесь запись
перекодируется в компактный H.264 720p без звука — его и играет история тем
же проигрывателем, что и только что загруженную запись.

Кодирование необязательное: если ffmpeg нет или запись не читается, результат
остаётся с покадровым просмотром (encode_preview возвращает False), а разбор
не падает.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

# Дольше стороны 720p история не показывает (модальное окно), а каждый лишний
# пиксель — это мегабайты в томе галереи на каждую сохранённую проверку.
PREVIEW_MAX_SIDE = 1280
# CRF 26 при veryfast — заметно легче исходника, но текст и границы логотипов
# на кадре остаются различимыми.
PREVIEW_CRF = 26
PREVIEW_TIMEOUT_S = 900

# Уменьшить до 720p, сохранив пропорции, и добить стороны до чётных: libx264
# с yuv420p не принимает нечётные ширину/высоту (бывает у записей с телефона).
_SCALE = (
    f"scale=w='min({PREVIEW_MAX_SIDE},iw)':h='min({PREVIEW_MAX_SIDE},ih)'"
    ":force_original_aspect_ratio=decrease,"
    "scale=trunc(iw/2)*2:trunc(ih/2)*2"
)


def ffmpeg_executable() -> str | None:
    """Путь к ffmpeg: сначала встроенный в imageio-ffmpeg, затем системный.

    Встроенный нужен, чтобы превью работало и в slim-образе сервиса, и на
    машине разработчика без отдельно установленного ffmpeg.
    """
    try:
        import imageio_ffmpeg
    except ImportError:
        return shutil.which("ffmpeg")
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (OSError, RuntimeError):
        return shutil.which("ffmpeg")


def encode_preview(source: Path, destination: Path) -> bool:
    """Перекодировать запись в mp4 для показа в истории.

    `True` — файл создан и непустой. `False` — ffmpeg недоступен, запись не
    читается или кодирование не уложилось в таймаут: недописанный файл
    удаляется, чтобы история не пыталась отдать битое видео.
    """
    executable = ffmpeg_executable()
    if executable is None:
        return False
    command = [
        executable,
        # Служебный процесс без консоли: без -nostdin ffmpeg может ждать ввод
        # и зависнуть в фоновом потоке.
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        # Звук не нужен: в интерфейсе запись играет без него, а дорожка —
        # лишние мегабайты на каждую сохранённую проверку.
        "-an",
        "-vf",
        _SCALE,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(PREVIEW_CRF),
        "-pix_fmt",
        "yuv420p",
        # faststart: индекс в начале файла — браузер начинает играть, не
        # дожидаясь загрузки целиком.
        "-movflags",
        "+faststart",
        str(destination),
    ]
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(command, capture_output=True, timeout=PREVIEW_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired):
        destination.unlink(missing_ok=True)
        return False
    if result.returncode != 0:
        destination.unlink(missing_ok=True)
        return False
    try:
        return destination.stat().st_size > 0
    except OSError:
        return False


__all__ = ["PREVIEW_MAX_SIDE", "encode_preview", "ffmpeg_executable"]
