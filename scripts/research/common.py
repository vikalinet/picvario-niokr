"""Общие утилиты исследовательского контура: хэши, git-состояние, окружение.

Используются всеми скриптами в scripts/research/. Никаких зависимостей кроме
стандартной библиотеки: часть инструментов должна работать там, где нет torch.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHUNK = 1 << 20


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def tree_digest(root: Path, patterns: tuple[str, ...] = ("**/*",)) -> str:
    """Хэш дерева файлов: устойчив к порядку обхода, зависит от содержимого.

    Считается по паре «относительный путь + хэш файла», пропускаются служебные
    каталоги (__pycache__, .ipynb_checkpoints) и служебные файлы.
    """
    files: list[Path] = []
    for pattern in patterns:
        files.extend(p for p in root.glob(pattern) if p.is_file())
    unique = {p.resolve(): p for p in files}
    lines = []
    for path in sorted(unique, key=lambda p: str(p).lower()):
        if any(part in {"__pycache__", ".ipynb_checkpoints", ".git"} for part in path.parts):
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        lines.append(f"{path.relative_to(root).as_posix()}\t{sha256_file(path)}")
    return sha256_bytes("\n".join(lines).encode("utf-8"))


def file_manifest(root: Path, patterns: tuple[str, ...] = ("**/*",)) -> list[dict]:
    """Пофайловый манифест: относительный путь, размер, sha256."""
    files: list[Path] = []
    for pattern in patterns:
        files.extend(p for p in root.glob(pattern) if p.is_file())
    unique = {p.resolve(): p for p in files}
    out = []
    for path in sorted(unique, key=lambda p: str(p).lower()):
        if any(part in {"__pycache__", ".ipynb_checkpoints", ".git"} for part in path.parts):
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        out.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return out


def git_info(root: Path = ROOT) -> dict:
    """Коммит и состояние дерева — необязательные, но полезные поля."""
    info: dict = {"git_commit": None, "git_dirty": None, "git_branch": None}
    if shutil.which("git") is None:
        return info
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=20,
        )
        if commit.returncode != 0:
            return info
        info["git_commit"] = commit.stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, timeout=30,
        )
        info["git_dirty"] = bool(status.stdout.strip())
        branch = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=20,
        )
        info["git_branch"] = branch.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return info
    return info


def env_info() -> dict:
    """Сведения об окружении: то, что влияет на числа."""
    info: dict = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    for module in ("torch", "transformers", "numpy", "PIL"):
        try:
            mod = __import__(module)
            info[module] = getattr(mod, "__version__", None)
        except Exception:
            info[module] = None
    try:
        import torch

        info["torch_cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        info["torch_cuda"] = None
        info["gpu"] = None
    return info


def write_json(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))



