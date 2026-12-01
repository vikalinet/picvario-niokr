"""Общее для замеров на BFW: пути, список изображений, загрузка моделей InsightFace."""

from __future__ import annotations

import glob
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BFW_DIR = ROOT / "data" / "raw" / "bfw"
if not BFW_DIR.exists():
    BFW_DIR = ROOT / "data" / "bfw"
IMAGES_DIR = BFW_DIR / "noncrop"
PAIRS_CSV = BFW_DIR / "bfw-datatable.csv"
WORK_DIR = ROOT / "work" / "bfw"

MODEL_PACKS = {
    "buffalo_s": "MobileFaceNet (w600k_mbf), WebFace600K",
    "buffalo_l": "ResNet50 (w600k_r50), WebFace600K",
    "antelopev2": "ResNet100 (glintr100), Glint360K",
}
DETECTOR_PACK = "buffalo_l"


def list_images() -> list[str]:
    """Относительные пути вида asian_females/n000009/0010_01.jpg — как в таблице пар."""
    paths = sorted(
        p.relative_to(IMAGES_DIR).as_posix() for p in IMAGES_DIR.rglob("*.jpg")
    )
    if not paths:
        raise SystemExit(f"Нет изображений в {IMAGES_DIR}")
    return paths


def pack_dir(pack: str) -> str:
    from insightface.utils import storage

    path = storage.ensure_available("models", pack, root="~/.insightface")
    nested = os.path.join(path, pack)
    if os.path.isdir(nested) and glob.glob(os.path.join(nested, "*.onnx")):
        return nested
    return path


def load_model(pack: str, taskname: str, providers: list[str]):
    from insightface.model_zoo import model_zoo

    for onnx_path in sorted(glob.glob(os.path.join(pack_dir(pack), "*.onnx"))):
        model = model_zoo.get_model(onnx_path, providers=providers)
        if model is not None and model.taskname == taskname:
            used = model.session.get_providers()
            print(f"{pack}/{os.path.basename(onnx_path)}: {used[0]}", flush=True)
            if "CUDAExecutionProvider" in providers and used[0] != "CUDAExecutionProvider":
                raise SystemExit("Модель не на видеокарте — остановка, чтобы не считать на CPU")
            return model, os.path.basename(onnx_path)
    raise SystemExit(f"В пакете {pack} нет модели {taskname}")


def providers(device: str) -> list[str]:
    if device == "cuda":
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        ort.set_default_logger_severity(3)
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]
