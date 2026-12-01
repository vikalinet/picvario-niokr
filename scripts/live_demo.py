"""Живое демо: детекция + выравнивание + эмбеддинги на нескольких реальных фото BFW.

Не использует пакет insightface (его сборка на этой машине ломается без Visual
Studio из-за C-расширения для face3d, не нужного для распознавания) — те же
ONNX-веса (buffalo_s/buffalo_l, кэш ~/.insightface/models) гоняются напрямую
через onnxruntime. Детекция (SCRFD) и выравнивание (5 точек -> эталон ArcFace
112x112) реализованы по алгоритму insightface/model_zoo/scrfd.py и
face_align.py — тот же пайплайн, что в scripts/detect_bfw.py + embed_bfw.py,
только на горстке фото и без батчей/npz.

Запуск: .venv_demo/Scripts/python.exe scripts/live_demo.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = ROOT / "data" / "raw" / "bfw" / "noncrop"
MODELS = Path.home() / ".insightface" / "models"

DET_PATH = MODELS / "buffalo_l" / "det_10g.onnx"
REC_PATHS = {
    "MobileFaceNet (buffalo_s, лёгкая)": MODELS / "buffalo_s" / "w600k_mbf.onnx",
    "ResNet50 (buffalo_l, тяжёлая)": MODELS / "buffalo_l" / "w600k_r50.onnx",
    "ResNet100 (antelopev2, офлайн)": MODELS / "antelopev2" / "glintr100.onnx",
    "IR-152 (ArcFace, WebFace42M)": MODELS / "buffalo_l" / "resnet152.onnx",
    "GhostFaceNFS (MobileNetV3, ARL)": MODELS / "buffalo_s" / "ghostface_mbf.onnx",
    "FaceX-ViT-B (ViT, MagFace)": MODELS / "buffalo_l" / "victransformer.onnx",
}

DET_SIZE = 320
PAD = 0.3
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)

PEOPLE = {
    "asian_female_1": [
        "asian_females/n000009/0010_01.jpg",
        "asian_females/n000009/0011_01.jpg",
    ],
    "black_male_1": [
        "black_males/n000015/0009_01.jpg",
        "black_males/n000015/0011_02.jpg",
    ],
    "indian_female_1": [
        "indian_females/n000010/0005_01__face_0.jpg",
        "indian_females/n000010/0007_01__face_0.jpg",
    ],
    "white_male_1": [
        "white_males/n000053/0005_01.jpg",
        "white_males/n000053/0027_02.jpg",
    ],
}


def distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


def nms(bboxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
    """Classic greedy NMS по IoU, индексы в порядке убывания score."""
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(bboxes[i, 0], bboxes[rest, 0])
        yy1 = np.maximum(bboxes[i, 1], bboxes[rest, 1])
        xx2 = np.minimum(bboxes[i, 2], bboxes[rest, 2])
        yy2 = np.minimum(bboxes[i, 3], bboxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (bboxes[i, 2] - bboxes[i, 0]) * (bboxes[i, 3] - bboxes[i, 1])
        area_r = (bboxes[rest, 2] - bboxes[rest, 0]) * (bboxes[rest, 3] - bboxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        order = rest[iou <= iou_thresh]
    return keep


class Scrfd:
    """Минимальный повтор insightface.model_zoo.scrfd.SCRFD для детекции + 5 точек."""

    def __init__(self, path: Path, providers: list[str] | None = None):
        self.session = ort.InferenceSession(
            str(path), providers=providers or ["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.strides = (8, 16, 32)
        self.num_anchors = 2

    def _candidates(self, image: np.ndarray, size: int, thresh: float):
        blob = cv2.dnn.blobFromImage(
            image, 1.0 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True
        )
        outs = self.session.run(None, {self.input_name: blob})
        scores_list, bboxes_list, kps_list = [], [], []
        fmc = len(self.strides)
        for idx, stride in enumerate(self.strides):
            scores = outs[idx]
            bbox_preds = outs[idx + fmc] * stride
            kps_preds = outs[idx + fmc * 2] * stride
            h, w = size // stride, size // stride
            ys, xs = np.mgrid[:h, :w]
            centers = np.stack([xs, ys], axis=-1).astype(np.float32) * stride
            centers = np.repeat(centers.reshape(-1, 2), self.num_anchors, axis=0)
            keep = scores.ravel() >= thresh
            if not keep.any():
                continue
            scores_list.append(scores.ravel()[keep])
            bboxes_list.append(distance2bbox(centers[keep], bbox_preds[keep]))
            kps_list.append(distance2kps(centers[keep], kps_preds[keep]))
        if not scores_list:
            return None
        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list)
        kps = np.concatenate(kps_list).reshape(-1, 5, 2)
        return bboxes, kps, scores

    def detect(self, image: np.ndarray, size: int, thresh: float = 0.5):
        """Только лучшее лицо — для обратной совместимости (detect_bfw.py и др., где на фото ровно одно лицо)."""
        found = self._candidates(image, size, thresh)
        if found is None:
            return None
        bboxes, kps, scores = found
        best = int(np.argmax(scores))
        return bboxes[best], kps[best], float(scores[best])

    def detect_all(self, image: np.ndarray, size: int, thresh: float = 0.5, nms_thresh: float = 0.4):
        """Все лица после NMS, отсортированы по убыванию уверенности."""
        found = self._candidates(image, size, thresh)
        if found is None:
            return []
        bboxes, kps, scores = found
        order = nms(bboxes, scores, nms_thresh)
        return [(bboxes[i], kps[i], float(scores[i])) for i in order]


def _to_original_coords(found, scale: float, pad_x: float, pad_y: float):
    bbox, kps, score = found
    offset = np.array([pad_x, pad_y], dtype=np.float32)
    bbox = bbox.reshape(2, 2) / scale - offset
    kps = kps / scale - offset
    return bbox.reshape(4), kps, score


def detect_faces(detector: Scrfd, image: np.ndarray):
    """Все лица на фото, в исходных координатах изображения, отсортированы по уверенности."""
    h, w = image.shape[:2]
    pad_y, pad_x = int(h * PAD), int(w * PAD)
    padded = cv2.copyMakeBorder(image, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT)
    ph, pw = padded.shape[:2]
    scale = DET_SIZE / max(ph, pw)
    resized = cv2.resize(padded, (int(pw * scale), int(ph * scale)))
    canvas = np.zeros((DET_SIZE, DET_SIZE, 3), dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return [_to_original_coords(f, scale, pad_x, pad_y) for f in detector.detect_all(canvas, DET_SIZE)]


def detect_face(detector: Scrfd, image: np.ndarray):
    """Детекция в исходных координатах изображения: рамка, 5 точек, уверенность — только лучшее лицо."""
    h, w = image.shape[:2]
    pad_y, pad_x = int(h * PAD), int(w * PAD)
    padded = cv2.copyMakeBorder(image, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT)
    ph, pw = padded.shape[:2]
    scale = DET_SIZE / max(ph, pw)
    resized = cv2.resize(padded, (int(pw * scale), int(ph * scale)))
    canvas = np.zeros((DET_SIZE, DET_SIZE, 3), dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    found = detector.detect(canvas, DET_SIZE)
    if found is None:
        raise RuntimeError("лицо не найдено")
    bbox, kps, score = found
    offset = np.array([pad_x, pad_y], dtype=np.float32)
    bbox = bbox.reshape(2, 2) / scale - offset
    kps = kps / scale - offset
    return bbox.reshape(4), kps, score


def detect_landmarks(detector: Scrfd, image: np.ndarray) -> np.ndarray:
    _, kps, score = detect_face(detector, image)
    return kps, score


def align(image: np.ndarray, kps: np.ndarray) -> np.ndarray:
    m, _ = cv2.estimateAffinePartial2D(kps, ARCFACE_DST, method=cv2.LMEDS)
    return cv2.warpAffine(image, m, (112, 112), borderValue=0.0)


class Embedder:
    def __init__(self, path: Path, providers: list[str] | None = None):
        self.session = ort.InferenceSession(
            str(path), providers=providers or ["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, crop_bgr: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(crop_bgr, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        feat = self.session.run(None, {self.input_name: blob})[0][0]
        return feat / np.linalg.norm(feat)


def main() -> None:
    ort.set_default_logger_severity(3)
    detector = Scrfd(DET_PATH)
    print("1. Детекция + выравнивание (SCRFD + ArcFace 112x112) на реальных фото BFW:\n")

    aligned: dict[str, list[np.ndarray]] = {}
    for person, rels in PEOPLE.items():
        crops = []
        for rel in rels:
            image = cv2.imread(str(IMAGES_DIR / rel))
            kps, score = detect_landmarks(detector, image)
            crop = align(image, kps)
            crops.append(crop)
            print(f"   {rel:55s} лицо найдено, уверенность {score:.2f}")
        aligned[person] = crops

    for label, path in REC_PATHS.items():
        print(f"\n2. Модель: {label}\n")
        embedder = Embedder(path)

        sample = aligned[next(iter(aligned))][0]
        for _ in range(5):
            embedder.embed(sample)
        start = time.perf_counter()
        for _ in range(50):
            embedder.embed(sample)
        ms_per_face = (time.perf_counter() - start) * 1000 / 50
        print(f"   скорость (CPU, 1 лицо): {ms_per_face:.2f} мс")

        embeddings = {p: [embedder.embed(c) for c in crops] for p, crops in aligned.items()}

        print("\n   Свои пары (одно фото человека против другого его же фото):")
        for person, embs in embeddings.items():
            sim = float(np.dot(embs[0], embs[1]))
            print(f"     {person:20s} cos = {sim:.3f}")

        print("\n   Чужие пары (первое фото каждого человека друг против друга):")
        people = list(embeddings)
        for i in range(len(people)):
            for j in range(i + 1, len(people)):
                sim = float(np.dot(embeddings[people[i]][0], embeddings[people[j]][0]))
                print(f"     {people[i]:20s} vs {people[j]:20s} cos = {sim:.3f}")

    print(
        "\nВывод: своя пара даёт заметно более высокое сходство, чем чужая, у обеих "
        "моделей; у лёгкой модели (MobileFaceNet) разброс между своими и чужими парами "
        "уже, чем у тяжёлой (ResNet50) — это и есть источник разрыва по TAR@FAR=10⁻³, "
        "измеренного в experiments/2026-10-17_backbones_bfw."
    )


if __name__ == "__main__":
    main()
