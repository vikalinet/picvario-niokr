"""Квантование моделей распознавания в int8 (статическое, формат QDQ) — для вопроса В3.

    python scripts/quantize_models.py [--packs buffalo_s buffalo_l] [--calib 256]

Для каждой модели два варианта: поканальные веса (щадящий, как обычно делают
на практике) и потензорные (грубее) — чтобы видеть, как разрыв между группами
меняется со степенью сжатия. Калибровка — по выровненным лицам BFW
(256 случайных снимков; к замеру это утечка пренебрежимая — калибруются только
диапазоны активаций, не веса).

QDQ-модель на CUDA выполняется с округлением как в int8 (квантование
моделируется), поэтому точность замера соответствует int8, а скорость — нет.
Результат: work/quant/<пакет>_int8_<pc|pt>.onnx.
"""

from __future__ import annotations

import argparse
import random
import shutil

import cv2
import numpy as np
from insightface.utils import face_align
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from bfw_common import IMAGES_DIR, WORK_DIR, pack_dir

REC_FILES = {"buffalo_s": "w600k_mbf.onnx", "buffalo_l": "w600k_r50.onnx", "antelopev2": "glintr100.onnx"}
OUT = WORK_DIR.parent / "quant"


class BfwCalibration(CalibrationDataReader):
    """Выровненные 112×112 лица в той же предобработке, что ArcFaceONNX.get_feat."""

    def __init__(self, input_name: str, landmarks: str, n: int, seed: int = 0):
        data = np.load(landmarks)
        idx = [i for i in range(len(data["paths"])) if data["ok"][i]]
        idx = random.Random(seed).sample(idx, min(n, len(idx)))
        crops = [face_align.norm_crop(cv2.imread(str(IMAGES_DIR / data["paths"][i])), data["kps"][i], 112)
                 for i in idx]
        self.blobs = [cv2.dnn.blobFromImages([c], 1.0 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
                      for c in crops]
        self.input_name = input_name
        self.pos = 0

    def get_next(self):
        if self.pos >= len(self.blobs):
            return None
        self.pos += 1
        return {self.input_name: self.blobs[self.pos - 1]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--packs", nargs="+", default=["buffalo_s", "buffalo_l"])
    p.add_argument("--calib", type=int, default=256)
    p.add_argument("--landmarks", default=str(WORK_DIR / "landmarks.npz"))
    args = p.parse_args()

    import onnx
    import onnx.version_converter

    OUT.mkdir(parents=True, exist_ok=True)
    for pack in args.packs:
        src = f"{pack_dir(pack)}/{REC_FILES[pack]}"
        model = onnx.load(src)
        if model.opset_import[0].version < 13:
            model = onnx.version_converter.convert_version(model, 13)
        up = OUT / f"{pack}_fp32_op13.onnx"
        onnx.save(model, str(up))
        pre = OUT / f"{pack}_fp32_pre.onnx"
        quant_pre_process(str(up), str(pre), skip_symbolic_shape=True)
        input_name = onnx.load(str(pre)).graph.input[0].name
        for tag, per_channel in (("pc", True), ("pt", False)):
            dst = OUT / f"{pack}_int8_{tag}.onnx"
            quantize_static(
                str(pre), str(dst),
                BfwCalibration(input_name, args.landmarks, args.calib),
                quant_format=QuantFormat.QDQ, per_channel=per_channel,
                activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
            )
            print(f"{dst.name}: {dst.stat().st_size / 1e6:.1f} МБ (исходная {(OUT / pre.name).stat().st_size / 1e6:.1f})",
                  flush=True)
    shutil.rmtree(OUT / "tmp", ignore_errors=True)


if __name__ == "__main__":
    main()
