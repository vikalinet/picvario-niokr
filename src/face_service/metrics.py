"""Метрики домена «лица»: верификация, идентификация, равномерность.

Все функции работают с массивами numpy и не зависят от InsightFace: замеры
считаются по готовым эмбеддингам, поэтому метрики можно проверять на
синтетических данных без GPU и без скачивания наборов.

Соглашения:
- эмбеддинги L2-нормированы, близость — косинус;
- подгруппа — (этничность, пол) из разметки набора, не оценка по ITA;
- разрыв подгрупп — max(TAR) − min(TAR) при общем пороге, в процентных пунктах.

    from face_service.metrics import tar_at_far, subgroup_gap
    tar = tar_at_far(genuine, impostor, far=1e-3)
"""

from __future__ import annotations

import numpy as np

FAR_PRIMARY = 1e-3
SUBGROUPS = (
    "asian_females",
    "asian_males",
    "black_females",
    "black_males",
    "indian_females",
    "indian_males",
    "white_females",
    "white_males",
)


def threshold_at_far(impostor: np.ndarray, far: float = FAR_PRIMARY) -> float:
    """Порог, при котором доля ложных совпадений не превышает far.

    Берётся верхний квантиль: порог округляется вверх, поэтому фактический FAR
    не больше заявленного. Пустой массив импосторов — ошибка, а не 0.
    """
    impostor = np.asarray(impostor, dtype=float)
    if impostor.size == 0:
        raise ValueError("нет импосторских пар: FAR не определён")
    return float(np.quantile(impostor, 1.0 - far, method="higher"))


def tar_at_far(genuine: np.ndarray, impostor: np.ndarray, far: float = FAR_PRIMARY) -> float:
    """TAR при фиксированном FAR: доля подлинных пар выше порога."""
    genuine = np.asarray(genuine, dtype=float)
    if genuine.size == 0:
        raise ValueError("нет подлинных пар: TAR не определён")
    threshold = threshold_at_far(impostor, far)
    return float((genuine >= threshold).mean())


def roc_point(genuine: np.ndarray, impostor: np.ndarray, threshold: float) -> dict:
    """TAR и фактический FAR при заданном пороге — для сверки с таблицей."""
    genuine = np.asarray(genuine, dtype=float)
    impostor = np.asarray(impostor, dtype=float)
    return {
        "threshold": round(float(threshold), 6),
        "tar": round(float((genuine >= threshold).mean()), 4) if genuine.size else None,
        "far": round(float((impostor >= threshold).mean()), 6) if impostor.size else None,
    }


def subgroup_gap(tar_by_subgroup: dict[str, float]) -> float:
    """Разрыв по подгруппам в процентных пунктах.

    Пустые подгруппы не участвуют: их нельзя считать нулём — это не измерение.
    Меньше двух непустых подгрупп — разрыв не определён (None).
    """
    values = [value for value in tar_by_subgroup.values() if value is not None]
    if len(values) < 2:
        return None
    return round((max(values) - min(values)) * 100.0, 2)


def tar_by_subgroup(
    genuine: np.ndarray,
    impostor: np.ndarray,
    subgroup: np.ndarray,
    far: float = FAR_PRIMARY,
    threshold: float | None = None,
) -> dict[str, float]:
    """TAR по подгруппам при общем пороге.

    Порог подбирается по всем импосторам сразу: иначе разрыв исчезает
    по построению, а не по качеству модели.
    """
    genuine = np.asarray(genuine, dtype=float)
    subgroup = np.asarray(subgroup)
    shared = threshold_at_far(impostor, far) if threshold is None else float(threshold)
    out: dict[str, float] = {}
    for name in sorted(set(subgroup.tolist())):
        mask = subgroup == name
        out[str(name)] = round(float((genuine[mask] >= shared).mean()), 4) if mask.any() else None
    return out


def recall_at_k(query: np.ndarray, gallery: np.ndarray, query_ids: np.ndarray, gallery_ids: np.ndarray, k: int = 5) -> float:
    """Recall@K для идентификации: верный человек есть среди k ближайших.

    query — (n, d), gallery — (m, d), оба нормированы. Считается блоками,
    чтобы 100 тыс. галерея не упиралась в память.
    """
    query = np.asarray(query, dtype=float)
    gallery = np.asarray(gallery, dtype=float)
    query_ids = np.asarray(query_ids)
    gallery_ids = np.asarray(gallery_ids)
    if query.shape[0] == 0 or gallery.shape[0] == 0:
        raise ValueError("пустой запрос или галерея")
    hits = 0
    for start in range(0, query.shape[0], 256):
        block = query[start : start + 256] @ gallery.T
        top = np.argsort(-block, axis=1)[:, :k]
        expected = query_ids[start : start + block.shape[0]]
        hits += int((gallery_ids[top] == expected[:, None]).any(axis=1).sum())
    return round(hits / query.shape[0], 4)


def open_set_rates(genuine: np.ndarray, impostor: np.ndarray, far: float = 0.01) -> dict:
    """Открытое множество: DIR при FPIR.

    DIR — доля «своих», принятых верно; FPIR — доля «чужих», принятых за своих.
    """
    threshold = threshold_at_far(impostor, far)
    return {
        "threshold": round(threshold, 6),
        "dir": round(float((np.asarray(genuine) >= threshold).mean()), 4),
        "fpir": round(float((np.asarray(impostor) >= threshold).mean()), 4),
        "target_fpir": far,
    }


def extended(genuine: np.ndarray, impostor: np.ndarray, subgroup: np.ndarray | None = None) -> dict:
    """Набор величин домена «лица» одним вызовом — то, что попадает в metrics.json."""
    result = {
        "TAR@FAR=1e-3": round(tar_at_far(genuine, impostor, 1e-3), 4),
        "TAR@FAR=1e-2": round(tar_at_far(genuine, impostor, 1e-2), 4),
        "TAR@FAR=1e-4": round(tar_at_far(genuine, impostor, 1e-4), 4),
        "genuine_pairs": int(np.asarray(genuine).size),
        "impostor_pairs": int(np.asarray(impostor).size),
    }
    if subgroup is not None:
        per_group = tar_by_subgroup(genuine, impostor, subgroup, 1e-3)
        result["TAR по подгруппам"] = per_group
        result["subgroup_gap_pp"] = subgroup_gap(per_group)
    return result
