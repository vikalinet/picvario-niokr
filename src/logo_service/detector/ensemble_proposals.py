"""Объединение двух и более детекторов первой ступени.

Зачем: прежние измерения показали, что детекторы дополняют
друг друга — дообученный сильнее на мелких логотипах, OWL-ViT на крупных
незнакомых. Объединение предложений берёт лучшее от каждого.

Способы слияния (источники — прежние заметки, раздел 13):

- **nms** — сложить предложения и убрать дубли по перекрытию, оставляя самое
  уверенное. По ProbEn (Chen и др., ECCV 2022) этот простой вариант «работает
  удивительно хорошо» — нужен как базовый.
- **soft_nms** — Bodla и др., ICCV 2017: перекрывающиеся рамки не удаляются, а
  понижаются в оценке (гауссово затухание, σ = 0,5).
- **wbf** — Solovyev и др., Image and Vision Computing 2021: рамки одного
  кластера (перекрытие > 0,55) усредняются с весами-уверенностями; уверенность
  кластера — средняя, умноженная на min(T, N)/N (штраф за рамку, найденную
  не всеми детекторами).
- **proben** — Chen и др., ECCV 2022: уверенность кластера — по правилу Байеса
  при условной независимости детекторов: шансы перемножаются и делятся на
  априорные шансы; рамка, найденная одним детектором, сохраняет его оценку
  (маргинализация отсутствующего). Рамка — среднее с весами-уверенностями.

**Калибровка обязательна.** Уверенности детекторов в разных шкалах: у OWL-ViT —
сходство с запросом «a logo» (обычно 0,05–0,3), у Faster R-CNN — вероятность
класса. Перед слиянием каждая переводится в вероятность «здесь логотип»
логистической функцией p = σ(a·s + b), параметры которой подобраны на
изображениях, не входящих в замер (два JSON с a, b, prior).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from PIL import Image

from logo_service.detector.owlvit_proposals import Proposal, iou

FUSIONS = ("nms", "soft_nms", "wbf", "proben")
CLUSTER_IOU = 0.55
SOFT_NMS_SIGMA = 0.5


@dataclass
class Calibration:
    """p = σ(a·s + b); prior — доля предложений, накрывших логотип (для ProbEn)."""

    a: float = 1.0
    b: float = 0.0
    prior: float = 0.5

    def __call__(self, score: float) -> float:
        return 1.0 / (1.0 + math.exp(-(self.a * score + self.b)))


def _clip(p: float) -> float:
    return min(max(p, 1e-6), 1 - 1e-6)


def _weighted_box(members: list[tuple[int, Proposal, float]]) -> tuple[int, int, int, int]:
    total = sum(p for _, _, p in members) or 1.0
    corners = [0.0, 0.0, 0.0, 0.0]
    for _, proposal, p in members:
        x, y, w, h = proposal.bbox
        for i, value in enumerate((x, y, x + w, y + h)):
            corners[i] += value * p / total
    x0, y0, x1, y1 = corners
    return (round(x0), round(y0), max(1, round(x1 - x0)), max(1, round(y1 - y0)))


def _clusters(pooled: list[tuple[int, Proposal, float]]) -> list[list[tuple[int, Proposal, float]]]:
    """Кластеры по WBF: по убыванию уверенности, сравнение с текущей слитой рамкой."""
    clusters: list[list[tuple[int, Proposal, float]]] = []
    fused: list[tuple[int, int, int, int]] = []
    for item in sorted(pooled, key=lambda entry: entry[2], reverse=True):
        best, best_iou = -1, CLUSTER_IOU
        for index, box in enumerate(fused):
            overlap = iou(item[1].bbox, box)
            if overlap > best_iou:
                best, best_iou = index, overlap
        if best < 0:
            clusters.append([item])
            fused.append(item[1].bbox)
        else:
            clusters[best].append(item)
            fused[best] = _weighted_box(clusters[best])
    return clusters


def fuse(groups: list[list[Proposal]], calibrations: list[Calibration], method: str) -> list[Proposal]:
    """Слить предложения нескольких детекторов; уверенность результата — вероятность."""
    if method not in FUSIONS:
        raise ValueError(f"Неизвестный способ слияния «{method}»: {', '.join(FUSIONS)}")
    pooled = [
        (detector, proposal, calibration(proposal.objectness))
        for detector, (proposals, calibration) in enumerate(zip(groups, calibrations, strict=True))
        for proposal in proposals
    ]
    if method == "nms":
        kept: list[Proposal] = []
        for _, proposal, p in sorted(pooled, key=lambda entry: entry[2], reverse=True):
            if all(iou(proposal.bbox, other.bbox) <= CLUSTER_IOU for other in kept):
                kept.append(Proposal(proposal.bbox, p))
        return kept
    if method == "soft_nms":
        remaining = [Proposal(proposal.bbox, p) for _, proposal, p in pooled]
        result: list[Proposal] = []
        while remaining:
            top = max(remaining, key=lambda proposal: proposal.objectness)
            remaining.remove(top)
            result.append(top)
            remaining = [
                Proposal(
                    other.bbox,
                    other.objectness * math.exp(-(iou(top.bbox, other.bbox) ** 2) / SOFT_NMS_SIGMA),
                )
                for other in remaining
            ]
        return sorted(result, key=lambda proposal: proposal.objectness, reverse=True)

    detectors = len(groups)
    fused_list: list[Proposal] = []
    for members in _clusters(pooled):
        box = _weighted_box(members)
        if method == "wbf":
            score = sum(p for _, _, p in members) / len(members) * min(len(members), detectors) / detectors
        else:
            best: dict[int, float] = {}
            for detector, _, p in members:
                best[detector] = max(best.get(detector, 0.0), p)
            prior = _clip(sum(calibrations[d].prior for d in best) / len(best))
            log_odds = sum(math.log(_clip(p) / (1 - _clip(p))) for p in best.values())
            log_odds -= (len(best) - 1) * math.log(prior / (1 - prior))
            score = 1.0 / (1.0 + math.exp(-log_odds))
        fused_list.append(Proposal(box, score))
    return sorted(fused_list, key=lambda proposal: proposal.objectness, reverse=True)


class EnsembleProposer:
    """Первая ступень из нескольких детекторов; интерфейс — как у одиночного."""

    def __init__(
        self, proposers: list, calibrations: list[Calibration], method: str, per_detector_k: int = 10
    ):
        self.proposers = proposers
        self.calibrations = calibrations
        self.method = method
        self.per_detector_k = per_detector_k
        self.device = proposers[0].device

    def propose(
        self, image: Image.Image, top_k: int = 12, max_area_fraction: float | None = None, **_ignored
    ) -> list[Proposal]:
        groups = [
            proposer.propose(image, top_k=self.per_detector_k, max_area_fraction=max_area_fraction)
            for proposer in self.proposers
        ]
        return fuse(groups, self.calibrations, self.method)[:top_k]


__all__ = ["CLUSTER_IOU", "FUSIONS", "Calibration", "EnsembleProposer", "fuse"]
