"""Реестр доменов НИОКР: логотипы и лица.

Методологический контур один, но предметные области различаются: у логотипов
основная величина — mAP@0.5 (детекция и few-shot по эталонам), у лиц —
TAR@FAR=10⁻³ и Recall@K (верификация и поиск по галерее) плюс равномерность
по подгруппам. Различаются наборы данных, метрики, лицензии и гипотезы.

Реестр — единственное место, где перечислены эти различия. Скрипты контура
(aggregate, check_constants, manifest, collect) спрашивают домен здесь, а не
проверяют «логотипы ли это» по имени папки.

    from common.domains import get, from_experiment
    domain = from_experiment("F01_target_tar", spec)
    domain.primary_metric  # 'TAR@FAR=1e-3'

Зависимостей нет: модуль читается и там, где не установлены torch/numpy.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Domain:
    """Описание предметной области в терминах контура."""

    id: str
    title: str
    prefix: str
    constants: str
    manifest_dir: str
    metrics_module: str
    primary_metric: str
    primary_source: str
    primary_func: str | None = None
    presets: str | None = None
    secondary_metrics: tuple[str, ...] = ()
    subgroups: tuple[str, ...] = ()
    protocol_version: str = "v1"

    @property
    def metrics_path(self) -> str:
        """Модуль метрик в dotted-нотации для импорта."""
        return self.metrics_module

    def experiment_id(self, number: int) -> str:
        return f"{self.prefix}{number:02d}"


DOMAINS: dict[str, Domain] = {
    "logos": Domain(
        id="logos",
        title="Логотипы",
        prefix="L",
        constants="config/constants.json",
        presets="config/presets.json",
        manifest_dir="data/manifests/logos",
        metrics_module="logo_service.metrics",
        primary_metric="mAP@0.5 (VOC)",
        primary_source="raw",
        primary_func="mean_ap",
        secondary_metrics=(
            "precision",
            "recall",
            "FPPI",
            "FPR (1 - precision)",
            "proposal_recall@0.5",
        ),
        protocol_version="v1",
    ),
    "faces": Domain(
        id="faces",
        title="Лица",
        prefix="F",
        constants="config/faces/constants.json",
        presets=None,
        manifest_dir="data/manifests/faces",
        metrics_module="face_service.metrics",
        primary_metric="TAR@FAR=1e-3",
        primary_source="metrics",
        secondary_metrics=(
            "Recall@1",
            "Recall@5",
            "DIR@FPIR=1%",
            "subgroup_gap_pp",
            "sec_per_image",
        ),
        subgroups=(
            "asian_females",
            "asian_males",
            "black_females",
            "black_males",
            "indian_females",
            "indian_males",
            "white_females",
            "white_males",
        ),
        protocol_version="v1",
    ),
}


def get(name: str) -> Domain:
    try:
        return DOMAINS[name]
    except KeyError:
        raise KeyError(f"Неизвестный домен {name!r}; известны: {sorted(DOMAINS)}") from None


def all_domains() -> list[Domain]:
    return [DOMAINS[name] for name in sorted(DOMAINS)]


def detect(experiment_dir: str | Path) -> Domain:
    """Домен по пути эксперимента: experiments/logos/... или experiments/faces/..."""
    parts = Path(experiment_dir).parts
    for part in reversed(parts):
        if part in DOMAINS:
            return DOMAINS[part]
    raise KeyError(f"Не удалось определить домен по пути {experiment_dir}")


def from_experiment(experiment_dir: str | Path, spec: dict | None = None) -> Domain:
    """Домен эксперимента: поле domain в experiment.json, иначе путь, иначе префикс ID."""
    spec = spec or {}
    name = spec.get("domain")
    if name in DOMAINS:
        return DOMAINS[name]
    try:
        return detect(experiment_dir)
    except KeyError:
        pass
    experiment_id = str(spec.get("id", ""))
    for domain in DOMAINS.values():
        if experiment_id.startswith(domain.prefix):
            return domain
    return DOMAINS["logos"]


def known_metric(domain: Domain, metric: str) -> bool:
    """Метрика принадлежит домену — чтобы в отчёт не попадали чужие величины."""
    if metric == domain.primary_metric:
        return True
    return metric in domain.secondary_metrics
