"""Агрегация прогонов: сводка по сидам, кластерный bootstrap, графики.

Числа не вписываются руками: берутся из metrics.json прогонов. Для логотипов
mAP@0.5 (VOC) пересчитывается из сырых находок и разметки; для лиц берётся
готовое значение из metrics.json, потому что верификационные пары в прогоне
не сохраняются (они восстанавливаются из эмбеддингов). Интервалы — кластерный
bootstrap: у логотипов кластер — кадр, у лиц — человек.

    python scripts/research/aggregate.py --exp experiments/logos/L01_known_vs_new
    python scripts/research/aggregate.py --exp experiments/faces/F01_target_tar

Домен определяется по пути эксперимента; переопределяется --domain.

Результат: experiments/<домен>/<имя>/summary.json и figures/.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from common import ROOT, now_iso, read_json, write_json  # noqa: E402

from niokr.domains import Domain, from_experiment  # noqa: E402


def models_constants(domain: Domain) -> dict:
    """Секция models замороженных констант домена (для лиц — паки и маппинг эмбеддингов)."""
    path = ROOT / domain.constants
    return read_json(path).get("models", {}) if path.exists() else {}


def model_of(run: dict, domain: Domain) -> str | None:
    """Модель (пак) прогона лиц по файлу эмбеддингов.

    В одном эксперименте могут лежать прогоны M0, M1 и M2. Если их
    усреднять вместе, mean в сводке станет числом «в среднем по моделям»,
    и отчёт молча начнёт публиковать его как результат конкретной модели.
    """
    if domain.id != "faces":
        return None
    embeddings = str(run["metrics"].get("embeddings") or "")
    stem = embeddings.removesuffix(".npz")
    stem = re.sub(r"_(?:n|limit)\d+$", "", stem)
    mapping = models_constants(domain).get("embeddings", {})
    return mapping.get(stem)


def group_scalars(runs: list[dict]) -> dict:
    """Средние по сидам внутри одной группы прогонов (одна модель)."""
    scalars: dict[str, list] = {}
    for run in runs:
        for key, value in run["metrics"].items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                scalars.setdefault(key, []).append(value)
    return {
        key: {
            "values": values,
            "mean": round(sum(values) / len(values), 4),
            "range": [min(values), max(values)],
        }
        for key, values in scalars.items()
    }


def group_by_run(runs: list[dict], domain: Domain) -> dict:
    """Скалярые средние плюс TAR по подгруппам (только для лиц).

    Разрыв по подгруппам в протоколе — это восемь чисел, а не одно. Если их
    не поднимать в сводку, в таблицу попадут значения, вписанные руками, и
    проверка чисел без источника их не поймает.
    """
    by_run = group_scalars(runs)
    if domain.id != "faces":
        return by_run
    per_subgroup: dict[str, list] = {}
    for run in runs:
        subgroup_tars = (run["metrics"].get("verification") or {}).get("per_subgroup") or {}
        for subgroup, value in subgroup_tars.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                per_subgroup.setdefault(subgroup, []).append(value)
    if per_subgroup:
        by_run["per_subgroup"] = {
            subgroup: {
                "values": values,
                "mean": round(sum(values) / len(values), 4),
                "range": [min(values), max(values)],
            }
            for subgroup, values in sorted(per_subgroup.items())
        }
    return by_run


def run_block(runs: list[dict]) -> dict:
    """Одна группа прогонов: состав и средние — общий формат для by_model."""
    return {
        "runs": [run["run_id"] for run in runs],
        "by_run": group_scalars(runs),
    }


def load_run(run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        candidates = sorted(run_dir.glob("summary_*.json"))
        if not candidates:
            return {}
        metrics_path = candidates[0]
    metrics = read_json(metrics_path)
    predictions = []
    for path in sorted(run_dir.glob("predictions_*.json")):
        predictions = read_json(path)
        break
    truth = {}
    for path in sorted(run_dir.glob("truth_*.json")):
        truth = read_json(path)
        break
    return {
        "run_id": run_dir.name,
        "metrics": metrics,
        "predictions": predictions,
        "truth": truth,
        "run_json": read_json(run_dir / "run.json") if (run_dir / "run.json").exists() else {},
    }


def raw_metric(domain: Domain, predictions: list[dict], truth: dict) -> float:
    """Метрика, пересчитанная из сырых находок. Есть только у логотипов."""
    if domain.primary_source != "raw":
        raise NotImplementedError(f"домен {domain.id}: первичная метрика не пересчитывается из сырых находок")
    module_name = domain.metrics_module
    func_name = domain.primary_func or "mean_ap"
    module = __import__(module_name, fromlist=[func_name])
    func = getattr(module, func_name)
    return func(predictions, truth, 0.5, "voc")


def bootstrap_ci(
    domain: Domain,
    runs: list[dict],
    resamples: int,
    seed: int,
    metric: str = "",
) -> dict:
    """Кластерный bootstrap; при нескольких сидах — среднее по сидам.

    На каждом ресэмпле выбираются кластеры (кадр у логотипов, человек у лиц)
    с возвращением, и метрика пересчитывается на них. Все сиды используют одну
    и ту же выборку кластеров — сравнение парное.
    """
    metric = metric or domain.primary_metric
    if domain.primary_source == "raw":
        usable = [run for run in runs if run["predictions"] and run["truth"]]
        if not usable:
            return {"ci": None, "resamples": 0, "note": "нет сырых находок — интервал не построен"}
        clusters = sorted(usable[0]["truth"])
        for run in usable[1:]:
            clusters = sorted(set(clusters) & set(run["truth"]))
        if not clusters:
            return {"ci": None, "resamples": 0, "note": "нет общих кластеров между прогонами"}
        cluster_name = "кадр"
    else:
        usable = [run for run in runs if metric in run["metrics"]]
        intervals = [
            (run["metrics"].get("verification") or {}).get("bootstrap")
            for run in usable
        ]
        intervals = [item for item in intervals if item and item.get("TAR")]
        if intervals:
            values = [run["metrics"][metric] for run in usable]
            return {
                "point": round(sum(values) / len(values), 4),
                "ci_low": min(item["TAR"]["ci_low"] for item in intervals),
                "ci_high": max(item["TAR"]["ci_high"] for item in intervals),
                "resamples": max(item.get("samples", 0) for item in intervals),
                "runs": [run["run_id"] for run in usable],
                "note": (
                    "кластерный bootstrap по людям, порог фиксирован по полной "
                    "выборке"
                    + ("; при нескольких сидах — огибающая интервалов" if len(intervals) > 1 else "")
                ),
            }
        if len(usable) < 2:
            return {
                "ci": None,
                "resamples": 0,
                "note": "один прогон без сырых пар: интервал не построен",
            }
        values = sorted(run["metrics"][metric] for run in usable)
        point = sum(values) / len(values)
        return {
            "point": round(point, 4),
            "ci_low": values[0],
            "ci_high": values[-1],
            "resamples": 0,
            "images": None,
            "runs": [run["run_id"] for run in usable],
            "note": "межсидовый размах, а не кластерный bootstrap",
        }

    rng = random.Random(seed)
    point = sum(raw_metric(domain, run["predictions"], run["truth"]) for run in usable) / len(usable)

    values = []
    for _ in range(resamples):
        sample = [rng.choice(clusters) for _ in clusters]
        chosen = set(sample)
        per_run = []
        for run in usable:
            predictions = [p for p in run["predictions"] if p["file"] in chosen]
            truth = {name: run["truth"][name] for name in chosen if name in run["truth"]}
            per_run.append(raw_metric(domain, predictions, truth))
        values.append(sum(per_run) / len(per_run))
    values.sort()
    low = values[int(0.025 * len(values))]
    high = values[min(len(values) - 1, int(0.975 * len(values)))]
    return {
        "point": round(point, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "resamples": resamples,
        "images": len(clusters),
        "cluster": cluster_name,
        "runs": [run["run_id"] for run in usable],
    }


def aggregate(exp_dir: Path, domain: Domain, resamples: int, seed: int) -> dict:
    run_dirs = sorted((exp_dir / "runs").glob("*")) if (exp_dir / "runs").exists() else []
    runs = []
    skipped: list[dict] = []
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            continue
        run = load_run(run_dir)
        if run:
            run["model"] = model_of(run, domain)
            runs.append(run)
            continue
        run_json = run_dir / "run.json"
        status = read_json(run_json).get("status") if run_json.exists() else None
        skipped.append({"run_id": run_dir.name, "status": status})
    if not runs:
        raise SystemExit(f"Нет прогонов с метриками в {exp_dir / 'runs'}")

    groups: dict[str, list[dict]] = {}
    if domain.id == "faces":
        for run in runs:
            groups.setdefault(run["model"] or "не определена", []).append(run)

    packs = models_constants(domain).get("packs", {})
    by_model = {
        model: {
            "label": packs.get(model),
            "runs": [run["run_id"] for run in group],
            "by_run": group_by_run(group, domain),
            "bootstrap": bootstrap_ci(domain, group, resamples, seed),
        }
        for model, group in sorted(groups.items())
    }

    summary = {
        "experiment": exp_dir.name,
        "domain": domain.id,
        "created_at": now_iso(),
        "primary_metric": domain.primary_metric,
        "runs": [
            {
                "run_id": run["run_id"],
                "status": run["run_json"].get("status"),
                "model": run["model"],
                "metrics": {
                    key: value
                    for key, value in run["metrics"].items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                },
            }
            for run in runs
        ],
        "skipped_runs": skipped,
    }

    if domain.id == "faces":
        summary["by_model"] = by_model
        if len(groups) == 1:
            (only,) = by_model.values()
            summary["by_run"] = only["by_run"]
            summary["bootstrap"] = only["bootstrap"]
            summary["model"] = next(iter(groups))
        else:
            summary["bootstrap"] = {
                "ci": None,
                "resamples": 0,
                "note": (
                    f"{len(groups)} модели в одном эксперименте: значения — в "
                    "by_model.<пак>.by_run, интервалы — в by_model.<пак>.bootstrap"
                ),
            }
        summary["note"] = (
            "Сводка по каждой модели отдельно: mean внутри группы — среднее по сидам, "
            "а не по моделям. Интервал для лиц строится по разбросу между прогонами одной модели."
        )
    else:
        summary["by_run"] = group_scalars(runs)
        summary["bootstrap"] = bootstrap_ci(domain, runs, resamples, seed)
        summary["note"] = (
            "Интервал построен по кластерам (кадр для логотипов) на объединённых "
            "прогонах; если прогонов несколько, используется среднее по сидам."
        )
    return summary


def figures(exp_dir: Path, summary: dict) -> list[str]:
    """График по сводке: разброс по сидам и интервал, отдельно по каждой модели."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    panels = {model: data.get("by_run") for model, data in summary.get("by_model", {}).items()}
    if not panels and summary.get("by_run"):
        panels = {"": summary["by_run"]}
    preferred = ("mAP@0.5 (VOC)", "TAR@FAR=1e-3", "Recall@5", "precision", "recall")
    drawn: list[str] = []
    out_dir = exp_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for model, metrics in panels.items():
        if not metrics:
            continue
        keys = [key for key in preferred if key in metrics]
        if not keys:
            continue
        fig, ax = plt.subplots(figsize=(7, 4), dpi=160)
        for index, key in enumerate(keys):
            data = metrics[key]
            values = data["values"]
            ax.scatter([index] * len(values), values, color="#648FFF", zorder=3)
            ax.plot([index - 0.15, index + 0.15], [data["mean"]] * 2, color="#1a1a1a", linewidth=2)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(keys, rotation=15, ha="right")
        ax.set_ylabel("значение")
        ax.set_title(f"{summary['experiment']}: разброс по прогонам" + (f" [{model}]" if model else ""))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e4e4e4", linewidth=0.8)
        ax.set_axisbelow(True)
        fig.tight_layout()
        path = out_dir / ("summary_metrics.png" if not model else f"summary_metrics_{model}.png")
        fig.savefig(path)
        plt.close(fig)
        drawn.append(str(path))
    return drawn


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--domain", choices=["logos", "faces"], default=None)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    exp_dir = (ROOT / args.exp).resolve()
    spec_path = exp_dir / "experiment.json"
    spec = read_json(spec_path) if spec_path.exists() else {}
    domain = from_experiment(args.exp, spec) if args.domain is None else from_experiment(args.exp, {"domain": args.domain})

    summary = aggregate(exp_dir, domain, args.resamples, args.seed)
    path = write_json(exp_dir / "summary.json", summary)
    written = figures(exp_dir, summary)
    print(f"Сводка: {path}  (домен: {domain.id}, основная метрика: {domain.primary_metric})")
    for item in written:
        print(f"  график: {item}")
    for run in summary.get("skipped_runs", []):
        print(f"  пропущен прогон {run['run_id']} (статус: {run['status']}) — метрик нет")
    by_model = summary.get("by_model", {})
    if len(by_model) > 1:
        for model, data in by_model.items():
            mean = data["by_run"].get(domain.primary_metric, {}).get("mean")
            note = "" if model != "не определена" else " — модель не распознана по файлу эмбеддингов"
            value = f"{mean:.4f}" if isinstance(mean, (int, float)) else "—"
            print(f"  {model}: {domain.primary_metric} = {value} (прогонов: {len(data['runs'])}){note}")
    bootstrap = summary["bootstrap"]
    if bootstrap.get("ci_low") is not None:
        print(
            f"  {domain.primary_metric} = {bootstrap['point']:.4f} "
            f"[{bootstrap['ci_low']:.4f}, {bootstrap['ci_high']:.4f}]"
            + (f" по {bootstrap['images']} кластерам" if bootstrap.get("images") else "")
        )
        if bootstrap.get("note"):
            print(f"  замечание: {bootstrap['note']}")
    else:
        print(f"  интервал не построен: {bootstrap.get('note')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
