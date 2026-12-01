"""Новый эксперимент из шаблона: папка, experiment.json, README.md, run.sh.

Инструмент создаёт каркас, а не содержание: вопрос, гипотезу и схему нужно
заполнить руками. Регистрация в experiments/registry.json — по флагу
--register, чтобы реестр не менялся неявно.

    python scripts/research/new_experiment.py --id L10 --slug online_registry \\
        --question "..." --register
    python scripts/research/new_experiment.py --id F10 --slug demo_latency \\
        --question "..."

Повторный вызов с существующей папкой ничего не перезаписывает.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from common import ROOT, read_json, write_json  # noqa: E402

from niokr.domains import get  # noqa: E402


def render_run_sh(domain_id: str, experiment_id: str, slug: str, command: str) -> str:
    results_env = "LOGO_RESULTS_DIR" if domain_id == "logos" else "FACE_RESULTS_DIR"
    return f"""#!/usr/bin/env bash
# {experiment_id} — {slug}. Каркас: шаги нужно дописать под схему эксперимента.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # корень репозитория
EXP="experiments/{domain_id}/{experiment_id}_{slug}"
RESULTS="$EXP/results"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_seed7"

mkdir -p "$RESULTS"
export {results_env}="$PWD/$RESULTS"

echo "=== проверка констант домена ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain {domain_id}

echo "=== прогон ($(date -u +%T)) ==="
python scripts/research/run.py --exp "$EXP" --run-id "$RUN_ID" \\
    --results-dir "$RESULTS" \\
    --note "{experiment_id}: первый прогон" \\
    -- {command}

echo "=== агрегация ($(date -u +%T)) ==="
python scripts/research/aggregate.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, help="L10 или F10")
    parser.add_argument("--slug", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--command", default="python scripts/measure_<...>.py", help="команда прогона")
    parser.add_argument("--register", action="store_true", help="добавить в experiments/registry.json")
    args = parser.parse_args()

    match = re.fullmatch(r"([LF])(\d{2})", args.id)
    if not match:
        print("ID должен быть вида L00…L99 или F00…F99", file=sys.stderr)
        return 2
    domain = get("logos" if match.group(1) == "L" else "faces")

    name = f"{args.id}_{args.slug}"
    exp_dir = ROOT / "experiments" / domain.id / name
    if exp_dir.exists():
        print(f"Уже существует: {exp_dir}")
        return 0
    exp_dir.mkdir(parents=True)

    template_spec = read_json(ROOT / "experiments" / "_template" / "experiment.json")
    spec = dict(template_spec)
    spec.update(
        {
            "id": args.id,
            "protocol_version": domain.protocol_version,
            "domain": domain.id,
            "slug": args.slug,
            "question": args.question,
            "metrics": [domain.primary_metric],
            "statistics": {"bootstrap_samples": 10000, "ci": 0.95, "cluster": "кадр" if domain.id == "logos" else "человек"},
        }
    )
    write_json(exp_dir / "experiment.json", spec)

    readme = (ROOT / "experiments" / "_template" / "README.md").read_text(encoding="utf-8")
    readme = (
        readme.replace("<L|F><NN>", args.id)
        .replace("<название>", args.slug)
        .replace("<логотипы | лица>", domain.title)
        .replace("<домен>", domain.id)
        .replace("<один вопрос, на который отвечает эксперимент>", args.question)
        .replace("<ID>", args.id)
        .replace("<slug>", args.slug)
    )
    (exp_dir / "README.md").write_text(readme, encoding="utf-8")
    (exp_dir / "run.sh").write_text(
        render_run_sh(domain.id, args.id, args.slug, args.command), encoding="utf-8", newline="\n"
    )

    print(f"Создано: {exp_dir.relative_to(ROOT)}")

    if args.register:
        registry_path = ROOT / "experiments" / "registry.json"
        registry = read_json(registry_path)
        registry["experiments"].append(
            {
                "id": args.id,
                "domain": domain.id,
                "slug": args.slug,
                "question": args.question,
                "status": "draft",
                "spec": f"experiments/{domain.id}/{name}/experiment.json",
                "datasets": [],
                "models": [],
                "metrics": [domain.primary_metric],
                "seeds": [7, 8, 9],
                "claim": "",
            }
        )
        write_json(registry_path, registry)
        print(f"Зарегистрировано в {registry_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
