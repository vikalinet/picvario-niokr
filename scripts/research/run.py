"""Обёртка прогона: артефакты, метаданные, неизменяемость.

Запуск идёт как обычная команда, но всё, что она порождает, складывается в
runs/<run_id>/ рядом с метаданными: что запускалось, на каком коде, на каких
данных, в каком окружении и с каким результатом. Папка прогона после
завершения не редактируется — новый результат это новый прогон.

    python scripts/research/run.py --exp experiments/logos/L01_known_vs_new \\
        --run-id seed7 --results-dir experiments/logos/L01_known_vs_new/results -- \\
        python scripts/run_experiment_real.py --tag known ...

Полный снимок кода не хранится: в run.json фиксируются git-состояние,
окружение, команда и хэши данных/конфигурации. Перепрогон идёт из текущего
рабочего дерева через scripts/research/run_all.py.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    ROOT,
    env_info,
    git_info,
    now_iso,
    read_json,
    sha256_file,
    write_json,
)

ARTIFACT_PATTERNS = ("summary_*.json", "predictions_*.json", "diagnostics_*.json", "truth_*.json")


def collect_artifacts(results_dir: Path, run_dir: Path) -> list[dict]:
    """Копирует результаты прогона в папку прогона и описывает их хэшами."""
    copied = []
    if not results_dir.exists():
        return copied
    for pattern in ARTIFACT_PATTERNS:
        for path in sorted(results_dir.glob(pattern)):
            target = run_dir / path.name
            if target.exists():
                continue
            shutil.copy2(path, target)
            copied.append(
                {
                    "file": target.name,
                    "bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                    "source": path.name,
                }
            )
    return copied


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True, help="папка эксперимента")
    parser.add_argument("--run-id", required=True, help="идентификатор прогона")
    parser.add_argument("--results-dir", type=Path, default=None, help="куда пишет измеряющий скрипт")
    parser.add_argument("--note", default="", help="пояснение к прогону")
    parser.add_argument(
        "--weight",
        type=Path,
        action="append",
        default=[],
        help="веса, участвовавшие в прогоне: путь и sha256 попадут в run.json (сами файлы не копируются)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    exp_dir = (ROOT / args.exp).resolve()
    if not exp_dir.exists():
        print(f"Нет папки эксперимента: {exp_dir}", file=sys.stderr)
        return 2
    command = [part for part in args.command if part != "--"]
    if not command:
        print("Не указана команда прогона", file=sys.stderr)
        return 2

    spec_path = exp_dir / "experiment.json"
    spec = read_json(spec_path) if spec_path.exists() else {}

    run_dir = exp_dir / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    run = {
        "run_id": args.run_id,
        "experiment": exp_dir.name,
        "experiment_id": spec.get("id"),
        "domain": spec.get("domain"),
        "started_at": now_iso(),
        "note": args.note,
        "command": command,
        "cwd": str(ROOT),
        "experiment_sha256": sha256_file(spec_path) if spec_path.exists() else None,
        "git": git_info(),
        "env": env_info(),
        "weights": [
            {
                "path": str(weight),
                "sha256": sha256_file(weight) if weight.exists() else None,
                "bytes": weight.stat().st_size if weight.exists() else None,
            }
            for weight in args.weight
        ],
        "status": "running",
    }
    write_json(run_dir / "run.json", run)

    if args.dry_run:
        run["status"] = "dry_run"
        run["finished_at"] = now_iso()
        write_json(run_dir / "run.json", run)
        print(f"Пробный запуск (ничего не выполнялось): {run_dir}")
        return 0

    log_path = run_dir / "stdout.log"
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    if args.results_dir is not None:
        results_dir = args.results_dir.resolve()
        child_env["LOGO_RESULTS_DIR"] = str(results_dir)
        child_env["FACE_RESULTS_DIR"] = str(results_dir)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# {now_iso()} :: {' '.join(command)}\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=child_env,
        )
        code = process.wait()

    artifacts = collect_artifacts(args.results_dir or (exp_dir / "results"), run_dir)
    run["finished_at"] = now_iso()
    run["exit_code"] = code
    run["status"] = "done" if code == 0 else "failed"
    run["artifacts"] = artifacts
    run["log_sha256"] = sha256_file(log_path)
    write_json(run_dir / "run.json", run)

    print(f"Прогон {args.run_id}: {run['status']} (код {code})")
    print(f"  папка: {run_dir}")
    for artifact in artifacts:
        print(f"  + {artifact['file']} ({artifact['bytes']} Б)")
    if code != 0:
        print(f"  лог: {log_path}")
    return 0 if code == 0 else code


if __name__ == "__main__":
    raise SystemExit(main())
