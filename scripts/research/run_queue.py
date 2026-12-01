"""Пакетный прогон очереди экспериментов: preflight, запуск, resume, логи.

Зачем: на A10 окно ограничено, и запускать шаги руками значит терять время на
переключение и забывать зависимости. План лежит в `experiments/run_plan.json`:
у шага есть команда, входные файлы, выходные артефакты, таймаут и флаг GPU.

    python scripts/research/run_queue.py --dry-run
    python scripts/research/run_queue.py --only l19 f11 f12
    python scripts/research/run_queue.py --resume --keep-going
    python scripts/research/run_queue.py --time-budget 480

`--resume` пропускает шаги, у которых уже есть все выходные файлы.
`--keep-going` продолжает после падения шага; иначе очередь останавливается.
Логи — `work/run_queue/<timestamp>/<step>.log`, итог — `summary.json` и `summary.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = ROOT / "experiments" / "run_plan.json"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_plan(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def missing(paths: list[str]) -> list[str]:
    return [path for path in paths if not (ROOT / path).exists()]


def outputs_ready(paths: list[str]) -> bool:
    return bool(paths) and all((ROOT / path).exists() for path in paths)


def gpu_status() -> tuple[bool, str]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return False, f"nvidia-smi недоступен: {error}"
    if result.returncode != 0:
        return False, result.stderr.strip() or "nvidia-smi вернул ошибку"
    return True, result.stdout.strip()


def python_modules(names: list[str], interpreter: str | None = None) -> list[str]:
    python = interpreter or sys.executable
    missing_modules = []
    for name in names:
        result = subprocess.run(
            [python, "-c", f"import {name}"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            missing_modules.append(name)
    return missing_modules


def step_python(step: dict) -> str:
    """Интерпретатор шага: у лиц — свой venv, у остальных — текущий."""
    return step.get("python") or sys.executable


def run_step(step: dict, log_path: Path, timeout: int) -> int:
    python = step_python(step)
    command = [python if part == "python" else part for part in step["cmd"]]
    environment = dict(os.environ)
    environment["PATH"] = str(Path(python).parent) + os.pathsep + environment.get("PATH", "")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {now()} :: {' '.join(command)}\n")
        handle.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def pump() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                print(line, end="")

        thread = threading.Thread(target=pump, daemon=True)
        thread.start()
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            code = 124
            handle.write(f"\n# таймаут {timeout} с\n")
        thread.join(timeout=5)
        return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--skip", nargs="*", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true", help="перезапускать готовые шаги")
    parser.add_argument("--keep-going", action="store_true")
    parser.add_argument("--time-budget", type=int, default=0, help="минут на всё; 0 — без ограничения")
    parser.add_argument("--log-dir", type=Path, default=None)
    args = parser.parse_args()

    plan = load_plan(args.plan)
    steps = plan.get("steps", [])
    if args.only:
        steps = [step for step in steps if step["id"] in set(args.only)]
    if args.skip:
        steps = [step for step in steps if step["id"] not in set(args.skip)]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_dir = args.log_dir or ROOT / "work" / "run_queue" / stamp
    log_dir.mkdir(parents=True, exist_ok=True)

    gpu_ok, gpu_text = gpu_status()
    print(f"Python: {sys.version.split()[0]}")
    print(f"GPU: {'OK' if gpu_ok else 'НЕТ'} — {gpu_text}")
    print()

    ready: list[dict] = []
    produced: set[str] = set()
    for step in steps:
        if not step.get("enabled", True):
            ready.append({**step, "state": "disabled"})
            continue
        absent = [
            path
            for path in step.get("requires", [])
            if not (ROOT / path).exists() and path not in produced
        ]
        if absent:
            ready.append({**step, "state": "blocked", "reason": "нет: " + ", ".join(absent)})
            continue
        absent_groups = [
            " или ".join(group)
            for group in step.get("requires_any", [])
            if not any((ROOT / path).exists() or path in produced for path in group)
        ]
        if absent_groups:
            ready.append({**step, "state": "blocked", "reason": "нет ни одного из: " + "; ".join(absent_groups)})
            continue
        if step.get("gpu") and not gpu_ok:
            ready.append({**step, "state": "blocked", "reason": "нужен GPU, nvidia-smi не отвечает"})
            continue
        absent_modules = python_modules(step.get("modules", []), step_python(step))
        if absent_modules:
            ready.append(
                {**step, "state": "blocked", "reason": "нет Python-модулей: " + ", ".join(absent_modules)}
            )
            continue
        if args.resume and not args.force and outputs_ready(step.get("outputs", [])):
            ready.append({**step, "state": "done_already"})
            produced.update(step.get("outputs", []))
            continue
        ready.append({**step, "state": "ready"})
        produced.update(step.get("outputs", []))

    print("Очередь:")
    for step in ready:
        print(f"  {step['id']:<18} {step['state']:<12} {step.get('title', '')}")
        if step.get("reason"):
            print(f"    {step['reason']}")
    print()

    if args.dry_run:
        summary = {"created_at": now(), "dry_run": True, "gpu": gpu_text, "steps": ready}
        (log_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Dry-run. План проверен, лог: {log_dir}")
        return 0

    results = []
    started = time.time()
    for step in ready:
        if step["state"] != "ready":
            results.append(step)
            continue
        if args.time_budget and (time.time() - started) / 60 > args.time_budget:
            results.append({**step, "state": "skipped_budget"})
            print(f"\n=== {step['id']}: пропуск по бюджету времени ===")
            continue
        timeout = int(step.get("timeout", 3 * 3600))
        print(f"\n=== {step['id']}: {step.get('title', '')} ({now()}) ===")
        started_step = time.time()
        code = run_step(step, log_dir / f"{step['id']}.log", timeout)
        elapsed = round(time.time() - started_step, 1)
        state = "done" if code == 0 else "failed"
        results.append({**step, "state": state, "exit_code": code, "seconds": elapsed})
        print(f"=== {step['id']}: {state}, {elapsed} с, лог {log_dir / (step['id'] + '.log')} ===")
        if code != 0 and not args.keep_going:
            print("Остановка: шаг упал, --keep-going не задан.")
            break

    summary = {
        "created_at": now(),
        "dry_run": False,
        "gpu": gpu_text,
        "steps": results,
        "log_dir": str(log_dir),
    }
    (log_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Пакетный прогон", "", f"Логи: `{log_dir}`", ""]
    lines.append("| Шаг | Состояние | Секунды |")
    lines.append("|---|---|---:|")
    for step in results:
        lines.append(f"| {step['id']} | {step['state']} | {step.get('seconds', '—')} |")
    (log_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    failed = [step for step in results if step["state"] in {"failed", "blocked"}]
    print(f"\nИтог: {len(results) - len(failed)} из {len(results)} без ошибок. Сводка: {log_dir / 'summary.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
