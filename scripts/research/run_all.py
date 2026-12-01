"""Полный перепрогон всех экспериментов одной командой.

Снимки кода не используются: каждый эксперимент запускается из текущего дерева
своим `run.sh`, а `run.json` фиксирует git-состояние, окружение и команду.

    python scripts/research/run_all.py --dry-run
    python scripts/research/run_all.py --seeds 7 8 9
    python scripts/research/run_all.py --only L01 F01 --seeds 7
    python scripts/research/run_all.py --domain faces --continue-on-error

Что делает:
1. Читает `experiments/registry.json` и `experiment.json` каждого эксперимента.
2. Проверяет данные и окружение: QMUL, BFW_EMB/BFW_PAIRS, torch/onnxruntime.
3. Запускает `run.sh` по одному сиду, складывает логи в `runs/all_<timestamp>/`.
4. Пишет `plan.json` и `summary.md`: что запущено, что пропущено и почему.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "experiments" / "registry.json"

ORDER = [
    "L00", "L01", "L02", "L03", "L04", "L05", "L06", "L07", "L08", "L09",
    "L11", "L12", "L13", "L14", "L15", "L16", "L17", "L18",
    "F00", "F01", "F02", "F03", "F04", "F05", "F06", "F07", "F09", "F08",
]
BLOCKED = {
    "F08": "нет видео-данных заказчика и правового основания",
    "F04": "run.sh ещё не настроен под RFW: нужен отдельный прогон eval_rfw.py",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def module_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def load_registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def experiment_dir(spec_path: str) -> Path:
    return (ROOT / spec_path).resolve().parent


def prerequisites(entry: dict) -> list[str]:
    """Причины, по которым эксперимент нельзя запустить сейчас."""
    missing: list[str] = []
    domain = entry["domain"]
    exp_id = entry["id"]

    if exp_id in BLOCKED:
        return [BLOCKED[exp_id]]

    if domain == "logos":
        if not module_available("torch"):
            missing.append("нет torch")
        qmul = Path(os.environ.get("QMUL_ROOT", ROOT / "data" / "raw" / "qmul_openlogo"))
        if exp_id != "L12" and not qmul.exists():
            missing.append(f"нет QMUL: {qmul}")
        if exp_id == "L11" and not (ROOT / "data" / "raw" / "osld").exists():
            missing.append("нет data/raw/osld")
        if exp_id == "L12" and not (ROOT / "data" / "raw" / "za_synth").exists():
            missing.append("нет data/raw/za_synth")
    elif domain == "faces":
        if not module_available("numpy"):
            missing.append("нет numpy")
        if exp_id == "F04":
            if not (ROOT / "data" / "raw" / "rfw").exists() and not os.environ.get("RFW_ROOT"):
                missing.append("нет RFW (data/raw/rfw или RFW_ROOT)")
        elif exp_id != "F08":
            pairs = Path(
                os.environ.get("BFW_PAIRS") or ROOT / "data" / "raw" / "bfw" / "bfw-datatable.csv"
            )
            if not pairs.exists():
                missing.append(f"нет BFW_PAIRS: {pairs}")
            if not os.environ.get("BFW_EMB"):
                full = ROOT / "work" / "bfw" / "emb_buffalo_l.npz"
                n200 = ROOT / "work" / "bfw" / "emb_buffalo_l_n200.npz"
                if exp_id == "F00" and n200.exists():
                    pass
                elif full.exists():
                    pass
                elif n200.exists():
                    missing.append("BFW_EMB не задан; есть только n200 (200 фото), полный BFW не заэмбедден")
                else:
                    missing.append("не задан BFW_EMB")
    return missing


def select_entries(registry: dict, only: list[str], domain: str | None) -> list[dict]:
    by_id = {entry["id"]: entry for entry in registry["experiments"]}
    ids = [exp_id for exp_id in ORDER if exp_id in by_id]
    if only:
        wanted = {item.upper() for item in only}
        ids = [exp_id for exp_id in ids if exp_id in wanted]
    if domain:
        ids = [exp_id for exp_id in ids if by_id[exp_id]["domain"] == domain]
    return [by_id[exp_id] for exp_id in ids]


def seeds_for(entry: dict, override: list[int]) -> list[int]:
    if override:
        return override
    return list(entry.get("seeds") or [7])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", default=[], help="ID экспериментов, например L01 F01")
    parser.add_argument("--domain", choices=["logos", "faces"], default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=[], help="переопределить сиды")
    parser.add_argument("--dry-run", action="store_true", help="только показать план")
    parser.add_argument("--resume", action="store_true", help="пропустить эксперименты с summary.json")
    parser.add_argument("--force", action="store_true", help="перезапускать даже при наличии summary.json")
    parser.add_argument("--continue-on-error", action="store_true", help="не останавливаться на первом падении")
    args = parser.parse_args()

    bash = shutil.which("bash")
    registry = load_registry()
    entries = select_entries(registry, args.only, args.domain)
    if not entries:
        print("Нет экспериментов по заданному фильтру.", file=sys.stderr)
        return 2

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    batch_dir = ROOT / "experiments" / "runs" / f"all_{timestamp}"
    plan = []
    for entry in entries:
        exp_dir = experiment_dir(entry["spec"])
        run_sh = exp_dir / "run.sh"
        seeds = seeds_for(entry, args.seeds)
        missing = prerequisites(entry)
        if not run_sh.exists():
            missing.append("нет run.sh")
        status = "blocked" if entry["id"] in BLOCKED else ("missing" if missing else "ready")
        if args.resume and (exp_dir / "summary.json").exists() and not args.force:
            status = "skipped"
            missing = ["уже есть summary.json (--force для перезапуска)"]
        plan.append(
            {
                "id": entry["id"],
                "domain": entry["domain"],
                "slug": entry["slug"],
                "dir": str(exp_dir.relative_to(ROOT)),
                "seeds": seeds,
                "status": status,
                "missing": missing,
            }
        )

    print(f"Экспериментов в плане: {len(plan)}")
    for item in plan:
        marker = {"ready": "OK", "missing": "НЕТ", "blocked": "БЛОК", "skipped": "ПРОПУСК"}[item["status"]]
        print(f"  [{marker}] {item['id']} {item['slug']} — сиды {item['seeds']}")
        for reason in item["missing"]:
            print(f"        {reason}")

    if args.dry_run:
        return 0
    if bash is None:
        print("\nНе найден bash: run.sh не запустить. Установите Git Bash/WSL.", file=sys.stderr)
        return 2

    batch_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for item in plan:
        if item["status"] in {"missing", "blocked", "skipped"}:
            results.append({**item, "runs": [], "exit_codes": []})
            continue
        exp_dir = ROOT / item["dir"]
        exit_codes = []
        for seed in item["seeds"]:
            log_path = batch_dir / f"{item['id']}_seed{seed}.log"
            env = {**os.environ, "SEED": str(seed), "PYTHONUNBUFFERED": "1"}
            pairs = ROOT / "data" / "raw" / "bfw" / "bfw-datatable.csv"
            if "BFW_PAIRS" not in env and pairs.exists():
                env["BFW_PAIRS"] = str(pairs)
            full_emb = ROOT / "work" / "bfw" / "emb_buffalo_l.npz"
            if "BFW_EMB" not in env and full_emb.exists():
                env["BFW_EMB"] = str(full_emb)
            if item["id"] == "F00" and "BFW_EMB" not in env:
                n200 = ROOT / "work" / "bfw" / "emb_buffalo_l_n200.npz"
                if n200.exists():
                    env["BFW_EMB"] = str(n200)
            print(f"\n=== {item['id']} seed {seed} ===")
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.run(
                    [bash, str(exp_dir / "run.sh")],
                    cwd=str(ROOT),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            exit_codes.append(process.returncode)
            print(f"  код {process.returncode}, лог {log_path.relative_to(ROOT)}")
            if process.returncode != 0 and not args.continue_on_error:
                break
        results.append({**item, "runs": [str(p.relative_to(ROOT)) for p in sorted(batch_dir.glob(f"{item['id']}_seed*.log"))], "exit_codes": exit_codes})
        if any(code != 0 for code in exit_codes) and not args.continue_on_error:
            break

    payload = {"created_at": now_iso(), "plan": results}
    (batch_dir / "plan.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Перепрогон экспериментов", "", f"Начат: {payload['created_at']}.", ""]
    for item in results:
        codes = item.get("exit_codes") or []
        if item.get("status") in {"blocked", "missing", "skipped"}:
            status = item["status"]
        else:
            status = "ok" if codes and all(code == 0 for code in codes) else "failed"
        lines.append(f"- **{item['id']}** — {status}; сиды {item['seeds']}")
        for reason in item["missing"]:
            lines.append(f"  - {reason}")
    (batch_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nИтог: {batch_dir.relative_to(ROOT)}")
    return 0 if all(code == 0 for item in results for code in item.get("exit_codes", [])) else 1


if __name__ == "__main__":
    sys.exit(main())
