"""Единая сборка отчёта: от реестра фактов до DOCX.

Порядок шагов важен: карта собирается из `facts/*.yaml`, `sync.py` пишет
снимок фактов, `render.py` подставляет числа, `check_report.py` проверяет
текст, `assemble_docx.py` собирает документы.

    python scripts/report/build.py              # полный конвейер с записью
    python scripts/report/build.py --check      # проверка без DOCX (для CI)
    python scripts/report/build.py --show       # ещё и показательная версия

`--check` не собирает DOCX и не проверяет `_generated`: на чистом клоне этих
файлов нет. Остальные шаги выполняются с флагами `--check`, кроме `sync.py`:
снимок `facts.json` нужен `render.py`, а он в `.gitignore`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_SCRIPTS = ROOT / "scripts" / "report"
RESEARCH_SCRIPTS = ROOT / "scripts" / "research"


def run_step(name: str, script: Path, args: tuple[str, ...] = ()) -> bool:
    print(f"\n=== {name} ===")
    result = subprocess.run([sys.executable, str(script), *args], cwd=ROOT)
    if result.returncode != 0:
        print(f"\nОстановка: шаг «{name}» вернул код {result.returncode}", file=sys.stderr)
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="проверка без сборки DOCX")
    parser.add_argument("--show", action="store_true", help="собрать показательную версию NTO_show.docx")
    args = parser.parse_args()

    if args.check:
        steps = [
            ("константы", RESEARCH_SCRIPTS / "check_constants.py", ()),
            ("карта отчёта", REPORT_SCRIPTS / "make_report_map.py", ("--check",)),
            ("снимок фактов", REPORT_SCRIPTS / "sync.py", ()),
            ("подстановка маркеров", REPORT_SCRIPTS / "render.py", ("--check",)),
            ("проверка отчёта", REPORT_SCRIPTS / "check_report.py", ("--no-generated",)),
        ]
    else:
        steps = [
            ("константы", RESEARCH_SCRIPTS / "check_constants.py", ()),
            ("карта отчёта", REPORT_SCRIPTS / "make_report_map.py", ()),
            ("снимок фактов", REPORT_SCRIPTS / "sync.py", ()),
            ("подстановка маркеров", REPORT_SCRIPTS / "render.py", ()),
            ("проверка отчёта", REPORT_SCRIPTS / "check_report.py", ()),
            ("сборка DOCX", REPORT_SCRIPTS / "assemble_docx.py", ()),
        ]

    for name, script, step_args in steps:
        if not run_step(name, script, step_args):
            return 1

    if args.show:
        if not run_step("показательная версия", REPORT_SCRIPTS / "make_show.py", ()):
            return 1
        if not run_step(
            "сборка показательной версии",
            REPORT_SCRIPTS / "assemble_docx.py",
            (
                "--source",
                "docs/report/_generated/NTO_show.md",
                "--output-dir",
                "docs/report/_docx",
            ),
        ):
            return 1

    print("\nГотово.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
