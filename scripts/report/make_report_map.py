"""Генерация карты отчёта `report_map.yaml` из реестра фактов.

Единственный источник связи «раздел ↔ факт» — поле `report_sections` в
`facts/*.yaml`. Карта — производный артефакт: она нужна `sync.py`, чтобы
проверять, что у каждого раздела есть факты, а факты из карты существуют.

    python scripts/report/make_report_map.py          # перезаписать карту
    python scripts/report/make_report_map.py --check  # сравнить, ничего не писать

`--check` возвращает ненулевой код, если карта в репозитории расходится с
реестром фактов: значит, кто-то правил карту руками или забыл пересобрать.
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import report_map  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="только сравнить, не писать файл")
    args = parser.parse_args()

    documents = report_map.collect_map()
    rendered = report_map.render_map(documents)

    if args.check:
        if not report_map.MAP_PATH.exists():
            print(
                f"нет {report_map.MAP_PATH.relative_to(report_map.ROOT)}: запустите make_report_map.py",
                file=sys.stderr,
            )
            return 1
        current = report_map.MAP_PATH.read_text(encoding="utf-8")
        if current != rendered:
            diff = difflib.unified_diff(
                current.splitlines(keepends=True),
                rendered.splitlines(keepends=True),
                fromfile=f"{report_map.MAP_PATH.relative_to(report_map.ROOT)} (в репозитории)",
                tofile=f"{report_map.MAP_PATH.relative_to(report_map.ROOT)} (из facts/*.yaml)",
            )
            sys.stdout.writelines(diff)
            print(
                "\nКарта устарела: запустите scripts/report/make_report_map.py",
                file=sys.stderr,
            )
            return 1
        print(f"Карта актуальна: {report_map.MAP_PATH.relative_to(report_map.ROOT)}")
        return 0

    report_map.MAP_PATH.write_text(rendered, encoding="utf-8")
    total = sum(len(facts) for sections in documents.values() for _, facts in sections)
    print(f"записан: {report_map.MAP_PATH.relative_to(report_map.ROOT)}")
    print(
        f"документов: {len(documents)}, разделов: {sum(len(s) for s in documents.values())}, связей: {total}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
