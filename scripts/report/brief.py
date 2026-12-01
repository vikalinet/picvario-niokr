"""Краткая выжимка фактов по разделу отчёта.

Нужна редактору и скиллу `nto-writer`: не читать весь реестр, а получить
ровно те факты, которые относятся к разделу, вместе со статусами,
ограничениями и пробелами.

    python scripts/report/brief.py --document NTO.md --section 4.2
    python scripts/report/brief.py --section 4.2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "docs" / "report"
GENERATED_DIR = REPORT_DIR / "_generated"
MAP_PATH = REPORT_DIR / "report_map.yaml"
FACTS_JSON = GENERATED_DIR / "facts.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import render  # noqa: E402


def load_map(path: Path = MAP_PATH) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return data.get("documents", {})


def find_section(documents: dict, section: str, document: str | None) -> list[tuple[str, dict]]:
    found: list[tuple[str, dict]] = []
    for doc, sections in documents.items():
        if document and doc != document:
            continue
        for item in sections:
            if str(item.get("section")) == section:
                found.append((doc, item))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document", help="имя файла отчёта, например NTO.md")
    parser.add_argument("--section", required=True, help="номер или название раздела")
    args = parser.parse_args()

    if not FACTS_JSON.exists():
        print("Нет facts.json: сначала запустите scripts/report/sync.py", file=sys.stderr)
        return 2

    payload = json.loads(FACTS_JSON.read_text(encoding="utf-8"))
    facts = payload.get("facts", {})
    documents = load_map()
    found = find_section(documents, args.section, args.document)
    if not found:
        print(f"Раздел {args.section!r} не найден в report_map.yaml", file=sys.stderr)
        return 2

    for doc, item in found:
        print(f"# {doc} — раздел {item.get('section')}")
        print()
        for fid in item.get("facts", []):
            fact = facts.get(fid)
            if fact is None:
                print(f"- {fid}: нет в facts.json")
                continue
            value = ""
            if fact.get("resolved_value") is not None:
                fmt = fact.get("format") or ("p4" if isinstance(fact["resolved_value"], (int, float)) else "raw")
                try:
                    value = f" — {render.format_value(fact['resolved_value'], fmt)}"
                except (TypeError, ValueError):
                    value = f" — {fact['resolved_value']}"
            print(f"- **{fid}** [{fact.get('status')}]{value}")
            print(f"  {fact.get('statement', '')}")
            print(f"  Источник: {fact.get('source', '')}")
            if fact.get("scope"):
                print(f"  Область: {fact['scope']}")
            for limitation in fact.get("limitations", []):
                print(f"  Ограничение: {limitation}")
            if fact.get("status") == "blocked":
                print("  ПРОБЕЛ: нужен источник, в тексте — {{ gap: ... }}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
