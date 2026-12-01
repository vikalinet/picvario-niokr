"""Проверка отчёта: измеренные числа должны иметь источник.

Проверка эвристическая: она ловит число, дописанное «по памяти» и разошедшееся
с прогонами, а не занимается формальной валидацией текста. Поэтому у неё два
режима.

Единый отчёт `NTO.md`, ПМИ и протокол — числа допускаются только маркерами
`{{ fact: ... }}` / `{{ summary: ... }}`. Любое измерение, набранное руками, —
проблема. Отчёт один; старые фрагменты лежат в `_fragments/` как источник и
не собираются.

Что не считается измерением в любом режиме:
- номера разделов и пунктов, номера строк таблиц, даты, номер договора;
- целевые пороги ТЗ (рядом с ≥, ≤, «не менее», «не более», «критерий»);
- имена метрик, где число — часть названия (mAP@0,5, AP@0,75, Recall@5);
- 95% и 100 % — уровень доверия и полная доля, а не результат.

    python scripts/report/check_report.py
    python scripts/report/check_report.py --verbose
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "docs" / "report"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import documents  # noqa: E402
import render  # noqa: E402

RENDERED = render.SOURCES
LEGACY = ()

MARKER = re.compile(r"\{\{\s*summary:")
FACT_MARKER = render.FACT_MARKER
FACT_COMMENT = re.compile(r"<!--\s*facts:\s*(?P<ids>[^>]+?)-->")
RUN_ID = re.compile(r"\b\d{8}T\d{6}Z[_\w]*")
HEADING = re.compile(r"^\s*#{1,6}\s")
SECTION_REF = re.compile(r"(?:\d+\.)+\d+")
CONTRACT = re.compile(r"Zaf-\d+")
DATE = re.compile(r"\b\d{2}\.\d{2}\.\d{4}\b")
TABLE_SEPARATOR = re.compile(r"^\|[\s:|-]+\|$")
ROW_NUMBER = re.compile(r"^\|\s*\d+\s*\|")
TARGET = re.compile(r"[≥≤]|не менее|не более|Критерий|критери[йя]|порог", re.IGNORECASE)
LEGACY_DECLARATION = re.compile(r"предварительн", re.IGNORECASE)

METRIC_TOKEN = re.compile(
    r"mAP@0[.,]5(?:\s*\(VOC\))?"
    r"|mAP@\[0[.,]5:0[.,]95\]"
    r"|AP@0[.,]75"
    r"|IoU(?:\s*не ниже)?\s*0[.,]5"
    r"|TAR@FAR\s*=\s*10\s*[⁻\-^]?\s*[³3]"
    r"|Recall@\d+"
)
PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
DECIMAL = re.compile(r"(?<![\w@.,])\d+[.,]\d+")
TRIVIAL_PERCENT = {95.0, 99.0, 100.0}

DOMAIN_TOKENS = {
    "logos": ("mAP@0.5", "mAP@0,5", "QMUL", "FlickrLogos", "LogoDet"),
    "faces": ("TAR@FAR", "Recall@5", "BFW", "RFW"),
}


def domain_of(name: str) -> str | None:
    if name == "NTO_logos.md":
        return "logos"
    if name == "NTO_faces.md":
        return "faces"
    return None


def strip_noise(line: str) -> str:
    line = METRIC_TOKEN.sub(" ", line)
    line = SECTION_REF.sub(" ", line)
    line = CONTRACT.sub(" ", line)
    line = DATE.sub(" ", line)
    return line


def looks_like_measurement(line: str) -> str | None:
    """Возвращает найденное число-измерение или None."""
    cleaned = strip_noise(line)
    for match in PERCENT.finditer(cleaned):
        value = float(match.group(1).replace(",", "."))
        if value not in TRIVIAL_PERCENT:
            return match.group(0)
    match = DECIMAL.search(cleaned)
    return match.group(0) if match else None


def check_rendered(path: Path) -> list[str]:
    problems: list[str] = []
    domain = domain_of(path.name)
    other = "faces" if domain == "logos" else "logos" if domain == "faces" else None

    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or HEADING.match(stripped):
            continue
        if TABLE_SEPARATOR.match(stripped) or ROW_NUMBER.match(stripped):
            continue
        if MARKER.search(stripped) or FACT_MARKER.search(stripped) or RUN_ID.search(stripped):
            continue
        if TARGET.search(stripped):
            continue

        found = looks_like_measurement(stripped)
        if found:
            problems.append(f"{path.name}:{number}: число без источника ({found}) — {stripped[:90]}")

        if other:
            for token in DOMAIN_TOKENS[other]:
                if token in stripped:
                    problems.append(
                        f"{path.name}:{number}: метрика чужого домена ({token}) — {stripped[:90]}"
                    )

    return problems


def check_legacy(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if LEGACY_DECLARATION.search(text):
        return []
    return [
        f"{path.name}: нет декларации о предварительности чисел — "
        "читатель примет их за подтверждённые"
    ]


def check_generated(name: str) -> list[str]:
    """В собранном тексте не должно остаться числовых маркеров.

    Исходники намеренно состоят из маркеров, поэтому проверка исходников их
    пропускает. Ошибка возникает на выходе render.py: маркер с экранированной
    чертой или с неизвестным синтаксисом остаётся текстом и уезжает в DOCX.
    Явные пробелы «{{ gap: ... }}» допустимы — их убирает make_show.py.
    """
    path = render.GENERATED_DIR / name
    if not path.exists():
        return [f"{name}: нет собранного файла — запустите render.py"]
    problems = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if render.RESIDUAL_MARKER.search(line):
            problems.append(f"{name}:{number}: маркер не подставлен — {line.strip()[:90]}")
    return problems


def check_facts(path: Path, facts: dict[str, dict]) -> list[str]:
    """Проверяет, что маркеры фактов ссылаются на живые факты."""
    problems: list[str] = []
    text = path.read_text(encoding="utf-8")
    for match in FACT_MARKER.finditer(text):
        fact_id = match.group("id")
        fact = facts.get(fact_id)
        if fact is None:
            problems.append(f"{path.name}: нет факта {fact_id}")
            continue
        if fact.get("status") == "blocked":
            problems.append(f"{path.name}: факт {fact_id} заблокирован — {fact.get('statement', '')}")
            continue
        if fact.get("resolved_value") is None:
            problems.append(f"{path.name}: у факта {fact_id} нет значения")
    return problems


def check_fact_comments(path: Path, facts: dict[str, dict]) -> list[str]:
    """Проверяет след `<!-- facts: ... -->`: только живые и не заблокированные факты."""
    problems: list[str] = []
    text = path.read_text(encoding="utf-8")
    for match in FACT_COMMENT.finditer(text):
        ids = [fid for fid in re.split(r"[,\s]+", match.group("ids").strip()) if fid]
        if not ids:
            problems.append(f"{path.name}: пустой след <!-- facts: -->")
            continue
        for fact_id in ids:
            fact = facts.get(fact_id)
            if fact is None:
                problems.append(f"{path.name}: в <!-- facts --> неизвестный факт {fact_id}")
            elif fact.get("status") == "blocked":
                problems.append(
                    f"{path.name}: в <!-- facts --> заблокированный факт {fact_id} — "
                    f"{fact.get('statement', '')}"
                )
    return problems


def collect_usage() -> dict[str, set[str]]:
    """Какие факты упомянуты в документах: маркером или следом <!-- facts -->."""
    usage: dict[str, set[str]] = {}
    for name in RENDERED:
        path = REPORT_DIR / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for match in FACT_MARKER.finditer(text):
            usage.setdefault(match.group("id"), set()).add(name)
        for match in FACT_COMMENT.finditer(text):
            for fact_id in re.split(r"[,\s]+", match.group("ids").strip()):
                if fact_id:
                    usage.setdefault(fact_id, set()).add(name)
    return usage


def check_unused(facts: dict[str, dict], usage: dict[str, set[str]]) -> list[str]:
    """Факты, которые нигде не упомянуты. Не ошибка, но повод проверить реестр."""
    warnings: list[str] = []
    for fact_id, fact in sorted(facts.items()):
        if fact_id in usage:
            continue
        if fact.get("status") in {"blocked", "planned"}:
            continue
        warnings.append(f"факт {fact_id} не используется ни в одном документе")
    return warnings


def normalize_statement(text: object) -> str:
    return " ".join(str(text or "").split()).casefold()


def check_duplicate_statements(facts: dict[str, dict]) -> list[str]:
    """Одинаковые утверждения у разных фактов: читатель не поймёт, какое число откуда.

    Дубли допустимы только как осознанное совпадение; тогда формулировку нужно
    различить (например, «по вариантам» и «по брендам»).
    """
    grouped: dict[str, list[str]] = {}
    for fact_id, fact in facts.items():
        key = normalize_statement(fact.get("statement"))
        if key:
            grouped.setdefault(key, []).append(fact_id)
    warnings: list[str] = []
    for ids in grouped.values():
        if len(ids) > 1:
            warnings.append("одинаковое утверждение у фактов: " + ", ".join(sorted(ids)))
    return sorted(warnings)


def check_documents() -> list[str]:
    """Состав DOCX согласован: каждому источнику назначено имя, лишних имён нет."""
    problems: list[str] = []
    stems = {Path(name).stem for name in documents.DOCX_SOURCES}
    extra = {Path(name).stem for name in documents.EXTRA_DOCX}
    for stem in sorted(stems - set(documents.OUTPUT_NAMES)):
        problems.append(f"documents: для {stem}.md не задано имя DOCX в OUTPUT_NAMES")
    for stem in sorted(set(documents.OUTPUT_NAMES) - stems - extra):
        problems.append(f"documents: OUTPUT_NAMES содержит {stem}, но такого документа нет")
    names: dict[str, str] = {}
    for stem, target in documents.OUTPUT_NAMES.items():
        if target in names:
            problems.append(
                f"documents: {names[target]}.md и {stem}.md дают одинаковый файл {target}.docx"
            )
        names[target] = stem
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="показывать все проблемы")
    parser.add_argument(
        "--no-generated",
        action="store_true",
        help="не проверять docs/report/_generated (для проверки без сборки)",
    )
    args = parser.parse_args()

    problems: list[str] = []
    checked: list[str] = []
    facts = render.load_facts()
    problems += check_documents()

    for name in RENDERED:
        path = REPORT_DIR / name
        if path.exists():
            checked.append(name)
            problems += check_rendered(path)
            problems += check_facts(path, facts)
            problems += check_fact_comments(path, facts)
            if not args.no_generated:
                problems += check_generated(name)

    for name in LEGACY:
        path = REPORT_DIR / name
        if path.exists():
            checked.append(f"{name} (легаси)")
            problems += check_legacy(path)
            problems += check_facts(path, facts)
            problems += check_fact_comments(path, facts)

    if not checked:
        print("Нет файлов отчёта для проверки.")
        return 0

    warnings = check_unused(facts, collect_usage())
    warnings += check_duplicate_statements(facts)

    limit = len(problems) if args.verbose else 40
    for problem in problems[:limit]:
        print(f"  - {problem}")
    if len(problems) > limit:
        print(f"  … ещё {len(problems) - limit}")

    if warnings:
        print("\nПредупреждения (не ошибки):")
        warning_limit = len(warnings) if args.verbose else 20
        for warning in warnings[:warning_limit]:
            print(f"  ! {warning}")
        if len(warnings) > warning_limit:
            print(f"  … ещё {len(warnings) - warning_limit}")

    print(f"\nФайлов: {len(checked)}, проблем: {len(problems)}, предупреждений: {len(warnings)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
