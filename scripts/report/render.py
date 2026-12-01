"""Подстановка чисел из summary.json в текст отчёта.

Числа в отчёт попадают только маркерами — иначе они расходятся с прогонами и
никто этого не замечает. Маркер выглядит так:

    {{ summary: L01.bootstrap.point }}
    {{ summary: F02.by_run.subgroup_gap_pp.mean | pp }}
    {{ summary: L01.runs.0.metrics.mAP@0.5 (VOC) }}
    {{ fact: LOG-MET-001 }}
    {{ fact: FAC-TGT-002 | pp }}

Путь читается от корня experiments/<домен>/<ID>_*/summary.json. Если значения
нет, маркер остаётся в тексте как есть, а скрипт пишет предупреждение и
возвращает ненулевой код: пустое место лучше выдуманного числа.

    python scripts/report/render.py
    python scripts/report/render.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import documents

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "docs" / "report"
GENERATED_DIR = REPORT_DIR / "_generated"
EXPERIMENTS_DIR = ROOT / "experiments"
FACTS_DIR = ROOT / "facts"

MARKER = re.compile(
    r"\{\{\s*summary:\s*(?P<path>[^}|]+?)\s*(?:\\?\|\s*(?P<fmt>[a-z0-9_]+)\s*)?\}\}"
)
FACT_MARKER = re.compile(
    r"\{\{\s*fact:\s*(?P<id>[A-Za-z0-9_-]+)\s*(?:\\?\|\s*(?P<fmt>[a-z0-9_]+)\s*)?\}\}"
)
RESIDUAL_MARKER = re.compile(r"\{\{(?!\s*gap:)")

SOURCES = documents.SOURCES
FACTS_JSON = GENERATED_DIR / "facts.json"


def find_summary(experiment_id: str) -> Path | None:
    """summary.json эксперимента по ID: ищем в обоих доменах."""
    for domain in ("logos", "faces"):
        for candidate in sorted((EXPERIMENTS_DIR / domain).glob(f"{experiment_id}_*")):
            summary = candidate / "summary.json"
            if summary.exists():
                return summary
    return None


def resolve(document, path: str):
    """Значение по пути вида 'by_run.mAP@0.5 (VOC).mean'.

    Ключи метрик сами содержат точки («mAP@0.5 (VOC)»), поэтому путь режется
    не жадно, а перебором: сначала пробуются самые длинные совпадающие ключи.
    """
    value, consumed = _resolve(document, path)
    if consumed != len(path):
        raise KeyError(f"путь разобран не до конца: осталось {path[consumed:]!r}")
    return value


def _resolve(node, path: str):
    """Возвращает (значение, сколько символов пути съедено)."""
    if not path:
        return node, 0

    if isinstance(node, list):
        head, _, tail = path.partition(".")
        if not tail:
            return node[int(head)], len(path)
        value, consumed = _resolve(node[int(head)], tail)
        return value, len(head) + 1 + consumed

    if not isinstance(node, dict):
        raise KeyError(f"не могу пройти в {type(node).__name__}")

    for key in sorted(node, key=len, reverse=True):
        if path == key:
            return node[key], len(path)
        if path.startswith(key + "."):
            value, consumed = _resolve(node[key], path[len(key) + 1 :])
            return value, len(key) + 1 + consumed
    raise KeyError(f"нет ключа {path.split('.')[0]!r}")


def _ru_float(value: float, digits: int) -> str:
    """Число в русской записи: запятая как десятичный разделитель."""
    quant = Decimal(1).scaleb(-digits)
    rounded = Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP)
    return f"{rounded:.{digits}f}".replace(".", ",")


def format_value(value, fmt: str) -> str:
    if fmt == "raw":
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)
    if fmt == "pp":
        return f"{_ru_float(float(value), 1)} п.п."
    if fmt == "pp100":
        return f"{_ru_float(float(value) * 100, 1)} п.п."
    if fmt == "pp2":
        return f"{_ru_float(float(value) * 100, 2)} п.п."
    if fmt == "sec":
        return f"{_ru_float(float(value), 2)} с"
    if fmt == "p1":
        return _ru_float(float(value), 1)
    if fmt == "p2":
        return _ru_float(float(value), 2)
    if fmt == "p3":
        return _ru_float(float(value), 3)
    if fmt == "pct":
        return f"{_ru_float(float(value) * 100, 2)} %"
    if fmt == "pct1":
        return f"{_ru_float(float(value) * 100, 1)} %"
    if fmt == "ci":
        if isinstance(value, dict):
            low, high = value.get("ci_low"), value.get("ci_high")
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            low, high = value
        else:
            return str(value)
        if low is None or high is None:
            return "—"
        return f"[{_ru_float(float(low), 4)}; {_ru_float(float(high), 4)}]"
    if fmt == "ci_pct":
        if isinstance(value, dict):
            low, high = value.get("ci_low"), value.get("ci_high")
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            low, high = value
        else:
            return str(value)
        if low is None or high is None:
            return "—"
        return f"[{_ru_float(float(low) * 100, 2)}; {_ru_float(float(high) * 100, 2)}] %"
    if isinstance(value, float):
        return _ru_float(value, 4)
    return str(value)


def load_facts(path: Path = FACTS_JSON) -> dict[str, dict]:
    """Загружает снимок реестра фактов, собранный sync.py."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("facts", {})


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registry_sha256(facts_dir: Path = FACTS_DIR) -> str:
    """Хэш всех facts/*.yaml: имена файлов и содержимое в отсортированном порядке."""
    digest = hashlib.sha256()
    for path in sorted(facts_dir.glob("*.yaml")):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def check_freshness(path: Path = FACTS_JSON) -> list[str]:
    """Проверяет, что facts.json собран из текущего реестра и текущих summary.json."""
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []

    recorded = payload.get("registry_sha256")
    current = registry_sha256()
    if recorded != current:
        problems.append("facts.json устарел: реестр facts/*.yaml изменился, запустите scripts/report/sync.py")

    for fact_id, fact in payload.get("facts", {}).items():
        source_path = fact.get("source_path")
        recorded_sha = fact.get("source_sha256")
        if not source_path or not recorded_sha:
            continue
        source = ROOT / source_path
        if not source.exists():
            problems.append(f"{fact_id}: нет источника {source_path}")
        elif sha256_file(source) != recorded_sha:
            problems.append(f"{fact_id}: {source_path} изменился, запустите scripts/report/sync.py")

    return problems


def render_text(text: str, cache: dict[str, dict], facts: dict[str, dict] | None = None) -> tuple[str, list[str]]:
    problems: list[str] = []
    facts = facts or {}

    def replace_fact(match: re.Match) -> str:
        fact_id = match.group("id").strip()
        fact = facts.get(fact_id)
        if fact is None:
            problems.append(f"нет факта {fact_id}")
            return match.group(0)
        if fact.get("status") == "blocked":
            problems.append(f"факт {fact_id} заблокирован: {fact.get('statement', '')}")
            return match.group(0)
        value = fact.get("resolved_value")
        if value is None:
            problems.append(f"у факта {fact_id} нет значения")
            return match.group(0)
        fmt = (match.group("fmt") or fact.get("format") or "p4").strip()
        return format_value(value, fmt)

    text = FACT_MARKER.sub(replace_fact, text)

    def replace(match: re.Match) -> str:
        raw_path = match.group("path").strip()
        fmt = (match.group("fmt") or "p4").strip()
        experiment_id, _, rest = raw_path.partition(".")
        if not rest:
            problems.append(f"нет пути после ID: {match.group(0)}")
            return match.group(0)
        if experiment_id not in cache:
            summary_path = find_summary(experiment_id)
            if summary_path is None:
                problems.append(f"нет summary.json для {experiment_id}")
                return match.group(0)
            cache[experiment_id] = json.loads(summary_path.read_text(encoding="utf-8"))
        try:
            value = resolve(cache[experiment_id], rest)
        except (KeyError, IndexError, ValueError) as error:
            problems.append(f"{experiment_id}: {rest} — {error}")
            return match.group(0)
        if value is None:
            problems.append(f"{experiment_id}: {rest} — значения нет")
            return match.group(0)
        return format_value(value, fmt)

    text = MARKER.sub(replace, text)
    text = text.replace("п.п..", "п.п.")
    return text, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="только проверить маркеры, не писать файлы")
    args = parser.parse_args()

    cache: dict[str, dict] = {}
    facts = load_facts()
    all_problems: list[str] = list(check_freshness())
    written: list[Path] = []

    if not facts and any(
        FACT_MARKER.search((REPORT_DIR / name).read_text(encoding="utf-8"))
        for name in SOURCES
        if (REPORT_DIR / name).exists()
    ):
        print("Нет docs/report/_generated/facts.json: сначала запустите scripts/report/sync.py", file=sys.stderr)

    for name in SOURCES:
        source = REPORT_DIR / name
        if not source.exists():
            continue
        text = source.read_text(encoding="utf-8")
        rendered, problems = render_text(text, cache, facts)
        all_problems += [f"{name}: {p}" for p in problems]
        for number, line in enumerate(rendered.splitlines(), start=1):
            if RESIDUAL_MARKER.search(line):
                all_problems.append(f"{name}:{number}: маркер не распознан — {line.strip()[:90]}")
        if args.check:
            continue
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        target = GENERATED_DIR / name
        target.write_text(rendered, encoding="utf-8")
        written.append(target)

    for path in written:
        print(f"записан: {path.relative_to(ROOT)}")
    if all_problems:
        print("\nНе подставлено:")
        for problem in all_problems:
            print(f"  - {problem}")
        print(f"\nВсего проблем: {len(all_problems)}")
        return 1
    print("\nВсе маркеры подставлены.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
