"""Сборка снимка фактов и проверка отчёта на пробелы.

Реестр фактов — `facts/*.yaml`. Числа берутся из `summary.json` по
`value_ref: summary:<EXP>.<путь>`. Результат — `docs/report/_generated/facts.json`,
который читает `render.py`, и три человекочитаемых отчёта:

    RESULTS.md    — что подтверждено, что предварительно, что заблокировано
    GAPS.md       — чего не хватает до сборки отчёта
    CHANGELOG.md  — что изменилось с прошлого снимка

`--check` не пишет файлы и падает только на ошибках реестра. `--strict`
дополнительно падает на пробелах (blocked, разделы без фактов).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
FACTS_DIR = ROOT / "facts"
REPORT_DIR = ROOT / "docs" / "report"
GENERATED_DIR = REPORT_DIR / "_generated"
FACTS_JSON = GENERATED_DIR / "facts.json"
MAP_PATH = REPORT_DIR / "report_map.yaml"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import render  # noqa: E402
import report_map  # noqa: E402

VALID_STATUS = {"confirmed", "migrated", "preliminary", "planned", "blocked"}
VALID_KINDS = {
    "measurement",
    "target",
    "decision",
    "status",
    "risk",
    "dataset",
    "architecture",
    "requirement",
}
REQUIRED = ("id", "kind", "statement", "source", "status", "report_sections")
VALID_FORMATS = {"p4", "p3", "p2", "p1", "pct", "pct1", "pp", "pp2", "pp100", "sec", "ci", "ci_pct", "raw"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_registry(facts_dir: Path = FACTS_DIR) -> list[dict]:
    facts: list[dict] = []
    for path in sorted(facts_dir.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        if not isinstance(data, list):
            raise ValueError(f"{path}: ожидался список фактов")
        for item in data:
            if not isinstance(item, dict):
                raise ValueError(f"{path}: факт должен быть словарём")
            item["_file"] = path.name
            facts.append(item)
    return facts


def validate_registry(facts: list[dict]) -> list[str]:
    errors: list[str] = []
    seen: dict[str, str] = {}
    for fact in facts:
        fid = fact.get("id")
        where = f"{fact.get('_file', '?')}:{fid or '?'}"
        for field in REQUIRED:
            if field not in fact or fact[field] in (None, "", []):
                errors.append(f"{where}: нет поля {field}")
        if fid:
            if fid in seen:
                errors.append(f"{where}: повтор id (уже в {seen[fid]})")
            seen[fid] = fact.get("_file", "?")
        if fact.get("status") not in VALID_STATUS:
            errors.append(f"{where}: недопустимый статус {fact.get('status')!r}")
        if fact.get("kind") not in VALID_KINDS:
            errors.append(f"{where}: недопустимый тип {fact.get('kind')!r}")
        fmt = fact.get("format")
        if fmt is not None and fmt not in VALID_FORMATS:
            errors.append(f"{where}: недопустимый формат {fmt!r}")
        sections = fact.get("report_sections")
        if sections is not None and not isinstance(sections, list):
            errors.append(f"{where}: report_sections должен быть списком")
        if fact.get("status") in {"blocked", "planned"} and (
            fact.get("value") is not None or fact.get("value_ref")
        ):
            errors.append(f"{where}: у blocked/planned-факта не должно быть значения")
    return errors


def resolve_value_ref(ref: str) -> tuple[object, Path | None]:
    """Разрешает `summary:<EXP>.<путь>` через summary.json эксперимента."""
    if not ref.startswith("summary:"):
        raise ValueError(f"неизвестный тип ссылки: {ref}")
    body = ref[len("summary:") :]
    experiment_id, _, rest = body.partition(".")
    if not experiment_id or not rest:
        raise ValueError(f"ожидалось summary:<EXP>.<путь>, получено {ref!r}")
    summary_path = render.find_summary(experiment_id)
    if summary_path is None:
        raise FileNotFoundError(f"нет summary.json для {experiment_id}")
    document = json.loads(summary_path.read_text(encoding="utf-8"))
    value = render.resolve(document, rest)
    return value, summary_path


def build_payload(facts: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    """Возвращает снимок, ошибки разрешения и пробелы."""
    errors: list[dict] = []
    gaps: list[dict] = []
    resolved: dict[str, dict] = {}
    summary_hashes: dict[str, dict] = {}

    for fact in facts:
        item = dict(fact)
        item.pop("_file", None)
        item["file"] = fact.get("_file")
        item["resolved_value"] = None
        item["source_path"] = None
        item["source_sha256"] = None

        if fact.get("status") == "blocked":
            item["resolved"] = False
            gaps.append({"id": fact["id"], "reason": "blocked", "detail": fact.get("statement", "")})
        elif fact.get("status") == "planned":
            item["resolved"] = False
            gaps.append({"id": fact["id"], "reason": "planned", "detail": fact.get("statement", "")})
        elif fact.get("value_ref"):
            try:
                value, source_path = resolve_value_ref(fact["value_ref"])
            except (ValueError, FileNotFoundError, KeyError, IndexError) as error:
                errors.append(
                    {
                        "id": fact["id"],
                        "reason": "value_ref",
                        "detail": f"{fact['value_ref']} — {error}",
                    }
                )
                item["resolved"] = False
            else:
                item["resolved_value"] = value
                item["resolved"] = True
                if source_path is not None:
                    item["source_path"] = source_path.relative_to(ROOT).as_posix()
                    item["source_sha256"] = sha256_file(source_path)
                    summary_hashes[item["source_path"]] = {
                        "path": item["source_path"],
                        "sha256": item["source_sha256"],
                    }
        elif "value" in fact:
            item["resolved_value"] = fact["value"]
            item["resolved"] = True
        elif fact.get("kind") in {"measurement", "target"}:
            item["resolved"] = False
            gaps.append(
                {
                    "id": fact["id"],
                    "reason": "no_value",
                    "detail": "измерение или цель без value/value_ref",
                }
            )
        else:
            item["resolved"] = bool(fact.get("statement"))

        if not fact.get("report_sections"):
            gaps.append({"id": fact["id"], "reason": "no_section", "detail": "факт не привязан к разделу"})

        resolved[fact["id"]] = item

    return (
        {
            "created_at": now_iso(),
            "registry_sha256": render.registry_sha256(),
            "facts": resolved,
            "summary_hashes": dict(sorted(summary_hashes.items())),
        },
        errors,
        gaps,
    )


def load_map(path: Path = MAP_PATH) -> dict:
    if not path.exists():
        return {"documents": {}}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or not isinstance(data.get("documents", {}), dict):
        raise ValueError(f"{path}: ожидался словарь documents")
    return data


def check_map(payload: dict, map_data: dict) -> tuple[list[dict], list[dict]]:
    """Проверяет ссылки карты, существование разделов и разделы без фактов."""
    errors: list[dict] = []
    gaps: list[dict] = []
    known = set(payload["facts"])
    heading_cache: dict[str, set[str]] = {}

    for document, sections in map_data.get("documents", {}).items():
        if not isinstance(sections, list):
            errors.append({"id": document, "reason": "map", "detail": "разделы должны быть списком"})
            continue
        document_path = REPORT_DIR / document
        if not document_path.exists():
            gaps.append({"id": document, "reason": "map_doc", "detail": "документа нет в docs/report"})
        elif document not in heading_cache:
            heading_cache[document] = report_map.document_sections(document_path)
        for section in sections:
            if not isinstance(section, dict):
                errors.append({"id": document, "reason": "map", "detail": "раздел должен быть словарём"})
                continue
            name = section.get("section", "?")
            if (
                document in heading_cache
                and name not in report_map.SPECIAL_SECTIONS
                and name not in heading_cache[document]
            ):
                errors.append(
                    {
                        "id": f"{document}:{name}",
                        "reason": "map_section",
                        "detail": f"раздела нет среди заголовков {document}",
                    }
                )
            fact_ids = section.get("facts") or []
            if not fact_ids:
                gaps.append({"id": f"{document}:{name}", "reason": "empty_section", "detail": "раздел без фактов"})
            for fid in fact_ids:
                if fid not in known:
                    errors.append(
                        {
                            "id": f"{document}:{name}",
                            "reason": "map_fact",
                            "detail": f"в карте неизвестный факт {fid}",
                        }
                    )
    return errors, gaps


def fact_display(fact: dict) -> str:
    if fact.get("status") == "blocked":
        return "—"
    value = fact.get("resolved_value")
    if value is None:
        return "—"
    fmt = fact.get("format") or ("p4" if isinstance(value, (int, float)) else "raw")
    try:
        return render.format_value(value, fmt)
    except (TypeError, ValueError):
        return str(value)


def _escape(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def write_results(payload: dict, path: Path) -> None:
    facts = payload["facts"]
    by_domain: dict[str, list[dict]] = {}
    for fact in facts.values():
        domain = fact.get("file", "other").removesuffix(".yaml")
        by_domain.setdefault(domain, []).append(fact)

    lines = [
        "# Результаты и факты",
        "",
        f"Снимок: {payload['created_at']}.",
        "",
        "Таблица собрана из `facts/*.yaml`; числа — из `summary.json` по `value_ref`.",
        "Статус `migrated` означает, что результат получен в раннем контуре этого",
        "проекта и приведён с источником; `confirmed` — получен в текущем контуре.",
        "",
    ]
    titles = {"logos": "Логотипы", "faces": "Лица", "product": "Продукт", "legal": "Право"}
    for domain in sorted(by_domain):
        lines += [f"## {titles.get(domain, domain)}", ""]
        lines.append("| ID | Тип | Статус | Утверждение | Значение | Источник |")
        lines.append("|---|---|---|---|---:|---|")
        for fact in sorted(by_domain[domain], key=lambda item: item["id"]):
            lines.append(
                "| {id} | {kind} | {status} | {statement} | {value} | {source} |".format(
                    id=fact["id"],
                    kind=fact.get("kind", ""),
                    status=fact.get("status", ""),
                    statement=_escape(fact.get("statement", "")),
                    value=_escape(fact_display(fact)),
                    source=_escape(fact.get("source", "")),
                )
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def write_gaps(payload: dict, errors: list[dict], gaps: list[dict], path: Path) -> None:
    facts = payload["facts"]
    blocked = [fact for fact in facts.values() if fact.get("status") == "blocked"]
    planned = [fact for fact in facts.values() if fact.get("status") == "planned"]
    unresolved = [fact for fact in facts.values() if fact.get("value_ref") and not fact.get("resolved")]
    no_section = [fact for fact in facts.values() if not fact.get("report_sections")]

    lines = [
        "# Пробелы отчёта",
        "",
        f"Снимок: {payload['created_at']}.",
        "",
        "Это список того, чего не хватает до сборки отчёта. `blocked` — не ошибка:",
        "это место, где нельзя писать утверждение без договора, данных или прогона.",
        "`planned` — запланированный полный перепрогон; перенесённые результаты",
        "пока используются в отчёте.",
        "",
        "## Ошибки реестра",
        "",
    ]
    if errors:
        for item in errors:
            if isinstance(item, str):
                lines.append(f"- {item}")
            else:
                lines.append(f"- **{item['id']}** — {item['reason']}: {item['detail']}")
    else:
        lines.append("Ошибок нет.")

    lines += ["", "## Заблокированные факты", ""]
    if blocked:
        for fact in sorted(blocked, key=lambda item: item["id"]):
            lines.append(f"- **{fact['id']}** — {fact.get('statement', '')}")
    else:
        lines.append("Нет.")

    lines += ["", "## Плановые перепрогоны", ""]
    if planned:
        for fact in sorted(planned, key=lambda item: item["id"]):
            lines.append(f"- **{fact['id']}** — {fact.get('statement', '')}")
    else:
        lines.append("Нет.")

    lines += ["", "## Неразрешённые значения", ""]
    if unresolved:
        for fact in sorted(unresolved, key=lambda item: item["id"]):
            lines.append(f"- **{fact['id']}** — {fact.get('value_ref', '')}")
    else:
        lines.append("Нет.")

    lines += ["", "## Факты без раздела", ""]
    if no_section:
        for fact in sorted(no_section, key=lambda item: item["id"]):
            lines.append(f"- **{fact['id']}** — {fact.get('statement', '')}")
    else:
        lines.append("Нет.")

    section_gaps = [item for item in gaps if item["reason"] in {"empty_section", "map_doc"}]
    lines += ["", "## Разделы карты", ""]
    if section_gaps:
        for item in section_gaps:
            lines.append(f"- **{item['id']}** — {item['detail']}")
    else:
        lines.append("Все разделы карты имеют факты.")

    lines += ["", "## Итог", ""]
    lines.append(f"- фактов: {len(facts)}")
    lines.append(f"- подтверждено: {sum(1 for f in facts.values() if f.get('status') == 'confirmed')}")
    lines.append(f"- предварительно: {sum(1 for f in facts.values() if f.get('status') == 'preliminary')}")
    lines.append(f"- перенесено: {sum(1 for f in facts.values() if f.get('status') == 'migrated')}")
    lines.append(f"- плановый перепрогон: {len(planned)}")
    lines.append(f"- заблокировано: {len(blocked)}")
    lines.append(f"- ошибок: {len(errors)}")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def write_changelog(previous: dict | None, payload: dict, path: Path) -> None:
    lines = ["# Изменения реестра фактов", "", f"Снимок: {payload['created_at']}.", ""]
    if not previous:
        lines.append("Первый снимок реестра.")
        path.write_text("\n".join(lines), encoding="utf-8")
        return

    old = previous.get("facts", {})
    new = payload.get("facts", {})
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    changed = []
    for fid in sorted(set(old) & set(new)):
        old_fact, new_fact = old[fid], new[fid]
        if old_fact.get("resolved_value") != new_fact.get("resolved_value"):
            changed.append((fid, old_fact.get("resolved_value"), new_fact.get("resolved_value")))
        elif old_fact.get("status") != new_fact.get("status"):
            changed.append((fid, f"статус {old_fact.get('status')}", f"статус {new_fact.get('status')}"))

    lines += ["## Добавлено", ""]
    lines += [f"- {fid}" for fid in added] or ["Нет."]
    lines += ["", "## Удалено", ""]
    lines += [f"- {fid}" for fid in removed] or ["Нет."]
    lines += ["", "## Изменено", ""]
    if changed:
        for fid, before, after in changed:
            lines.append(f"- **{fid}**: {before} → {after}")
    else:
        lines.append("Нет.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="не писать файлы, только проверить")
    parser.add_argument("--strict", action="store_true", help="падать и на пробелах, не только на ошибках")
    args = parser.parse_args()

    facts = load_registry()
    errors = validate_registry(facts)
    payload, resolve_errors, gaps = build_payload(facts)
    errors += resolve_errors

    map_data = load_map()
    map_errors, map_gaps = check_map(payload, map_data)
    errors += map_errors
    gaps += map_gaps

    expected_map = report_map.render_map(report_map.collect_map())
    if not MAP_PATH.exists():
        errors.append(
            {
                "id": MAP_PATH.name,
                "reason": "map_missing",
                "detail": "нет карты: запустите scripts/report/make_report_map.py",
            }
        )
    elif MAP_PATH.read_text(encoding="utf-8") != expected_map:
        errors.append(
            {
                "id": MAP_PATH.name,
                "reason": "map_stale",
                "detail": "карта устарела: запустите scripts/report/make_report_map.py",
            }
        )

    if not args.check:
        GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        previous = json.loads(FACTS_JSON.read_text(encoding="utf-8")) if FACTS_JSON.exists() else None
        FACTS_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        write_results(payload, GENERATED_DIR / "RESULTS.md")
        write_gaps(payload, errors, gaps, GENERATED_DIR / "GAPS.md")
        write_changelog(previous, payload, GENERATED_DIR / "CHANGELOG.md")
        print(f"записан: {FACTS_JSON.relative_to(ROOT)}")
        print(f"записан: {(GENERATED_DIR / 'RESULTS.md').relative_to(ROOT)}")
        print(f"записан: {(GENERATED_DIR / 'GAPS.md').relative_to(ROOT)}")
        print(f"записан: {(GENERATED_DIR / 'CHANGELOG.md').relative_to(ROOT)}")

    confirmed = sum(1 for fact in payload["facts"].values() if fact.get("status") == "confirmed")
    blocked = sum(1 for fact in payload["facts"].values() if fact.get("status") == "blocked")
    planned = sum(1 for fact in payload["facts"].values() if fact.get("status") == "planned")
    print(f"\nФактов: {len(payload['facts'])}, confirmed: {confirmed}, blocked: {blocked}, planned: {planned}")
    print(f"Ошибок: {len(errors)}, пробелов: {len(gaps)}")

    if errors:
        for item in errors:
            print(f"  - {item['id']}: {item['reason']} — {item['detail']}")
    if args.check:
        for item in gaps:
            print(f"  пробел: {item['id']} — {item['reason']}: {item['detail']}")

    if errors:
        return 1
    if args.strict and gaps:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
