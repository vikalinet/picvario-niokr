"""Журнал расхождений между подсказкой конвейера и правкой оператора.

Требование заявки (стр. 14): «активное обучение: отбор трудных примеров и
полуавтоматическая разметка». Отбор трудных примеров реализован отдельно —
добычей по размеченной выборке. Здесь закрывается вторая половина: исправления
оператора не пропадают, а накапливаются.

**Почему это ценнее добычи скриптом.** Трудные негативы мы добываем прогоном по
размеченной выборке, считая ошибкой всё, что не совпало с чужой разметкой. Так
в негативы попало 17 % настоящих логотипов: эталонный набор отмечает не все
знаки в кадре, и верно найденный, но неотмеченный логотип засчитывался ошибкой.
Область, которую человек посмотрел и отверг, такого изъяна не имеет по
определению.

**Роды ошибок различаются намеренно.** Не найденный логотип, лишняя рамка,
неверно названный бренд и промах рамкой — это разные неполадки с разными
следствиями и разными способами устранения. Сводка, в которой они смешаны,
не говорит, что чинить.

Сопоставление подсказок с правкой ведётся по двум порогам. Совпадением
считается перекрытие не ниже 0,3 — при меньшем речь явно о разных объектах.
Внутри совпавших промахом рамки считается перекрытие ниже 0,5, поскольку
именно 0,5 принят критерием верности при оценке качества.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

# Ниже этого перекрытия подсказка и правка считаются разными объектами.
MATCH_IOU = 0.3
# Совпавшая, но неточная рамка. Порог тот же, что и критерий верности детекции.
PRECISE_IOU = 0.5

KINDS = ("missed", "spurious", "imprecise", "mislabelled")

KIND_NAMES = {
    "missed": "не нашёл",
    "spurious": "нашёл лишнее",
    "imprecise": "промахнулся рамкой",
    "mislabelled": "назвал чужим брендом",
}


def iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    """Перекрытие двух рамок в формате x, y, ширина, высота."""
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0
    overlap = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - overlap
    return overlap / union if union > 0 else 0.0


@dataclass
class Discrepancy:
    kind: str
    bbox: list[int]
    class_name: str = ""
    suggested_bbox: list[int] | None = None
    iou: float | None = None
    predicted: str = ""
    objectness: float | None = None


@dataclass
class CorrectionRecord:
    key: str
    at: str
    width: int
    height: int
    suggested: int
    confirmed: int
    discrepancies: list[Discrepancy] = field(default_factory=list)
    # Состав конвейера на момент разметки. Без него журнал бесполезен: ошибка
    # относится к определённой связке моделей и порогов, а они меняются.
    setup: dict = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        result = {kind: 0 for kind in KINDS}
        for item in self.discrepancies:
            result[item.kind] = result.get(item.kind, 0) + 1
        return result

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "at": self.at,
            "width": self.width,
            "height": self.height,
            "suggested": self.suggested,
            "confirmed": self.confirmed,
            "counts": self.counts(),
            "setup": self.setup,
            "discrepancies": [
                {k: v for k, v in asdict(item).items() if v not in (None, "")} for item in self.discrepancies
            ],
        }


def compare(
    suggestions: list[dict],
    corrected: list[dict],
    predictions: dict[int, tuple[str, float]] | None = None,
) -> list[Discrepancy]:
    """Расхождения между показанными подсказками и сохранённой разметкой.

    `suggestions` — области, показанные оператору: словари с ключами bbox и,
    необязательно, objectness. `corrected` — то, что оператор оставил: bbox и
    class_name. `predictions` — что сказала бы вторая ступень о рамке
    оператора под указанным номером; пары «бренд, отрыв». Без неё род ошибки
    «назвал чужим брендом» не определяется, поскольку подсказка первой ступени
    бренда не содержит.

    Сопоставление жадное по убыванию перекрытия: каждая подсказка закрывает не
    более одной правки. Простое сопоставление «каждый с каждым» приписало бы
    одной подсказке несколько правок и занизило число пропусков.
    """
    matched = _match(suggestions, corrected)
    used_suggestions = {si for _, si, _ in matched}
    used_corrections = {ci for _, _, ci in matched}

    found: list[Discrepancy] = []

    for overlap, si, ci in matched:
        box = corrected[ci]
        if overlap < PRECISE_IOU:
            found.append(
                Discrepancy(
                    kind="imprecise",
                    bbox=[int(v) for v in box["bbox"]],
                    suggested_bbox=[int(v) for v in suggestions[si]["bbox"]],
                    iou=round(overlap, 3),
                    class_name=box.get("class_name", ""),
                )
            )

    for ci, box in enumerate(corrected):
        if ci not in used_corrections:
            found.append(
                Discrepancy(
                    kind="missed",
                    bbox=[int(v) for v in box["bbox"]],
                    class_name=box.get("class_name", ""),
                )
            )

    for si, suggestion in enumerate(suggestions):
        if si not in used_suggestions:
            found.append(
                Discrepancy(
                    kind="spurious",
                    bbox=[int(v) for v in suggestion["bbox"]],
                    objectness=suggestion.get("objectness"),
                )
            )

    # Подсказка с названием (из галереи или по разметке набора) — тоже
    # предсказание бренда: если оператор название сменил, это ошибка названия.
    named = dict(predictions or {})
    for _, si, ci in matched:
        suggestion = suggestions[si]
        if suggestion.get("name_source") and ci not in named:
            named[ci] = (
                suggestion.get("class_name", ""),
                suggestion.get("name_score") or suggestion.get("score") or 0.0,
            )
    found.extend(_mislabelled(corrected, named))
    return found


def _match(suggestions: list[dict], corrected: list[dict]) -> list[tuple[float, int, int]]:
    """Жадные пары «подсказка — рамка оператора» по убыванию перекрытия."""
    pairs = sorted(
        (
            (iou(tuple(s["bbox"]), tuple(c["bbox"])), si, ci)
            for si, s in enumerate(suggestions)
            for ci, c in enumerate(corrected)
        ),
        key=lambda item: -item[0],
    )
    used_suggestions: set[int] = set()
    used_corrections: set[int] = set()
    matched: list[tuple[float, int, int]] = []
    for overlap, si, ci in pairs:
        if overlap < MATCH_IOU:
            break
        if si in used_suggestions or ci in used_corrections:
            continue
        used_suggestions.add(si)
        used_corrections.add(ci)
        matched.append((overlap, si, ci))
    return matched


def _mislabelled(corrected: list[dict], predictions: dict[int, tuple[str, float]]) -> list[Discrepancy]:
    """Рамки, которые вторая ступень назвала бы другим брендом, чем оператор."""
    found = []
    for ci, box in enumerate(corrected):
        guess = predictions.get(ci)
        if not guess:
            continue
        predicted, margin = guess
        expected = box.get("class_name", "")
        if predicted and expected and predicted != expected:
            found.append(
                Discrepancy(
                    kind="mislabelled",
                    bbox=[int(v) for v in box["bbox"]],
                    class_name=expected,
                    predicted=predicted,
                    iou=round(margin, 4),
                )
            )
    return found


class CorrectionLog:
    """Журнал на диске. Только дописывание: исправления — измерение во времени.

    Перезапись прежней записи по тому же кадру была бы ошибкой: оператор
    возвращается к кадру, и накопление правок по нему само по себе сведение
    о трудности кадра.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self.records: list[dict] = []
        self.pending: dict[str, dict] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self.records, self.pending = [], {}
            return
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.records = payload.get("records", [])
        self.pending = payload.get("pending_suggestions", {})

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "_о_журнале": (
                "Расхождения между подсказкой конвейера и правкой оператора. "
                "Требование заявки об активном обучении. Только дописывание; "
                "род ошибки: " + ", ".join(f"{k} — {v}" for k, v in KIND_NAMES.items())
            ),
            "records": self.records,
            # Последняя показанная подсказка по кадру. Хранится на диске, а не
            # в памяти процесса: между показом и сохранением сервис может быть
            # перезапущен, и тогда сравнивать было бы не с чем.
            "pending_suggestions": self.pending,
        }
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.path.parent, delete=False, suffix=".tmp"
        ) as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, indent=2))
            temporary = Path(handle.name)
        temporary.replace(self.path)

    def remember_suggestion(self, key: str, proposals: list[dict], setup: dict) -> None:
        self.pending[key] = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "proposals": proposals,
            "setup": setup,
        }
        self.save()

    def record(
        self,
        key: str,
        width: int,
        height: int,
        corrected: list[dict],
        predictions: dict[int, tuple[str, float]] | None = None,
    ) -> CorrectionRecord | None:
        """Сравнить правку с последней подсказкой и записать расхождения.

        Возвращает None, если подсказка по кадру не запрашивалась: оператор
        разметил кадр вручную, сравнивать не с чем, и выдумывать нечего.
        """
        shown = self.pending.pop(key, None)
        if shown is None:
            self.save()
            return None

        entry = CorrectionRecord(
            key=key,
            at=datetime.now(UTC).isoformat(timespec="seconds"),
            width=width,
            height=height,
            suggested=len(shown["proposals"]),
            confirmed=len(corrected),
            discrepancies=compare(shown["proposals"], corrected, predictions),
            setup=shown.get("setup", {}),
        )
        self.records.append(entry.to_dict())
        self.save()
        return entry

    def summary(self) -> dict:
        totals = {kind: 0 for kind in KINDS}
        suggested = confirmed = 0
        for item in self.records:
            for kind, count in item.get("counts", {}).items():
                totals[kind] = totals.get(kind, 0) + count
            suggested += item.get("suggested", 0)
            confirmed += item.get("confirmed", 0)
        errors = sum(totals.values())
        return {
            "кадров_размечено_с_подсказкой": len(self.records),
            "подсказано_областей": suggested,
            "подтверждено_областей": confirmed,
            "расхождений_всего": errors,
            "по_роду": {KIND_NAMES[k]: v for k, v in totals.items()},
            "доля_по_роду": (
                {KIND_NAMES[k]: round(v / errors, 3) for k, v in totals.items()} if errors else {}
            ),
            "ожидает_разметки": len(self.pending),
        }


__all__ = [
    "KINDS",
    "KIND_NAMES",
    "MATCH_IOU",
    "PRECISE_IOU",
    "CorrectionLog",
    "CorrectionRecord",
    "Discrepancy",
    "compare",
    "iou",
]
