"""Словарь брендов: варианты исполнения, синонимы, запретные сочетания.

Требование заявки (стр. 14 и 16): «ведение словаря брендов/вариантов исполнения,
синонимов и запретных сочетаний»; в составе входных данных — «класс-маппинг:
CSV/JSON (ID класса, наименование, запрещённые сочетания, варианты исполнения)»,
с уникальными идентификаторами и родитель-дочерними связями.

**Зачем это понадобилось.** Один бренд нередко представлен несколькими классами:
символьный знак, словесный знак, историческое начертание. В применяемом
эталонном наборе таких брендов 52 из 296, и приходится на них 108 классов из
352, то есть почти треть. Без сведения вариантов в бренд отчёт по экспозиции
делится между ними: у Heineken надвое, у Adidas натрое.

**Почему сведение выполняется до накопления, а не после.** Складывать
длительности готовых записей нельзя: в кадре, где виден и символ, и надпись,
бренд присутствует один раз, а сложение засчитало бы его дважды. Поэтому
накопитель экспозиции получает функцию приведения и сводит классы к бренду
при разборе каждого кадра.

Модуль намеренно обходится без сторонних зависимостей: словарь читается и при
сборке отчёта, и в проверках, где ни torch, ни веса моделей не нужны.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent.parent / "config" / "brands.json"


def config_path() -> Path:
    """Путь к словарю.

    Переменная окружения нужна двум разным потребителям. При развёртывании
    словарь правится оператором и должен лежать вне образа, рядом с прочим
    изменяемым состоянием. В проверках же он подменяется временным файлом:
    иначе проверка правки через API затёрла бы рабочий словарь на диске.
    """
    override = os.environ.get("LOGO_BRANDS_CONFIG")
    return Path(override) if override else DEFAULT_CONFIG


# Раскладка клавиатуры: в Picvario ищут и по-русски, и по-английски, причём
# нередко вслепую не той раскладкой. Приведение дешёвое, а промахов снимает много.
_LAYOUT = str.maketrans(
    "йцукенгшщзхъфывапролджэячсмитьбю",
    "qwertyuiop[]asdfghjkl;'zxcvbnm,.",
)


def _normalize(value: str) -> str:
    """Приведение к виду, в котором сравниваются названия и синонимы.

    Регистр, пробелы, дефисы и подчёркивания различий не несут: «Coca-Cola»,
    «coca cola» и «coca_cola» суть одно.
    """
    return re.sub(r"[\s_\-]+", "", value.strip().lower())


@dataclass(frozen=True)
class Brand:
    id: str
    name: str
    classes: tuple[str, ...]
    synonyms: tuple[str, ...] = ()
    forbidden_with: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "название": self.name,
            "классы": list(self.classes),
            "синонимы": list(self.synonyms),
            "запретные_сочетания": list(self.forbidden_with),
        }


class BrandDictionaryError(ValueError):
    """Словарь противоречив. Поднимается при загрузке, а не при обращении.

    Ошибка в словаре иначе проявилась бы молча: класс достался бы одному из
    двух брендов, и отчёт по второму оказался бы занижен без единого признака
    неполадки. Ровно эту беду словарь и призван устранить.
    """


@dataclass
class BrandDictionary:
    brands: dict[str, Brand] = field(default_factory=dict)
    _by_class: dict[str, str] = field(default_factory=dict, repr=False)
    _by_alias: dict[str, str] = field(default_factory=dict, repr=False)

    # ---- построение -----------------------------------------------------

    @classmethod
    def from_payload(cls, payload: dict) -> BrandDictionary:
        dictionary = cls()
        for item in payload.get("бренды", []):
            brand = Brand(
                id=str(item["id"]),
                name=str(item.get("название") or item["id"]),
                classes=tuple(item.get("классы", ())),
                synonyms=tuple(item.get("синонимы", ())),
                forbidden_with=tuple(item.get("запретные_сочетания", ())),
            )
            dictionary._add(brand)
        dictionary._check_forbidden_refs()
        return dictionary

    @classmethod
    def load(cls, path: Path | None = None) -> BrandDictionary:
        target = path or config_path()
        if not target.exists():
            # Отсутствие словаря — не отказ: сервис работает, просто варианты
            # не сводятся. Так ведёт себя и установка, где словарь ещё не завели.
            return cls()
        return cls.from_payload(json.loads(target.read_text(encoding="utf-8")))

    def _add(self, brand: Brand) -> None:
        if brand.id in self.brands:
            raise BrandDictionaryError(f"повторяющийся идентификатор бренда: {brand.id}")
        self.brands[brand.id] = brand
        for class_name in brand.classes:
            key = _normalize(class_name)
            if key in self._by_class and self._by_class[key] != brand.id:
                raise BrandDictionaryError(
                    f"класс «{class_name}» отнесён сразу к двум брендам: {self._by_class[key]} и {brand.id}"
                )
            self._by_class[key] = brand.id
        for alias in (brand.id, brand.name, *brand.synonyms, *brand.classes):
            self._by_alias.setdefault(_normalize(alias), brand.id)

    def _check_forbidden_refs(self) -> None:
        for brand in self.brands.values():
            for other in brand.forbidden_with:
                if other not in self.brands:
                    raise BrandDictionaryError(
                        f"бренд {brand.id}: запретное сочетание ссылается на неизвестный бренд «{other}»"
                    )

    # ---- обращение ------------------------------------------------------

    def brand_for(self, class_name: str) -> Brand | None:
        """Бренд, которому принадлежит класс, либо None, если класс не описан."""
        brand_id = self._by_class.get(_normalize(class_name))
        return self.brands.get(brand_id) if brand_id else None

    def resolve(self, class_name: str) -> tuple[str, str]:
        """Идентификатор и название бренда для класса.

        Незнакомый класс возвращается самим собой. Это осознанный выбор:
        словарь ведётся вручную и всегда будет отставать от галереи, а молча
        терять незнакомый бренд из отчёта недопустимо.
        """
        brand = self.brand_for(class_name)
        return (brand.id, brand.name) if brand else (class_name, class_name)

    def find(self, query: str) -> Brand | None:
        """Поиск бренда по названию, синониму, идентификатору или имени класса.

        Пробуется также смена раскладки клавиатуры: «Ыршдд» вместо «Shell»
        встречается чаще, чем хотелось бы.
        """
        key = _normalize(query)
        for candidate in (key, key.translate(_LAYOUT)):
            brand_id = self._by_alias.get(candidate)
            if brand_id:
                return self.brands[brand_id]
        return None

    def forbidden_pairs(self, brand_ids) -> list[tuple[str, str]]:
        """Пары из числа встреченных брендов, объявленные несочетаемыми.

        ВНИМАНИЕ: толкование требования. Заявка называет «запретные сочетания»
        одним словом и нигде их не раскрывает; принято толкование «пары
        брендов, совместное появление которых в материале подлежит пометке».
        Вопрос направлен заказчику; при ином ответе меняется смысл, но не
        устройство словаря.
        """
        present = list(dict.fromkeys(brand_ids))
        pairs = []
        for index, first in enumerate(present):
            brand = self.brands.get(first)
            if not brand:
                continue
            for second in present[index + 1 :]:
                if second in brand.forbidden_with:
                    pairs.append((first, second))
        return pairs

    # ---- изменение ------------------------------------------------------

    def upsert(self, brand: Brand) -> None:
        """Добавить или заменить бренд с проверкой целостности.

        Проверка выполняется на копии: при отказе словарь остаётся прежним,
        а не полуизменённым.
        """
        payload = {
            "бренды": [b.as_dict() for b in self.brands.values() if b.id != brand.id] + [brand.as_dict()]
        }
        replacement = BrandDictionary.from_payload(payload)
        self.brands = replacement.brands
        self._by_class = replacement._by_class
        self._by_alias = replacement._by_alias

    def remove(self, brand_id: str) -> bool:
        if brand_id not in self.brands:
            return False
        payload = {"бренды": [b.as_dict() for b in self.brands.values() if b.id != brand_id]}
        # Ссылки на удаляемый бренд в запретных сочетаниях надо снять, иначе
        # словарь станет противоречивым.
        for item in payload["бренды"]:
            item["запретные_сочетания"] = [
                other for other in item["запретные_сочетания"] if other != brand_id
            ]
        replacement = BrandDictionary.from_payload(payload)
        self.brands = replacement.brands
        self._by_class = replacement._by_class
        self._by_alias = replacement._by_alias
        return True

    def as_payload(self, note: str = "") -> dict:
        payload: dict = {}
        if note:
            payload["_о_словаре"] = note
        payload["бренды"] = [b.as_dict() for b in self.brands.values()]
        return payload

    def save(self, path: Path | None = None, note: str = "") -> None:
        target = path or config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.as_payload(note), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
