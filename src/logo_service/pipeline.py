"""Сборка ступеней в рабочий конвейер: предложения регионов → сопоставление с галереей.

Модели загружаются лениво, при первом обращении: импорт модуля и запуск API не
должны тянуть за собой полтора гигабайта весов.
"""

from __future__ import annotations

import os
import random
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image

from logo_service.detector.owlvit_proposals import DEFAULT_MAX_AREA_FRACTION, OwlVitProposer
from logo_service.embedder.clip_gallery import BACKGROUND_CLASS, ENCODERS, ClipGallery, Match
from logo_service.presets import load_presets, resolve_preset
from logo_service.store import store
from logo_service.synth import onboarding
from logo_service.synth.generator import flatten_on_neutral

# Веса дообученного детектора первой ступени. Путь — из окружения: файл весит
# сотни мегабайт, и копировать его под постоянное имя ради запуска незачем.
STAGE1_WEIGHTS = Path(
    os.environ.get("LOGO_STAGE1_WEIGHTS") or Path(__file__).resolve().parents[2] / "models" / "stage1.pt"
)
# Негативы хранятся по кодировщику: их отбор идёт по логотипности, а её шкала у
# каждой модели своя. Общий каталог означал бы, что после смены кодировщика в
# фоновый класс попадут вырезы, отобранные по чужой мерке.
NEGATIVES_ROOT = Path(__file__).resolve().parents[2] / "data" / "negatives"
# Калибровки уверенности для объединения детекторов (scripts/exp/calibrate_detectors.py):
# calibration_owlvit.json и calibration_finetuned.json в одном каталоге.
CALIBRATION_DIR = Path(
    os.environ.get("LOGO_CALIBRATION_DIR") or Path(__file__).resolve().parents[2] / "models" / "calibration"
)
# Кодировщик второй ступени вместо указанного в config/presets.json — каталог
# дообученной модели (scripts/exp/finetune_encoder.py). Только для исследования:
# дообучен на QMUL-OpenLogo (некоммерческая лицензия).
ENCODER_OVERRIDE = os.environ.get("LOGO_ENCODER") or ""
# Кодировщик для исследовательского сравнения с дообученным. LOGO_ENCODER —
# основной кодировщик сервиса; если он уже указывает на дообученные веса,
# сравнение берёт их отсюда. Отдельная переменная нужна, когда сервис работает
# на базовом SigLIP, а дообученный хочется показать рядом.
BASE_ENCODER = "siglip"
FINETUNED_ENCODER = os.environ.get("LOGO_FINETUNED_ENCODER") or (
    ENCODER_OVERRIDE if ENCODER_OVERRIDE and ENCODER_OVERRIDE != BASE_ENCODER else ""
)
# Правило текста зафиксировано по experiments/2026-10-11_brand_text: название +
# описание, вес 3. Это исследовательская опция, а не режим по умолчанию: AP50
# от текста почти не растёт, ложные срабатывания могут вырасти.
TEXT_WEIGHT = 3.0
TEXT_MODE = "both"


def comparison_encoder_name(kind: str) -> str:
    """Имя кодировщика для сравнения: базовый SigLIP или дообученный."""
    if kind == "base":
        return BASE_ENCODER
    if kind == "finetuned":
        if not FINETUNED_ENCODER:
            raise FileNotFoundError(
                "Не задан путь к дообученному кодировщику: укажите LOGO_FINETUNED_ENCODER "
                "или запустите сервис с LOGO_ENCODER."
            )
        return FINETUNED_ENCODER
    raise KeyError(f"Неизвестный кодировщик сравнения '{kind}'. Доступны: base, finetuned")


def negatives_dir(encoder: str) -> Path:
    return NEGATIVES_ROOT / encoder


DETECTORS = ("owlvit", "owlv2", "finetuned", "ensemble")

# Для выбора детектора в демонстрационном интерфейсе: что показывать рядом с
# названием. Дообученный — результат исследования: обучен на QMUL-OpenLogo с
# лицензией «только некоммерческое исследование», в поставку не входит.
DETECTOR_INFO = {
    "owlvit": {
        "название": "OWL-ViT (как в поставке)",
        "пояснение": "Детектор с открытым словарём, Apache 2.0. Полнота первой ступени 0,687, "
        "0,18 с на кадр на A10.",
        "исследование": False,
    },
    "owlv2": {
        "название": "OWLv2 (точнее, медленнее)",
        "пояснение": "Apache 2.0. Полнота первой ступени выше, но в 3,4–7 раз медленнее: для видео "
        "не годится.",
        "исследование": False,
    },
    "finetuned": {
        "название": "Дообученный на QMUL (исследование)",
        "пояснение": "Faster R-CNN, дообученный на обучающей части QMUL-OpenLogo. Полнота первой "
        "ступени 0,863 против 0,687 у OWL-ViT, на мелких 0,704 против 0,415; 0,11 с на кадр на "
        "A10. Только для исследования: лицензия данных — некоммерческая, в поставку не входит.",
        "исследование": True,
    },
    "ensemble": {
        "название": "Объединение OWL-ViT + дообученный (исследование)",
        "пояснение": "Предложения обоих детекторов, слитые WBF после калибровки уверенности. На "
        "брендах, которых детектор не видел: AP50 52,6 % с зафиксированным правилом оценки против "
        "49,1 % у одного OWL-ViT с тем же правилом (45,5 % без правила), 0,27 с на кадр на A10. "
        "Только для исследования (веса дообученного — QMUL).",
        "исследование": True,
    },
}


def detector_available(name: str) -> bool:
    if name == "ensemble":
        return STAGE1_WEIGHTS.exists() and all(
            (CALIBRATION_DIR / f"calibration_{part}.json").exists() for part in ("owlvit", "finetuned")
        )
    return name != "finetuned" or STAGE1_WEIGHTS.exists()


# Для выбора кодировщика в демонстрационном интерфейсе — вторая ступень,
# сравнение вырезов с эталонами галереи. В отличие от детектора, переключение
# ещё и заново регистрирует все текущие бренды (их эмбеддинги зависят от
# модели) — см. LogoPipeline.set_encoder.
ENCODER_INFO = {
    "clip": {
        "название": "CLIP (прежний)",
        "пояснение": "openai/clip-vit-base-patch32. Пороги откалиброваны.",
    },
    "clip_large": {
        "название": "CLIP, крупная модель",
        "пояснение": "openai/clip-vit-large-patch14. Точнее малого CLIP, но пороги под него не "
        "откалиброваны — пресеты откажут (KeyError), пока калибровка не сделана.",
    },
    "siglip": {
        "название": "SigLIP (сейчас в поставке)",
        "пояснение": "google/siglip-base-patch16-224. Равен крупному CLIP по второй ступени, выше по "
        "сквозному mAP и втрое дешевле. Пороги откалиброваны.",
    },
}


def encoder_calibrated(name: str) -> bool:
    """Есть ли у этого кодировщика пороги во всех ПОСТАВОЧНЫХ режимах (recall/
    balanced/precision). Исследовательские (research_*) — собственный показ
    результатов НИОКР на SigLIP, порогов для других кодировщиков там осознанно
    нет и не будет; их отсутствие не делает кодировщик непригодным для обычной
    работы, поэтому в проверку не входят."""
    presets = load_presets().get("presets", {})
    delivered = {key: preset for key, preset in presets.items() if not key.startswith("research_")}
    return bool(delivered) and all(name in preset.get("by_encoder", {}) for preset in delivered.values())


def load_calibrations():
    import json

    from logo_service.detector.ensemble_proposals import Calibration

    calibrations = []
    for part in ("owlvit", "finetuned"):
        data = json.loads((CALIBRATION_DIR / f"calibration_{part}.json").read_text(encoding="utf-8"))
        calibrations.append(Calibration(**{key: data[key] for key in ("a", "b", "prior")}))
    return calibrations


def build_proposer(detector: str = "owlvit", max_area_fraction: float | None = None):
    """Первая ступень конвейера. Выбор задаётся явно, а не угадывается.

    Прежде действовал режим auto: при наличии весов в models/ подставлялся
    дообученный детектор. От него пришлось отказаться — дообучение проверено
    двумя обучениями и отклонено, и «улучшение, включающееся появлением файла»
    превратилось в ловушку: положенный обратно файл молча ухудшил бы первую
    ступень, не вызвав никакой ошибки.

    Варианты и их цена измерены на 1200 реальных кадрах:

      owlvit     полнота предложений 0,687, 0,203 с/кадр вместе со ступенью 2
      owlv2      0,737, 0,693 с/кадр — лучше во всех рабочих точках, но втрое
                 дороже; при такой цене требование ТЗ по видео недостижимо
      finetuned  0,630 в конвейере — отклонён по качеству

    max_area_fraction — верхний предел площади предложения (доля кадра), общий
    для всех детекторов: фильтр размера у них один, чтобы сравнение оставалось
    сравнением при прочих равных. None — константа по умолчанию; поставка
    задаёт 0,9 в config/presets.json (experiments/2026-11-03_max_area_fraction:
    +3,13 п.п. mAP на новых брендах LogoDet-3K).
    """
    if max_area_fraction is None:
        max_area_fraction = DEFAULT_MAX_AREA_FRACTION
    if detector == "finetuned":
        if not STAGE1_WEIGHTS.exists():
            raise FileNotFoundError(f"Не найдены веса первой ступени: {STAGE1_WEIGHTS}")
        from logo_service.detector.finetuned_proposals import FinetunedProposer

        return FinetunedProposer(STAGE1_WEIGHTS, max_area_fraction=max_area_fraction)
    if detector == "ensemble":
        if not detector_available("ensemble"):
            raise FileNotFoundError(
                f"Для объединения нужны веса {STAGE1_WEIGHTS} и калибровки в {CALIBRATION_DIR}"
            )
        from logo_service.detector.ensemble_proposals import EnsembleProposer
        from logo_service.detector.finetuned_proposals import FinetunedProposer

        return EnsembleProposer(
            [
                OwlVitProposer(max_area_fraction=max_area_fraction),
                FinetunedProposer(STAGE1_WEIGHTS, max_area_fraction=max_area_fraction),
            ],
            load_calibrations(),
            "wbf",
        )
    if detector == "owlv2":
        from logo_service.detector.owlv2_proposals import Owlv2Proposer

        return Owlv2Proposer(max_area_fraction=max_area_fraction)
    if detector != "owlvit":
        raise KeyError(f"Неизвестный детектор '{detector}'. Доступны: {', '.join(DETECTORS)}")
    return OwlVitProposer(max_area_fraction=max_area_fraction)


CONTAINMENT_THRESHOLD = 0.7


def suppress_contained(
    detections: list[PipelineDetection], threshold: float = CONTAINMENT_THRESHOLD
) -> list[PipelineDetection]:
    """Убирает детекции того же бренда, вложенные в более уверенную.

    Подавление немаксимумов на первой ступени работает по IoU и вложенные рамки
    не убирает: у области, целиком лежащей внутри большей, пересечение мало по
    отношению к объединению. На кадре это выглядит как несколько рамок вокруг
    одного логотипа — его части, он сам и участок вокруг него.

    Здесь мера другая: доля меньшей рамки, попавшая внутрь большей. Если логотип
    и правда один, лишние рамки вокруг него исчезают; два одинаковых логотипа в
    разных местах кадра сохраняются оба, поскольку не вложены друг в друга.

    Ожидается список, упорядоченный по убыванию оценки.
    """
    kept: list[PipelineDetection] = []
    for detection in detections:
        x, y, w, h = detection.bbox
        area = w * h
        if area <= 0:
            continue

        contained = False
        for other in kept:
            if other.class_name != detection.class_name:
                continue
            ox, oy, ow, oh = other.bbox
            inter_w = max(0, min(x + w, ox + ow) - max(x, ox))
            inter_h = max(0, min(y + h, oy + oh) - max(y, oy))
            smaller = min(area, ow * oh)
            if smaller > 0 and (inter_w * inter_h) / smaller >= threshold:
                contained = True
                break
        if not contained:
            kept.append(detection)
    return kept


def suppress_predictions(
    predictions: list[dict], threshold: float = CONTAINMENT_THRESHOLD
) -> list[dict]:
    """Убирает предсказания того же бренда, вложенные в более уверенное.

    Аналог suppress_contained, но работает со словарями из
    run_experiment_real.py (ключи "bbox", "class_name", "score").
    Ожидается список, упорядоченный по убыванию оценки.
    """
    kept: list[dict] = []
    for pred in predictions:
        x, y, w, h = pred["bbox"]
        area = w * h
        if area <= 0:
            continue
        contained = False
        for other in kept:
            if other["class_name"] != pred["class_name"]:
                continue
            ox, oy, ow, oh = other["bbox"]
            inter_w = max(0, min(x + w, ox + ow) - max(x, ox))
            inter_h = max(0, min(y + h, oy + oh) - max(y, oy))
            smaller = min(area, ow * oh)
            if smaller > 0 and (inter_w * inter_h) / smaller >= threshold:
                contained = True
                break
        if not contained:
            kept.append(pred)
    return kept


def expand_box(image: Image.Image, bbox: tuple[int, int, int, int], scale: float) -> Image.Image:
    """Вырез, расширенный вокруг своего центра и обрезанный по краю кадра.

    У края кадра расширение выходит несимметричным — так и должно быть:
    добавить окружения там, где его нет, невозможно.
    """
    x, y, w, h = bbox
    # Округление, а не отбрасывание: 1,4 − 1,0 в двоичной дроби чуть меньше
    # 0,4, и отбрасывание давало бы 19 пикселей вместо 20 — расширение выходило
    # бы меньше заказанного тем чаще, чем круглее число масштаба.
    grow_x = round(w * (scale - 1.0) / 2)
    grow_y = round(h * (scale - 1.0) / 2)
    left = max(0, x - grow_x)
    top = max(0, y - grow_y)
    right = min(image.width, x + w + grow_x)
    bottom = min(image.height, y + h + grow_y)
    return image.crop((left, top, right, bottom))


def vote(flat: list[Match], count: int, scales: int) -> list[tuple[Match, float]]:
    """Сведение ответов по нескольким масштабам выреза в один с долей согласия.

    Приём взят из работы Шульгина и Макарова, где увеличение выреза с
    голосованием снизило долю ложных срабатываний на 30 % без потери верных.
    Основание содержательное: настоящий логотип опознаётся одинаково при разном
    захвате окружения, тогда как фоновая область при сдвиге границ меняет свой
    ближайший класс.

    ОТКЛОНЁН ПО ИЗМЕРЕНИЮ (scripts/run_experiment_real.py --tta-scales
    1.0,1.1,1.2,1.25, 600 кадров, 1101 объект): предсказаний стало больше на 40,
    из них верных 9 и ложных 31 — то есть отношение переворачивается, доля
    ложных срабатываний растёт с 54,4 % до 55,3 %, а не падает на 30 п.п., как
    заявлено в источнике. mAP не меняется (0,3541 → 0,3553, в пределах шума), а
    цена кадра растёт в 2,6 раза (2,38 → 6,13 с). Числа — в
    data/results/summary_tta_base.json и summary_tta_on.json.

    Причина, по всей видимости, устройственная, как и с ансамблем подсказок:
    несогласие между масштабами у нас плохо отделяет фон от логотипа, поскольку
    SigLIP уже устойчив к небольшому расширению выреза — оба класса область
    в среднем не меняют. Порог согласия ниже 0,75 здесь не перебирался
    систематически; резкое его снижение способно сработать иначе, но это
    отдельное измерение, а не довод в пользу нынешнего кода.

    Механизм оставлен в рабочем состоянии и включается через preset["tta_scales"]
    (по умолчанию выключен, пустой список), а не удалён: код нужен, если приём
    решат перепроверить на другом пороге согласия или другом кодировщике.

    На вход подаётся один плоский список ответов галереи, уложенный по
    масштабам: сперва все области первого масштаба, затем второго и так далее.
    Кодировать их следует одной партией — раздельные вызовы стоили бы столько
    же по вычислениям, но вчетверо больше по накладным расходам.

    Величины победившего класса усредняются только по согласным голосам:
    примешивать сюда близость к другому бренду значило бы занижать её тем
    сильнее, чем неувереннее был разошедшийся масштаб.

    Функция вынесена из конвейера, чтобы замер шёл ровно тем же кодом, что и
    служба: расхождение между ними однажды уже дало бы число, к поставке не
    относящееся.
    """
    per_scale = [flat[i * count : (i + 1) * count] for i in range(scales)]
    consensus = []
    for index in range(count):
        votes = [per_scale[s][index] for s in range(scales)]
        winner, hits = Counter(v.class_name for v in votes).most_common(1)[0]
        agreeing = [v for v in votes if v.class_name == winner]
        consensus.append(
            (
                Match(
                    class_name=winner,
                    similarity=sum(v.similarity for v in agreeing) / len(agreeing),
                    margin=sum(v.margin for v in agreeing) / len(agreeing),
                    logoness=sum(v.logoness for v in agreeing) / len(agreeing),
                ),
                hits / scales,
            )
        )
    return consensus


@dataclass
class PipelineDetection:
    class_name: str
    bbox: tuple[int, int, int, int]
    score: float
    margin: float = 0.0
    # Близость к названию бренда (текстовый признак) — только в режимах с
    # правилом оценки; для показа и разбора.
    text_score: float | None = None


@dataclass(frozen=True)
class DetectionSettings:
    """Пороги и правила одного прогона, снятые с разрешённого пресета.

    Раньше эти значения жили только в полях LogoPipeline, и это мешало
    прогнать один кадр через несколько режимов: смена полей — это смена
    состояния всего сервиса. Настройки прогона вынесены отдельно; текущий
    режим по-прежнему хранится в полях для совместимости со скриптами и
    тестами.
    """

    top_k: int = 10
    score_threshold: float = 0.80
    margin_threshold: float = 0.0
    logoness_threshold: float = 0.0
    background_prototypes: int = 0
    tta_scales: tuple[float, ...] = ()
    tta_agreement: float = 0.75
    scoring: str = "similarity"
    text_threshold: float | None = None
    min_final_score: float = 0.0

    @classmethod
    def from_preset(cls, preset: dict) -> DetectionSettings:
        return cls(
            top_k=preset.get("top_k", 10),
            score_threshold=preset.get("score_threshold", 0.80),
            margin_threshold=preset.get("margin_threshold", 0.0),
            logoness_threshold=preset.get("logoness_threshold", 0.0),
            background_prototypes=preset.get("background_prototypes", 0),
            tta_scales=tuple(preset.get("tta_scales", ()) or ()),
            tta_agreement=preset.get("tta_agreement", 0.75),
            scoring=preset.get("scoring", "similarity"),
            text_threshold=preset.get("text_threshold"),
            min_final_score=preset.get("min_final_score", 0.0),
        )


@dataclass(frozen=True)
class VariantSpec:
    """Одна конфигурация в исследовательском сравнении."""

    id: str
    title: str
    subtitle: str
    detector: str
    preset: str
    # "full" — поставляемая галерея; "exemplars" — только исходные эталоны;
    # "exemplars_degraded" — эталоны и деградированные записи, без синтетики.
    gallery: str = "full"
    # Применить текстовое правило (описание логотипа) к копии галереи.
    text: bool = False


@dataclass
class VariantResult:
    spec: VariantSpec
    detections: list[PipelineDetection]
    seconds: float
    exemplars: int
    synthetic: int
    degraded: int
    background_applied: int
    available: bool = True
    unavailable_reason: str = ""
    text_prototypes: int = 0
    encoder: str = ""


class LogoPipeline:
    def __init__(self, preset: str | None = None, detector: str | None = None) -> None:
        self.config = load_presets()
        # Верхний предел площади предложения — часть поставляемой конфигурации,
        # а не константа кода: 0,9 измерена (experiments/2026-11-03_max_area_fraction),
        # 0,6 была инженерной отсечкой и молча съедала логотипы крупнее 60 % кадра.
        self.max_area_fraction = float(self.config.get("max_area_fraction", DEFAULT_MAX_AREA_FRACTION))
        # Детектор — такая же часть поставляемой конфигурации, как кодировщик и
        # пороги. Выбор между ними — это выбор профиля работы: owlv2 заметно
        # качественнее, но втрое дороже по кадру, из-за чего требование ТЗ по
        # видео при нём недостижимо. LOGO_DETECTOR переопределяет настройку
        # для отдельного развёртывания (инструмент разметки — там нет требования
        # к видео в реальном времени, выгоднее более полный OWLv2), не трогая
        # конфигурацию распознавания/демо.
        self.detector_name = (
            detector or os.environ.get("LOGO_DETECTOR") or self.config.get("detector", "owlvit")
        )
        # Уже загруженные детекторы: повторное переключение не грузит модель
        # заново (это секунды и сотни мегабайт). Объединение собирается из тех
        # же экземпляров OWL-ViT и дообученного, а не из второй их копии.
        self._proposers: dict = {}
        self.proposer = self._proposer(self.detector_name)
        # Кодировщик второй ступени — часть поставляемой конфигурации наравне с
        # порогами: его смена меняет и масштаб близостей, и рабочие точки.
        # Держать их в разных местах значит однажды запустить одно с настройками
        # от другого.
        self.encoder_name = ENCODER_OVERRIDE or self.config.get("encoder", "clip")
        self.gallery = ClipGallery(self.encoder_name)
        # Галереи без синтетики для исследовательского сравнения. Ключ включает
        # кодировщик и состав классов, поэтому устаревшая запись не будет
        # использована после регистрации/удаления бренда или смены модели.
        self._exemplar_galleries: dict[tuple, ClipGallery] = {}
        # Галереи для второго кодировщика (базовый/дообученный) в сравнении.
        # Ключ — (кодировщик, состав, отпечаток классов). Модель второго
        # кодировщика живёт только пока нужна: при переключении кэш чистится.
        self._comparison_galleries: dict[tuple, ClipGallery] = {}
        self._text_vectors: dict = {}
        # Сколько негативов подключено сейчас. Отличается от запрошенного
        # пресетом до первого распознавания: загрузка запаса требует модели,
        # а её загрузку мы откладываем.
        self.background_applied = -1
        # Распознавание и временная смена режима — под одной блокировкой:
        # видео обрабатывается в фоновом потоке, и чужой режим, выставленный на
        # время подсказки разметчику, не должен попасть в его кадры.
        self._lock = threading.RLock()
        # LOGO_PRESET — режим при запуске (показ исследования: research_recall/
        # research_balanced/research_precision), иначе из конфигурации.
        self.set_preset(preset or os.environ.get("LOGO_PRESET") or self.config.get("default", "balanced"))

    @property
    def encoder_key(self) -> str:
        """Вид кодировщика для порогов и негативов: дообученный SigLIP — это SigLIP."""
        return "siglip" if "siglip" in self.encoder_name.lower() else self.encoder_name

    def invalidate_comparison_caches(self) -> None:
        """Сбрасывает производные галереи после изменения состава брендов."""
        self._exemplar_galleries.clear()
        self._comparison_galleries.clear()

    def _proposer(self, name: str):
        """Детектор первой ступени из кэша, при необходимости — с загрузкой.

        Объединение собирается из уже загруженных OWL-ViT и дообученного. Раньше
        build_proposer() создавал для него два новых экземпляра моделей, то есть
        после сравнения в памяти оказывались две копии сразу двух детекторов.
        """
        cached = self._proposers.get(name)
        if cached is not None:
            return cached
        if name == "ensemble":
            if not detector_available("ensemble"):
                raise FileNotFoundError(
                    f"Для объединения нужны веса {STAGE1_WEIGHTS} и калибровки в {CALIBRATION_DIR}"
                )
            from logo_service.detector.ensemble_proposals import EnsembleProposer

            proposer = EnsembleProposer(
                [self._proposer("owlvit"), self._proposer("finetuned")],
                load_calibrations(),
                "wbf",
            )
        else:
            proposer = build_proposer(name, self.max_area_fraction)
        self._proposers[name] = proposer
        return proposer

    def set_detector(self, name: str) -> str:
        """Сменить детектор первой ступени на лету — для демонстрации.

        Галерея брендов и пороги сохраняются: меняется только то, что находит
        области на кадре. Исключение — текущий режим порогов, если он рассчитан
        на другую группу детекторов (поле "детекторы" в presets.json: owlvit/
        owlv2 — один набор режимов, дообученный/объединение — другой, у них
        разное качество предложений областей и пороги меряны отдельно): иначе
        сервис тихо остался бы считать по порогам, измеренным для другого
        детектора. Под блокировкой — чтобы не попасть в середину чужого
        распознавания.
        """
        if name not in DETECTORS:
            raise KeyError(f"Неизвестный детектор '{name}'. Доступны: {', '.join(DETECTORS)}")
        with self._lock:
            if name not in self._proposers:
                self._proposers[name] = self._proposer(name)
            self.proposer = self._proposers[name]
            self.detector_name = name
            current_preset = self.config.get("presets", {}).get(self.preset_name, {})
            required_detectors = current_preset.get("detectors")
            if required_detectors and name not in required_detectors:
                self._set_preset(self._default_preset_for_detector(name))
        return name

    def _default_preset_for_detector(self, detector: str) -> str:
        """Запасной режим при переключении на детектор, с которым текущий
        режим не совместим. Поставляемый default ("balanced") сам рассчитан
        только на owlvit/owlv2 — для finetuned/ensemble нужен свой, иначе
        откат привёл бы ровно туда же, откуда уходили."""
        default = self.config.get("default", "balanced")
        presets = self.config.get("presets", {})
        if detector in presets.get(default, {}).get("detectors", (detector,)):
            return default
        candidates = [
            name
            for name, preset in presets.items()
            if (required := preset.get("detectors")) and detector in required
        ]
        # "Баланс" — предсказуемая середина, а не что попадётся первым в файле.
        preferred = next((name for name in candidates if name.endswith("balanced")), None)
        return preferred or next(iter(candidates), default)

    def set_encoder(self, name: str) -> str:
        """Сменить кодировщик второй ступени на лету — для демонстрации.

        Дороже set_detector: эмбеддинги зависят от модели, поэтому все текущие
        бренды перерегистрируются заново (gallery_persistence.reload_into,
        тот же код, что восстанавливает галерею при старте сервиса). Пороги
        пересчитываются первыми и до дорогой перерегистрации: если у нового
        кодировщика для текущего режима порогов нет (clip_large), откажет
        сразу и дёшево, а не после пересчёта всех эмбеддингов.
        """
        if name not in ENCODERS:
            raise KeyError(f"Неизвестный кодировщик '{name}'. Доступны: {', '.join(ENCODERS)}")
        with self._lock:
            if name == self.encoder_name:
                return self.encoder_name
            previous = self.encoder_name
            self.encoder_name = name
            try:
                self._set_preset(self.preset_name)
            except KeyError:
                self.encoder_name = previous
                raise
            self.gallery = ClipGallery(name)
            self.invalidate_comparison_caches()
            self.background_applied = -1
            from logo_service.gallery_persistence import reload_into

            reload_into(self)
        return self.encoder_name

    @contextmanager
    def using_preset(self, name: str) -> Iterator[dict]:
        """Режим на время блока, с возвратом прежнего.

        Для подсказок разметки: режим выбирает разметчик под свою задачу, и
        переключать ради этого режим всего сервиса нельзя.
        """
        with self._lock:
            previous = self.preset_name
            preset = self.set_preset(name)
            try:
                yield preset
            finally:
                self.set_preset(previous)

    def set_preset(self, name: str) -> dict:
        # Смена режима посреди чужого распознавания дала бы кадр, наполовину
        # обработанный с одними порогами, наполовину с другими.
        with self._lock:
            return self._set_preset(name)

    def _set_preset(self, name: str) -> dict:
        presets = self.config["presets"]
        if name not in presets:
            raise KeyError(f"Неизвестный пресет '{name}'. Доступны: {', '.join(presets)}")
        preset = resolve_preset(presets[name], self.encoder_key)
        settings = DetectionSettings.from_preset(preset)
        self.preset_name = name
        self.preset_config = preset
        self.settings = settings
        self.top_k = settings.top_k
        self.score_threshold = settings.score_threshold
        self.margin_threshold = settings.margin_threshold
        # Ноль означает «признак не применяется»: прежние измерения выполнены
        # без него и должны воспроизводиться без изменений.
        self.logoness_threshold = settings.logoness_threshold
        # Негативные прототипы принадлежат рабочей точке, а не сервису целиком:
        # измерено, что при отключённом отрыве они удваивают точность, а при
        # отрыве 0,05 ухудшают mAP во всех проверенных разделениях выборки.
        self.background_prototypes = settings.background_prototypes
        # Масштабы контрольной аугментации второй ступени. Пустой список —
        # приём выключен, и прежние измерения воспроизводятся без изменений.
        # ОТКЛОНЁН ПО ИЗМЕРЕНИЮ на 600 кадрах: доля ложных срабатываний растёт
        # (54,4 % → 55,3 %) вместо обещанного падения на 30 п.п., mAP не
        # меняется, а цена кадра — в 2,6 раза. Подробности и числа — в
        # docstring функции vote() ниже. Ни один пресет его не включает.
        self.tta_scales = settings.tta_scales
        self.tta_agreement = settings.tta_agreement
        # Правило оценки из экспериментов (experiments/2026-10-08_quality, зафиксировано
        # и проверено на новых брендах и на знакомых): итог = близость к эталону +
        # уверенность детектора; находки, далёкие от названия бренда (текст < порога),
        # отбрасываются; min_final_score — рабочий порог итоговой оценки.
        self.scoring = settings.scoring
        self.text_threshold = settings.text_threshold
        self.min_final_score = settings.min_final_score
        return preset

    def _text_vector(self, class_name: str):
        """Текстовый вектор названия бренда — как в экспериментах: три формулировки."""
        if class_name not in self._text_vectors:
            import torch

            brand = class_name.split("_")[0]
            vectors = self.gallery.embed_text([brand, f"{brand} logo", f"the {brand} logo on a product"])
            self._text_vectors[class_name] = torch.nn.functional.normalize(vectors.mean(dim=0), dim=-1)
        return self._text_vectors[class_name]

    def register_class(
        self,
        class_name: str,
        exemplars: list[Image.Image],
        synthetic: list[Image.Image] | None = None,
        degraded: list[Image.Image] | None = None,
    ) -> int:
        self._text_vectors.pop(class_name, None)
        self.invalidate_comparison_caches()
        entry = self.gallery.register(class_name, exemplars, synthetic, degraded)
        return entry.exemplar_count + entry.synthetic_count + entry.degraded_count

    def register_background(self, patches: list[Image.Image]) -> None:
        self.gallery.register_background(patches)

    def _load_negative_bank_into(self, gallery: ClipGallery) -> int:
        """Читает добытые негативы с диска в указанную галерею. Их отсутствие — не ошибка.

        Каталог наполняет scripts/mine_negatives.py. Порядок файлов значим:
        имена начинаются с номера по убыванию уверенности ошибки, поэтому
        сортировка по имени даёт «самые трудные первыми».
        """
        source = negatives_dir(self.encoder_key)
        if not source.exists():
            return 0
        patches = []
        for path in sorted(source.glob("*.jpg")):
            try:
                with Image.open(path) as raw:
                    patches.append(raw.convert("RGB"))
            except OSError:
                continue  # битый файл не должен ронять сервис
        return gallery.load_background_bank(patches)

    def _ensure_background(self, gallery: ClipGallery, count: int) -> int:
        """Подключает к галерее нужное число негативов, при необходимости читая запас."""
        if count > 0 and gallery.background_bank_size == 0:
            self._load_negative_bank_into(gallery)
        applied = gallery.use_background(count)
        # Основная галерея живёт между запросами: запоминаем фактическое
        # состояние, иначе sync_background() решит, что менять нечего, и
        # оставит в ней прототипы исследовательского пресета.
        if gallery is self.gallery:
            self.background_applied = applied
        return applied

    def sync_background(self) -> int:
        """Приводит состав негативных прототипов в соответствие с пресетом.

        Вызывается перед распознаванием, а не при старте: кодирование негативов
        требует загруженной модели, а её загрузка отложена до первого обращения.
        """
        if self.background_applied == self.background_prototypes:
            return self.background_applied
        return self._ensure_background(self.gallery, self.background_prototypes)

    def _match_consensus(
        self, image: Image.Image, proposals, gallery: ClipGallery, settings: DetectionSettings
    ) -> list:
        crops = [
            expand_box(image, proposal.bbox, scale) for scale in settings.tta_scales for proposal in proposals
        ]
        return vote(gallery.match(crops), len(proposals), len(settings.tta_scales))

    def detect(self, image: Image.Image) -> list[PipelineDetection]:
        with self._lock:
            return self._detect(image)

    def _detect(self, image: Image.Image) -> list[PipelineDetection]:
        return self._detect_with(image, self.proposer, self.gallery, self.settings)

    def _detect_with(
        self,
        image: Image.Image,
        proposer,
        gallery: ClipGallery,
        settings: DetectionSettings,
    ) -> list[PipelineDetection]:
        """Один прогон с явно заданными первой ступенью, галереей и порогами.

        Отделено от detect(), чтобы исследовательское сравнение могло прогнать
        кадр через несколько конфигураций, не переставляя поля сервиса.
        """
        if not any(name != BACKGROUND_CLASS for name in gallery.entries):
            return []
        self._ensure_background(gallery, settings.background_prototypes)
        proposals = proposer.propose(image, top_k=settings.top_k)
        if not proposals:
            return []

        if settings.tta_scales:
            scored = self._match_consensus(image, proposals, gallery, settings)
            # Несогласие между масштабами — само по себе признак постороннего:
            # область отклоняется независимо от того, насколько она близка
            # к эталону при каком-то одном захвате.
            matches = [
                match if agreement >= settings.tta_agreement else Match(BACKGROUND_CLASS, 0.0)
                for match, agreement in scored
            ]
        else:
            crops = [
                image.crop((p.bbox[0], p.bbox[1], p.bbox[0] + p.bbox[2], p.bbox[1] + p.bbox[3]))
                for p in proposals
            ]
            matches = gallery.match(crops)

        detections = []
        kept = []
        for proposal, match in zip(proposals, matches, strict=True):
            if match.class_name == BACKGROUND_CLASS:
                continue
            if match.similarity < settings.score_threshold:
                continue
            if match.margin < settings.margin_threshold:
                continue
            if match.logoness < settings.logoness_threshold:
                continue
            kept.append((proposal, match))
        if settings.scoring == "rule":
            detections = self._apply_rule(image, kept, gallery, settings)
        else:
            detections = [
                PipelineDetection(match.class_name, proposal.bbox, round(match.similarity, 4), match.margin)
                for proposal, match in kept
            ]
        detections.sort(key=lambda d: d.score, reverse=True)
        detections = suppress_contained(detections)
        return detections

    def _apply_rule(
        self,
        image: Image.Image,
        kept: list,
        gallery: ClipGallery | None = None,
        settings: DetectionSettings | None = None,
    ) -> list[PipelineDetection]:
        """Правило оценки: итог = близость + уверенность детектора, текстовый фильтр."""
        if not kept:
            return []
        gallery = gallery or self.gallery
        if settings is None:
            # Совместимость с тестами и скриптами, которые собирают конвейер
            # через __new__ и задают только два поля правила.
            settings = getattr(self, "settings", None) or DetectionSettings(
                text_threshold=getattr(self, "text_threshold", None),
                min_final_score=getattr(self, "min_final_score", 0.0),
            )
        # Близость выреза к названию его бренда — тем же кодировщиком.
        crops = [
            image.crop((p.bbox[0], p.bbox[1], p.bbox[0] + p.bbox[2], p.bbox[1] + p.bbox[3])) for p, _ in kept
        ]
        vectors = gallery.embed(crops)
        detections = []
        for (proposal, match), vector in zip(kept, vectors, strict=True):
            text_score = float(vector @ self._text_vector(match.class_name).to(vector.device))
            if settings.text_threshold is not None and text_score < settings.text_threshold:
                continue
            final = match.similarity + float(proposal.objectness)
            if final < settings.min_final_score:
                continue
            detections.append(
                PipelineDetection(
                    match.class_name, proposal.bbox, round(final, 4), match.margin, round(text_score, 4)
                )
            )
        return detections

    def _exemplar_gallery_key(self, include_degraded: bool) -> tuple:
        """Отпечаток состава, от которого зависит галерея без синтетики."""
        classes = tuple(
            sorted(
                (
                    class_id,
                    logo_class.exemplar_count,
                    int(store.registration_seed.get(class_id, 7)),
                )
                for class_id, logo_class in store.classes.items()
                if store.exemplar_originals.get(class_id)
            )
        )
        return (self.encoder_name, include_degraded, classes)

    def _build_exemplar_gallery(self, include_degraded: bool) -> ClipGallery:
        """Галерея из исходных эталонов — без синтетических вариантов.

        Деградированные записи тоже генерируются, поэтому в строгом режиме их
        нет: иначе «без синтетики» показывал бы вклад не всей генерации, а
        только её части. Вариант с ними — отдельный режим для разбора.
        """
        gallery = self.gallery.clone_empty()
        for class_id, logo_class in store.classes.items():
            originals = store.exemplar_originals.get(class_id)
            if not originals:
                continue
            flat = [flatten_on_neutral(image) for image in originals]
            degraded = []
            if include_degraded:
                seed = int(store.registration_seed.get(class_id, 7))
                degraded = onboarding.generate_degraded(originals, random.Random(seed))
            gallery.register(logo_class.name, flat, [], degraded)
        return gallery

    def _exemplar_gallery(self, include_degraded: bool) -> ClipGallery:
        key = self._exemplar_gallery_key(include_degraded)
        gallery = self._exemplar_galleries.get(key)
        if gallery is None:
            if len(self._exemplar_galleries) >= 4:
                self._exemplar_galleries.clear()
            gallery = self._build_exemplar_gallery(include_degraded)
            self._exemplar_galleries[key] = gallery
        return gallery

    @staticmethod
    def _gallery_composition(gallery: ClipGallery) -> tuple[int, int, int]:
        exemplars = synthetic = degraded = 0
        for name, entry in gallery.entries.items():
            if name == BACKGROUND_CLASS:
                continue
            exemplars += entry.exemplar_count
            synthetic += entry.synthetic_count
            degraded += entry.degraded_count
        return exemplars, synthetic, degraded

    def _text_prototypes(self, gallery: ClipGallery, mode: str = TEXT_MODE) -> dict:
        """Векторы «название + описание» для брендов, у которых есть описание.

        Формулировки — те же, что в experiments/2026-10-11_brand_text:
        название в трёх видах, описание в двух; векторы усредняются и
        нормируются. Описания хранятся по-английски: на русском текстовое
        правило не измерялось.
        """
        descriptions = {
            logo_class.name: store.class_descriptions[class_id]
            for class_id, logo_class in store.classes.items()
            if store.class_descriptions.get(class_id)
        }
        if not descriptions:
            return {}
        import torch

        vectors = {}
        for class_name, description in descriptions.items():
            brand = class_name.split("_")[0]
            prompts: list[str] = []
            if mode in ("name", "both"):
                prompts += [brand, f"{brand} logo", f"the {brand} logo on a product"]
            if mode in ("desc", "both"):
                prompts += [f"a logo: {description}", description]
            vectors[class_name] = torch.nn.functional.normalize(
                gallery.embed_text(prompts).mean(dim=0), dim=-1
            )
        return vectors

    def apply_text_rule(
        self, gallery: ClipGallery, weight: float = TEXT_WEIGHT, mode: str = TEXT_MODE
    ) -> int:
        """Включает текстовое правило на указанной галерее; возвращает число брендов."""
        prototypes = self._text_prototypes(gallery, mode)
        gallery.set_text_prototypes(prototypes, weight)
        return len(prototypes)

    def search_text(self, query: str, limit: int = 10) -> list[tuple[str, float]]:
        """Поиск брендов по текстовому описанию — объединённый интерфейс, сцена L15.

        Запрос кодируется тем же кодировщиком, что и эталоны, и сравнивается с
        галереей напрямую (кросс-модально: текст → изображения эталонов). Это НЕ
        то же самое, что текстовое правило в режимах сравнения: там близость к
        названию лишь прибавляется к близости по эталонам и откалибрована весами,
        здесь же текст — единственный запрос, пороги под него не перекалиброваны.
        Поэтому ответ отдаётся ранжированным списком без заключения «найдено»,
        а число показывается оператору как есть.

        Близость к классу — максимум по его записям, как в match(); фоновый
        псевдокласс исключается. Возвращает (имя класса, близость) по убыванию.
        """
        with self._lock:
            gallery = self.gallery
            if gallery.image_only:
                raise RuntimeError(
                    f"Кодировщик «{self.encoder_name}» без текстовой башни — поиск по описанию недоступен"
                )
            names = [name for name in gallery.entries if name != BACKGROUND_CLASS]
            if not names:
                return []
            vector = gallery.embed_text([query])[0]
            scored = []
            for name in names:
                entry = gallery.entries[name]
                # Два сигнала: сходство с эталонами (форма, цвет) и сходство с
                # названием бренда (слово). Берём лучший — бренд может быть найден
                # и тем и другим независимо.
                visual = float((entry.embeddings @ vector).max())
                textual = float(self._text_vector(name) @ vector)
                scored.append((name, round(max(visual, textual), 4)))
            scored.sort(key=lambda item: item[1], reverse=True)
            return scored[:limit]

    def _comparison_gallery_key(self, encoder_name: str, mode: str) -> tuple:
        classes = tuple(
            sorted(
                (
                    class_id,
                    logo_class.exemplar_count,
                    int(store.registration_seed.get(class_id, 7)),
                    int(store.registration_synthetic.get(class_id, 0)),
                )
                for class_id, logo_class in store.classes.items()
                if store.exemplar_originals.get(class_id)
            )
        )
        return (encoder_name, mode, classes)

    def _build_comparison_gallery(
        self, encoder_name: str, mode: str, base: ClipGallery | None = None
    ) -> ClipGallery:
        """Собирает галерею вторым кодировщиком из сохранённых эталонов.

        Полная галерея пересоздаёт синтетику тем же seed и тем же кодом
        onboarding, что и регистрация. Это единственный способ сравнить
        кодировщики в одном процессе, не меняя основную галерею сервиса.

        base — уже загруженная галерея того же кодировщика: новый состав
        клонируется от неё и делит модель, а не грузит SigLIP второй раз.
        """
        gallery = base.clone_empty() if base is not None else ClipGallery(encoder_name)
        for class_id, logo_class in store.classes.items():
            originals = store.exemplar_originals.get(class_id)
            if not originals:
                continue
            flat = [flatten_on_neutral(image) for image in originals]
            seed = int(store.registration_seed.get(class_id, 7))
            synthetic: list[Image.Image] = []
            degraded: list[Image.Image] = []
            if mode == "full":
                per_exemplar = int(
                    store.registration_synthetic.get(
                        class_id,
                        logo_class.synthetic_count // max(1, logo_class.exemplar_count),
                    )
                )
                if per_exemplar > 0:
                    synthetic = onboarding.generate_per_exemplar(
                        originals, per_exemplar, random.Random(seed)
                    ).images
                degraded = onboarding.generate_degraded(originals, random.Random(seed))
            elif mode == "exemplars_degraded":
                degraded = onboarding.generate_degraded(originals, random.Random(seed))
            elif mode != "exemplars":
                raise KeyError(f"Неизвестный состав галереи '{mode}'")
            gallery.register(logo_class.name, flat, synthetic, degraded)
        return gallery

    def _comparison_gallery(self, encoder_name: str, mode: str) -> ClipGallery:
        key = self._comparison_gallery_key(encoder_name, mode)
        gallery = self._comparison_galleries.get(key)
        if gallery is None:
            # Держим галереи только одного дополнительного кодировщика: модель
            # SigLIP весит сотни мегабайт, и копить их на 4 ГБ нельзя.
            self._comparison_galleries = {
                existing: cached
                for existing, cached in self._comparison_galleries.items()
                if existing[0] == encoder_name
            }
            if len(self._comparison_galleries) >= 3:
                self._comparison_galleries.clear()
            # Запас негативов у второго кодировщика кодируем один раз: клоны
            # состава (полная/только эталоны/с деградированными) делят его.
            bank = next(
                (
                    cached._background_bank
                    for existing, cached in self._comparison_galleries.items()
                    if existing[0] == encoder_name and cached._background_bank is not None
                ),
                None,
            )
            # Модель тоже одна на кодировщик: второй состав — это clone_empty()
            # первой галереи, а не третий экземпляр SigLIP на 4 ГБ.
            template = next(
                (
                    cached
                    for existing, cached in self._comparison_galleries.items()
                    if existing[0] == encoder_name
                ),
                None,
            )
            gallery = self._build_comparison_gallery(encoder_name, mode, base=template)
            if bank is not None:
                gallery._background_bank = bank
            self._comparison_galleries[key] = gallery
        return gallery

    def _gallery_for_variant(self, spec: VariantSpec, encoder_name: str) -> ClipGallery:
        if encoder_name == self.encoder_name:
            if spec.gallery == "full":
                return self.gallery
            if spec.gallery == "exemplars":
                return self._exemplar_gallery(include_degraded=False)
            if spec.gallery == "exemplars_degraded":
                return self._exemplar_gallery(include_degraded=True)
        elif spec.gallery in ("full", "exemplars", "exemplars_degraded"):
            return self._comparison_gallery(encoder_name, spec.gallery)
        raise KeyError(f"Неизвестный состав галереи '{spec.gallery}'")

    def _detect_variant(
        self,
        image: Image.Image,
        spec: VariantSpec,
        settings: DetectionSettings,
        encoder_name: str,
    ) -> VariantResult:
        if not detector_available(spec.detector):
            return VariantResult(
                spec=spec,
                detections=[],
                seconds=0.0,
                exemplars=0,
                synthetic=0,
                degraded=0,
                background_applied=0,
                available=False,
                unavailable_reason=(
                    "Не найдены веса дообученного детектора (LOGO_STAGE1_WEIGHTS) "
                    "или калибровки объединения (LOGO_CALIBRATION_DIR)."
                ),
                encoder=encoder_name,
            )
        proposer = self._proposer(spec.detector)
        gallery = self._gallery_for_variant(spec, encoder_name)
        text_prototypes = 0
        if spec.text:
            gallery = gallery.clone_with_entries()
            text_prototypes = self.apply_text_rule(gallery)
            if text_prototypes == 0:
                return VariantResult(
                    spec=spec,
                    detections=[],
                    seconds=0.0,
                    exemplars=0,
                    synthetic=0,
                    degraded=0,
                    background_applied=0,
                    available=False,
                    unavailable_reason=(
                        "Ни у одного бренда нет описания логотипа. Добавьте описание при регистрации бренда."
                    ),
                    encoder=encoder_name,
                )

        started = time.perf_counter()
        detections = self._detect_with(image, proposer, gallery, settings)
        seconds = time.perf_counter() - started
        exemplars, synthetic, degraded = self._gallery_composition(gallery)
        return VariantResult(
            spec=spec,
            detections=detections,
            seconds=seconds,
            exemplars=exemplars,
            synthetic=synthetic,
            degraded=degraded,
            background_applied=len(gallery.entries[BACKGROUND_CLASS].embeddings)
            if BACKGROUND_CLASS in gallery.entries
            else 0,
            text_prototypes=text_prototypes,
            encoder=encoder_name,
        )

    def detect_variants(
        self,
        image: Image.Image,
        specs: list[VariantSpec],
        encoder_kind: str = "current",
    ) -> list[VariantResult]:
        """Один кадр через несколько зафиксированных конфигураций.

        Состояние сервиса (детектор, режим, кодировщик, основная галерея) не
        меняется: используются кэшированные детекторы и отдельные галереи.
        encoder_kind — "current" (как в обычной проверке), "base" (базовый
        SigLIP) или "finetuned" (второй кодировщик из LOGO_FINETUNED_ENCODER).
        Блокировка общая с обычным распознаванием, иначе кадр видео мог бы
        попасть в середину сравнения.
        """
        with self._lock:
            try:
                encoder_name = (
                    self.encoder_name if encoder_kind == "current" else comparison_encoder_name(encoder_kind)
                )
            except FileNotFoundError as error:
                return [
                    VariantResult(
                        spec=spec,
                        detections=[],
                        seconds=0.0,
                        exemplars=0,
                        synthetic=0,
                        degraded=0,
                        background_applied=0,
                        available=False,
                        unavailable_reason=str(error),
                        encoder=encoder_kind,
                    )
                    for spec in specs
                ]
            if encoder_name == self.encoder_name:
                # Вернулись к основному кодировщику — второй можно выгрузить,
                # чтобы не держать две модели SigLIP на 4 ГБ.
                self._comparison_galleries.clear()
            prepared = [
                (
                    spec,
                    DetectionSettings.from_preset(
                        resolve_preset(self.config["presets"][spec.preset], self.encoder_key)
                    ),
                )
                for spec in specs
            ]
            # Запас негативов кодируем один раз и до сборки урезанных галерей:
            # клоны наследуют его, а не загружают копию. Недоступные варианты
            # не в счёт: иначе при отсутствии весов мы кодировали бы негативы
            # для конфигураций, которые всё равно не выполнятся.
            needs_negatives = any(
                detector_available(spec.detector) and settings.background_prototypes > 0
                for spec, settings in prepared
            )
            if (
                needs_negatives
                and encoder_name == self.encoder_name
                and self.gallery.background_bank_size == 0
            ):
                self._load_negative_bank_into(self.gallery)
            try:
                return [
                    self._detect_variant(image, spec, settings, encoder_name) for spec, settings in prepared
                ]
            finally:
                # Сравнение могло подключить к основной галерее прототипы
                # исследовательского пресета — вернуть текущий режим.
                if encoder_name == self.encoder_name:
                    self._ensure_background(self.gallery, self.background_prototypes)

    def classify_regions(
        self, image: Image.Image, boxes: list[tuple[int, int, int, int]]
    ) -> list[tuple[str, float]]:
        """Какой бренд вторая ступень назвала бы для заданных областей.

        Нужно журналу исправлений оператора: подсказка первой ступени бренда
        не содержит, поэтому род ошибки «назвал чужим брендом» иначе не
        отличить от «нашёл лишнее». Области берутся готовыми — те, что
        подтвердил человек, — поэтому первая ступень не запускается.

        Пороги намеренно не применяются: журналу нужен ответ модели как он
        есть, а не то, что осталось бы после отсева. Отсечённая по порогу
        ошибка — всё равно ошибка, и знать о ней надо.
        """
        if not boxes or not any(name != BACKGROUND_CLASS for name in self.gallery.entries):
            return []
        self.sync_background()
        crops = [image.crop((x, y, x + w, y + h)) for x, y, w, h in boxes]
        return [(m.class_name, m.margin) for m in self.gallery.match(crops)]


@lru_cache(maxsize=1)
def get_pipeline() -> LogoPipeline:
    """Зависимость FastAPI: один экземпляр на процесс, создаётся при первом запросе."""
    pipeline = LogoPipeline()
    # Отложенный импорт: gallery_persistence восстанавливает зарегистрированные
    # бренды тем же кодом, что и обычная загрузка через API, а для этого ему
    # нужен тип LogoPipeline — импорт на уровне модуля дал бы цикл (pipeline →
    # gallery_persistence → pipeline).
    from logo_service.gallery_persistence import reload_into

    reload_into(pipeline)
    return pipeline
