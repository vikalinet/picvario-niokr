"""Галерея эталонов на эмбеддингах кодировщика (Направление A, ступень 2).

Регистрация класса = добавление 1-5 эталонов в галерею; переобучение моделей не
требуется, что и обеспечивает требование ТЗ по онбордингу (≤5 мин/класс).
Класс вырезанного региона определяется ближайшим соседом по косинусной близости.

Галерею можно расширять синтетическими вариантами эталона (см. synth/generator.py):
это позволяет проверить, повышает ли синтетика устойчивость сопоставления к
ракурсу, освещению и шуму.

Имя класса `ClipGallery` осталось от первой версии, когда кодировщик был один.
Сейчас поддерживаются три, и переименование назрело, но выполнять его следует
отдельной правкой: имя встречается в скриптах, тестах и ноутбуках, и мешать
такую замену с содержательными изменениями значит затруднить разбор истории.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

ENCODERS = {
    "clip": "openai/clip-vit-base-patch32",
    "clip_large": "openai/clip-vit-large-patch14",
    "siglip": "google/siglip-base-patch16-224",
}

MODEL_ID = ENCODERS["clip"]

DEGRADED_MAX_HEIGHT = 64
EMBED_BATCH = 32

BACKGROUND_CLASS = "__background__"

LOGO_PROMPTS = (
    "a brand logo",
    "a company logo on a product",
    "a photo of a brand logo",
)
BACKGROUND_PROMPTS = (
    "a photo of a plain background",
    "a texture without any text or symbol",
)


@dataclass
class Match:
    class_name: str
    similarity: float
    margin: float = 0.0
    logoness: float = 0.0
    """Насколько область похожа на логотип вообще, независимо от бренда.

    Разность близостей области к положительному и отрицательному текстовым
    запросам. Положительная величина означает, что область больше похожа на
    логотип, чем на однородный фон. Признак независим от галереи, поэтому
    отсеивает те ложные срабатывания, которые сопоставление с эталонами
    пропускает: фоновый участок может оказаться близок к эталону бренда
    (измерено до 0,776), но на логотип он при этом не похож.
    """
    """Отрыв от второго по близости класса.

    Экспериментально установлено, что на полевых данных порог по абсолютной
    близости почти бесполезен: при изменении его с 0,60 до 0,90 точность растёт
    лишь с 11,4 % до 15,1 %, тогда как полнота падает втрое. Причина — узкий
    диапазон косинусных близостей CLIP. Отрыв же различает случаи содержательно:
    настоящий логотип похож на свой эталон и непохож на остальные, а фоновая
    область примерно одинаково «похожа» на всё.
    """


@dataclass
class GalleryEntry:
    class_name: str
    embeddings: torch.Tensor
    exemplar_count: int
    synthetic_count: int = 0
    degraded_count: int = 0
    degraded_mask: torch.Tensor | None = None
    meta: dict = field(default_factory=dict)


class ClipGallery:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str | None = None,
        degraded_max_height: int = DEGRADED_MAX_HEIGHT,
        pad_to_square: bool = True,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = ENCODERS.get(model_id, model_id)
        self.pads_text_to_max = "siglip" in self.model_id
        self.pad_to_square = pad_to_square
        self.image_only = "dinov2" in self.model_id.lower()
        if self.image_only:
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        else:
            self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()
        self.entries: dict[str, GalleryEntry] = {}
        self.degraded_max_height = degraded_max_height
        self._logo_direction: torch.Tensor | None = None
        self._background_bank: torch.Tensor | None = None
        self.text_prototypes: dict[str, torch.Tensor] = {}
        self.text_weight = 0.0

    def _pad_to_square(self, image: Image.Image) -> Image.Image:
        """Дополняет вырез до квадрата, сохраняя соотношение сторон.

        Без этого вытянутые начертания калечатся ещё до кодирования, причём
        по-разному у разных моделей. CLIP масштабирует по короткой стороне и
        обрезает по центру: у начертания 5:1 остаётся пятая часть, остальное
        выбрасывается. SigLIP тянет прямо к квадрату, то есть сплющивает впятеро.

        На необходимость дополнения указано в работе по открытому распознаванию
        логотипов (Bastan и др., 2019): «прямое изменение размера до квадрата
        сильно искажает изображение при большом или малом соотношении сторон; в
        таких случаях предпочтительно дополнение, и это заметно влияет на
        качество».

        У нас измерено, что точность второй ступени падает с 0,716 на компактных
        вырезах до 0,594 на вытянутых свыше 3:1, монотонно по четырём интервалам.

        Поле дополняется средним цветом обучающего набора кодировщика: после
        нормализации оно обращается в ноль и не вносит собственного сигнала.
        """
        width, height = image.size
        if width == height:
            return image
        side = max(width, height)
        image_processor = getattr(self.processor, "image_processor", self.processor)
        mean = getattr(image_processor, "image_mean", None) or [0.5, 0.5, 0.5]
        fill = tuple(round(value * 255) for value in mean)
        canvas = Image.new("RGB", (side, side), fill)
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        return canvas

    @torch.no_grad()
    def embed(self, images: list[Image.Image]) -> torch.Tensor:
        if self.pad_to_square:
            images = [self._pad_to_square(image) for image in images]
        chunks = []
        for start in range(0, len(images), EMBED_BATCH):
            batch = images[start : start + EMBED_BATCH]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            if self.image_only:
                outputs = self.model(**inputs)
                features = getattr(outputs, "pooler_output", None)
                if features is None:
                    features = outputs.last_hidden_state[:, 0]
            else:
                features = self.model.get_image_features(**inputs)
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
            chunks.append(torch.nn.functional.normalize(features, dim=-1))
        if not chunks:
            return torch.zeros((0, 1), device=self.device)
        return torch.cat(chunks)

    @torch.no_grad()
    def embed_text(self, texts: list[str]) -> torch.Tensor:
        if getattr(self, "image_only", False):
            raise RuntimeError(f"{self.model_id}: кодировщик без текстовой башни, текстовые прототипы недоступны")
        padding = "max_length" if self.pads_text_to_max else True
        inputs = self.processor(text=texts, return_tensors="pt", padding=padding, truncation=True).to(
            self.device
        )
        features = self.model.get_text_features(**inputs)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        return torch.nn.functional.normalize(features, dim=-1)

    def logo_direction(self) -> torch.Tensor:
        """Направление «логотип, а не фон» в пространстве представлений.

        Разность усреднённых текстовых векторов. Считается один раз: запросы
        постоянны, а кодирование текста стоит столько же, сколько кодирование
        изображения, и повторять его на каждом кадре незачем.
        """
        if self._logo_direction is None:
            positive = self.embed_text(list(LOGO_PROMPTS)).mean(dim=0)
            negative = self.embed_text(list(BACKGROUND_PROMPTS)).mean(dim=0)
            positive = torch.nn.functional.normalize(positive, dim=-1)
            negative = torch.nn.functional.normalize(negative, dim=-1)
            self._logo_direction = (positive - negative).unsqueeze(0)
        return self._logo_direction

    def clone_empty(self) -> ClipGallery:
        """Пустая галерея с той же моделью и тем же устройством.

        Нужна исследовательскому сравнению: рядом с поставляемой галереей надо
        посчитать ту же вторую ступень на другом составе эталонов (например,
        без синтетики). Загружать SigLIP второй раз ради этого нельзя — это
        лишние сотни мегабайт и секунды; модель, процессор и направление
        «логотип — фон» у копии общие с исходной.

        Записи классов не копируются: их состав как раз и должен отличаться.
        Запас негативов копируется ссылкой — он закодирован той же моделью и
        от состава брендов не зависит; сам набор подключается отдельно через
        use_background().
        """
        clone = object.__new__(type(self))
        clone.device = self.device
        clone.model_id = self.model_id
        clone.pads_text_to_max = self.pads_text_to_max
        clone.pad_to_square = self.pad_to_square
        clone.image_only = getattr(self, "image_only", False)
        clone.processor = self.processor
        clone.model = self.model
        clone.entries = {}
        clone.degraded_max_height = self.degraded_max_height
        clone._logo_direction = self._logo_direction
        clone._background_bank = self._background_bank
        clone.text_prototypes = {}
        clone.text_weight = 0.0
        return clone

    def clone_with_entries(self) -> ClipGallery:
        """Копия с тем же составом записей, но отдельными текстовыми настройками.

        Нужна исследовательской карточке с описанием: текстовый вес меняет
        сопоставление, и включать его на общей галерее значило бы испортить
        следующие прогоны без текста. Эмбеддинги записей не копируются, а
        переиспользуются: они неизменяемы.
        """
        clone = self.clone_empty()
        clone.entries = dict(self.entries)
        clone.text_prototypes = dict(self.text_prototypes)
        clone.text_weight = self.text_weight
        return clone

    def register(
        self,
        class_name: str,
        exemplars: list[Image.Image],
        synthetic: list[Image.Image] | None = None,
        degraded: list[Image.Image] | None = None,
    ) -> GalleryEntry:
        """Регистрирует класс.

        degraded — варианты с намеренной потерей разрешения. Они хранятся отдельно
        от прочих и подключаются к сопоставлению только для мелких областей: на
        крупных они снижают точность и обрушивают ранжирование.
        """
        synthetic = list(synthetic or [])
        degraded = list(degraded or [])
        images = list(exemplars) + synthetic + degraded

        mask = torch.zeros(len(images), dtype=torch.bool, device=self.device)
        if degraded:
            mask[len(exemplars) + len(synthetic) :] = True

        entry = GalleryEntry(
            class_name=class_name,
            embeddings=self.embed(images),
            exemplar_count=len(exemplars),
            synthetic_count=len(synthetic),
            degraded_count=len(degraded),
            degraded_mask=mask if degraded else None,
        )
        self.entries[class_name] = entry
        return entry

    def register_background(self, patches: list[Image.Image]) -> GalleryEntry:
        """Негативные прототипы: куски кадров без логотипа, для отклонения фона."""
        return self.register(BACKGROUND_CLASS, patches)

    def load_background_bank(self, patches: list[Image.Image]) -> int:
        """Кодирует запас негативов один раз и запоминает.

        Порядок вырезов значим: они отсортированы по убыванию уверенности
        ошибки, поэтому «первые N» — это N самых трудных, а не произвольных.
        """
        self._background_bank = self.embed(patches) if patches else None
        return 0 if self._background_bank is None else len(self._background_bank)

    @property
    def background_bank_size(self) -> int:
        """Сколько негативов закодировано и готово к подключению."""
        return 0 if self._background_bank is None else len(self._background_bank)

    def use_background(self, count: int) -> int:
        """Подключает первые count негативов из запаса. Ноль — отключает вовсе.

        Отдельный метод, а не аргумент сопоставления: измерено, что негативы
        полезны при отключённом отрыве и вредны при строгом, поэтому их состав
        принадлежит рабочей точке, а не запросу.
        """
        if self._background_bank is None or count <= 0:
            self.entries.pop(BACKGROUND_CLASS, None)
            return 0
        count = min(count, len(self._background_bank))
        self.entries[BACKGROUND_CLASS] = GalleryEntry(
            class_name=BACKGROUND_CLASS,
            embeddings=self._background_bank[:count],
            exemplar_count=count,
        )
        return count

    def set_text_prototypes(self, prototypes: dict[str, torch.Tensor], weight: float) -> None:
        """Текст бренда как добавка к близости по эталонам.

        К близости области к бренду прибавляется weight × (близость к тексту
        бренда − средняя близость к текстам всех брендов). Центрирование
        нужно, чтобы добавка меняла выбор между брендами, но не сдвигала их
        всех относительно фонового псевдокласса, у которого текста нет.
        """
        self.text_prototypes = {name: vector.to(self.device) for name, vector in prototypes.items()}
        self.text_weight = weight

    def remove(self, class_name: str) -> bool:
        """Убирает класс из галереи. Возвращает, был ли он там."""
        return self.entries.pop(class_name, None) is not None

    def clear(self, keep_background: bool = True) -> int:
        """Очищает галерею. Негативные прототипы по умолчанию сохраняются:
        они не относятся ни к какому бренду и собираются отдельно."""
        background = self.entries.get(BACKGROUND_CLASS) if keep_background else None
        removed = len(self.entries) - (1 if background else 0)
        self.entries = {BACKGROUND_CLASS: background} if background else {}
        return removed

    def _class_similarities(
        self, crop_embeddings: torch.Tensor, entry: GalleryEntry, is_small: torch.Tensor
    ) -> torch.Tensor:
        """Близость областей к одному классу.

        Близость к классу = максимум по его записям: один удачный ракурс важнее
        среднего. Ухудшенные записи исключаются из максимума для крупных областей.
        """
        similarities = crop_embeddings @ entry.embeddings.T

        mask = entry.degraded_mask
        if mask is None or not bool(mask.any()):
            return similarities.max(dim=1).values
        if bool(mask.all()):
            return similarities.max(dim=1).values

        blocked = (~is_small).unsqueeze(1) & mask.unsqueeze(0)
        return similarities.masked_fill(blocked, float("-inf")).max(dim=1).values

    def match(self, crops: list[Image.Image]) -> list[Match]:
        """Для каждого вырезанного региона — ближайший класс галереи.

        Если визуальных эталонов нет, но заданы текстовые прототипы, работает
        zero-shot режим: класс выбирается только по близости к тексту бренда.
        Если зарегистрированы негативные прототипы, фоновые регионы получат
        класс BACKGROUND_CLASS — вызывающая сторона должна их отбросить.
        """
        prototypes = getattr(self, "text_prototypes", {})
        if not self.entries and not prototypes:
            raise RuntimeError("Галерея пуста — сначала зарегистрируйте классы")
        if not self.entries:
            return self._match_text_only(crops, prototypes)
        crop_embeddings = self.embed(crops)
        if getattr(self, "image_only", False):
            logoness = [0.0] * len(crops)
        else:
            logoness = (crop_embeddings @ self.logo_direction().T).squeeze(1).tolist()
        class_names = list(self.entries)
        is_small = torch.tensor(
            [crop.height < self.degraded_max_height for crop in crops],
            dtype=torch.bool,
            device=self.device,
        )
        similarities = torch.stack(
            [self._class_similarities(crop_embeddings, self.entries[name], is_small) for name in class_names],
            dim=1,
        )

        brand_columns = [i for i, name in enumerate(class_names) if name != BACKGROUND_CLASS]
        text_columns = [i for i in brand_columns if class_names[i] in prototypes]
        if getattr(self, "text_weight", 0.0) and text_columns:
            texts = torch.stack([prototypes[class_names[i]] for i in text_columns])
            text_similarity = crop_embeddings @ texts.T
            centred = text_similarity - text_similarity.mean(dim=1, keepdim=True)
            similarities[:, text_columns] += self.text_weight * centred
        background_index = next((i for i, name in enumerate(class_names) if name == BACKGROUND_CLASS), None)
        matches = []
        for row in range(similarities.shape[0]):
            best_index = int(similarities[row].argmax())
            best_score = float(similarities[row, best_index])

            brand_scores = sorted(
                (float(similarities[row, i]) for i in brand_columns if i != best_index), reverse=True
            )
            if brand_scores:
                runner_up = brand_scores[0]
            elif background_index is not None:
                runner_up = float(similarities[row, background_index])
            else:
                runner_up = 0.0
            margin = best_score - runner_up if class_names[best_index] != BACKGROUND_CLASS else 0.0

            matches.append(
                Match(
                    class_name=class_names[best_index],
                    similarity=best_score,
                    margin=round(margin, 4),
                    logoness=round(logoness[row], 4),
                )
            )
        return matches

    def _match_text_only(self, crops: list[Image.Image], prototypes: dict[str, torch.Tensor]) -> list[Match]:
        """Zero-shot: ни одного визуального эталона, только текстовые прототипы."""
        crop_embeddings = self.embed(crops)
        logoness = (crop_embeddings @ self.logo_direction().T).squeeze(1).tolist()
        class_names = list(prototypes)
        texts = torch.stack([prototypes[name] for name in class_names]).to(self.device)
        similarities = crop_embeddings @ texts.T

        matches = []
        for row in range(similarities.shape[0]):
            order = similarities[row].argsort(descending=True)
            best_index = int(order[0])
            best_score = float(similarities[row, best_index])
            runner_up = float(similarities[row, order[1]]) if len(class_names) > 1 else 0.0
            matches.append(
                Match(
                    class_name=class_names[best_index],
                    similarity=best_score,
                    margin=round(best_score - runner_up, 4),
                    logoness=round(logoness[row], 4),
                )
            )
        return matches
