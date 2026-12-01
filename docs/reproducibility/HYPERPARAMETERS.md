# Гиперпараметры и условия прогонов

Документ фиксирует то, что можно восстановить из сохранённых параметров прогонов,
отчётов обучения и скриптов. Он не заменяет паспорт прогона: если параметр не
сохранился в артефактах, это отмечено явно.

## 1. Детектор логотипов

| Параметр | Значение | Источник |
|---|---|---|
| Архитектура | Faster R-CNN (torchvision), class-agnostic | `scripts/finetune_detector.py` |
| Инициализация | COCO-веса, кроме режима «без брендов» | параметры прогона |
| Объём обучения | до 4 000 кадров QMUL | команды `finetune_detector.py` |
| Эпохи | 3 | параметры прогона |
| Batch size | 4 | `scripts/finetune_detector.py` |
| Optimizer | SGD, momentum 0.9, weight decay 1e-4 | `scripts/finetune_detector.py` |
| Learning rate | 5e-3, OneCycle, pct_start 0.1 | `scripts/finetune_detector.py` |
| Seed | 7, 8, 9 | параметры прогона |
| Аугментации | случайный горизонтальный flip 0.5; других аугментаций нет | `scripts/finetune_detector.py` |
| Вход детектора | min_size 800, max_size 1333 (значения torchvision по умолчанию) | `torchvision` |
| Классы | 2: фон + логотип; бренды не входят в голову детектора | `scripts/finetune_detector.py` |

## 2. Кодировщик SigLIP

| Параметр | Значение | Источник |
|---|---|---|
| Архитектура | SigLIP, дообучение image–text и image–image | `scripts/finetune_encoder.py` |
| Loss | `it+ii` | `finetune_*.json` |
| Эпохи | 3 | `finetune_*.json` |
| Learning rate | 1e-5 (AdamW, weight decay 0.1) | `finetune_*.json`, скрипт |
| Batch | 100 для CLIP-рецепта; 32 бренда × 4 фото для `it+ii` | `scripts/finetune_encoder.py` |
| Val share | 0.1 | `scripts/finetune_encoder.py` |
| Seed | 7, 8, 9 | параметры прогона, отчёт обучения |
| Train photos | по отчёту `finetune_*.json` | `experiments/logos/L01_known_vs_new/results/*/finetune_*.json` |
| Вход изображения | 224×224 | `models/siglip_*/config.json` |
| Длина текста | до 64 токенов | `models/siglip_*/config.json` |

## 3. Инференс и правило оценки

| Параметр | Значение |
|---|---|
| Text threshold | 0.06 |
| Min final score | 1.3 |
| Logoness threshold | 0.015 |
| Max area fraction | 0.9 в поставляемой конфигурации; 0.6 в части исследовательских прогонов |
| Top-K предложений | 10 |
| Margin | 0.10 |
| Подавление вложенных рамок | включено в части прогонов |

Значения взяты из сохранённых параметров прогонов и констант эксперимента.
Для каждого прогона приоритет имеют его собственные параметры.

## 4. Лица

| Параметр | Значение |
|---|---|
| Модели | MobileFaceNet (M0), ResNet50 (M1), ResNet100 (M2), InsightFace |
| Дообучение | не выполнялось |
| Набор | BFW, 800 человек, 20 000 изображений, 5 фолдов |
| FAR | 10⁻³ |
| Seed инициализации | 7 |
| Интервал | кластерный бутстрэп по людям, 10 000 ресэмплов |
| RFW | M0, M1 и M2; M2 — на A10 |

## 5. Что требует уточнения

- Полный набор аугментаций детектора не вынесен в отдельный конфиг: используется
  случайный горизонтальный flip 0.5, других аугментаций нет.
