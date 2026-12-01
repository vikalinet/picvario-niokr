# Старые проекты и перенесённые результаты

Два исходных проекта — `logo_detection` и `face_recognition` — содержат
эксперименты, результаты которых перенесены в этот репозиторий. Они не
являются прогонами этого репозитория, но и не объявляются недействительными:
это исходные измерения с известным источником.

## Правило

| Источник | Статус в реестре | Как показывать |
|---|---|---|
| `experiments/*/summary.json` этого репозитория | `confirmed` | с `run_id` и интервалом |
| старые `experiments/*/results.json` | `migrated` | с указанием старого проекта и эксперимента |
| текст `НТО_1_этап.docx` | `migrated` | с указанием раздела DOCX |
| `HANDOVER.md`, `notes/decisions.md` | `confirmed` для решений | без чисел или с пометкой |

## `logo_detection`

Ключевые каталоги:

- `experiments/2026-10-27_external_datasets` — внешние наборы, опорная точка.
- `experiments/2026-11-01_detector_encoder_isolation` — перенос дообучения.
- `experiments/2026-11-03_max_area_fraction` — исправление 0,6 → 0,9.
- `experiments/2026-11-05_mixed_detector_training` — подготовлен, не запущен.
- `experiments/2026-11-12_two_stage_paired_screen` — сравнение одно- и
  двухступенчатой схем.
- `experiments/2026-11-17_bayes_gate` — калиброванный гейт и Байес.
- `notes/decisions.md`, `notes/plan.md`, `docs/metodika_izmereniya.md` —
  решения и методика.

Соответствие новым ID:

| Старое | Новое | Что переносится |
|---|---|---|
| `2026-10-27_external_datasets` | `L06` | внешние наборы, FPR |
| `2026-11-01_detector_encoder_isolation` | `L05` | детектор vs кодировщик |
| `2026-11-03_max_area_fraction` | `L08` | эксплуатационный порог |
| `2026-11-12_two_stage_paired_screen` | `L01`/`L05` | выбор архитектуры |
| `2026-11-17_bayes_gate` | `L01`/`L09` | калибровка, отрицательный результат |

## `face_recognition`

- `experiments/2026-10-17_backbones_bfw` — сравнение MobileFaceNet / ResNet50 /
  ResNet100 на BFW.
- `experiments/2026-10-19_compression_skin_tone` — int8 и тон кожи.
- `experiments/2026-10-26_cascade_retrieval` — каскад и галерея.
- `experiments/2026-11-03_rfw_cross_dataset` — перенос на RFW.

Соответствие новым ID:

| Старое | Новое | Что переносится |
|---|---|---|
| `2026-10-17_backbones_bfw` | `F01` | TAR по моделям |
| `2026-10-19_compression_skin_tone` | `F07`/`F02` | int8, подгруппы |
| `2026-10-26_cascade_retrieval` | `F06` | каскад, размер галереи |
| `2026-11-03_rfw_cross_dataset` | `F04` | перенос BFW → RFW |

## Чего не делать

- не копировать старые `results.json` в `experiments/*/summary.json` —
  это создаст ложное впечатление подтверждённого прогона;
- не переносить числа без статуса `migrated`;
- не смешивать старые и новые числа в одной таблице без пометки.
