# picvario-niokr

НИОКР по ИИ-модулю для DAM-платформы Picvario:
распознавание логотипов, распознавание лиц, мультимодальный поиск, с учётом
специфики ЮАР.

Репозиторий содержит **измерительный контур** и **источник отчёта**. Числа в
отчёт попадают только из прогонов: число без пути `run_id → run.json →
metrics.json` в отчёт не идёт.

## Что где

```
docs/
  PROTOCOL.md              правила исследований: домены, метрики, запреты
  SAP.md                   план статистического анализа
  DATASETS.md              сводная таблица наборов, источники и африканские бренды
  EXPERIMENTS.md           реестр L00…L09 / F00…F09, зависимости, порядок
  ARCHITECTURE.md          архитектура продукта, выбор технологий, роль партнёра
  faces/HANDOFF.md         состояние проекта лиц до переноса
  legacy/INDEX.md          старые эксперименты как источник перенесённых фактов
  legacy/PROTOCOL_archive.md  архивная редакция правил (не используется)
  report/
    FORMAT.md              оформление, структура отчёта, маркеры чисел
    GLOSSARY.md            глоссарий и сокращения (русификация терминов)
    REPORT_MAP.md          раздел → факты, машиночитаемая карта
    report_map.yaml        генерируется из report_sections фактов, править вручную нельзя
    MERGE_PLAN.md          слияние НТО_1_этап и отправленного v7
    NTO.md                 единый отчёт по всем модулям
    _fragments/            исходные фрагменты (логотипы, лица), не собираются
    PROGRAM_AND_METHOD.md  ПМИ по ГОСТ 19.301-79 (числа — маркерами)
    PROTOCOL_TESTS.md      протокол испытаний (числа — маркерами)
    ACT_TESTS.md           акт испытаний (числа — маркерами)
    figures/               рисунки, только из summary.json
facts/                     реестр фактов: числа, решения, риски, требования
  logos.yaml, faces.yaml, product.yaml, legal.yaml,
  migrated_logos.yaml, migrated_faces.yaml
.opencode/skills/nto-writer/  локальный скилл правки отчёта (в git не входит)

experiments/
  registry.json            машиночитаемый реестр: домен, вопрос, статус
  _template/               шаблон нового эксперимента
  logos/L00…L09            эксперименты по логотипам
  faces/F00…F12            эксперименты по лицам

src/
  niokr/domains.py         реестр доменов: единственное место, где они различаются
  logo_service/            детекция, кодировщик, синтетика, метрики
  face_service/            конвейер лиц, галерея, метрики, API

scripts/
  research/                контур: common, run, freeze, aggregate, manifest,
                           check_constants, new_experiment, run_all
  report/                  build (единая сборка), documents (состав DOCX),
                           report_map + make_report_map (карта из фактов),
                           sync (факты), render (маркеры), check_report,
                           gost, assemble_docx
  measure_faces.py         замеры лиц по готовым эмбеддингам
  run_experiment_real.py   замеры логотипов
  detect_bfw.py …          подготовка данных лиц
  augment_faces.py         аугментация кропов (освещение, гамма, blur) для F11
  embed_bfw_onnx.py        полные эмбеддинги BFW через ONNX Runtime (CPU/GPU)

config/
  constants.json           константы домена «логотипы»
  faces/constants.json     константы домена «лица»
  presets.json             пресеты порогов детекции логотипов

data/manifests/{logos,faces}  манифесты с хэшами; сами данные не коммитятся
data/raw/                  сырые наборы (qmul, logodet, flickr, osld, bfw, rfw),
                           в git не коммитятся
tests/                     тесты метрик и реестра доменов
```

## Быстрый старт

```bash
python -m unittest discover -s tests              # тесты
python scripts/research/check_constants.py        # код == константы, оба домена
python scripts/report/sync.py --check             # реестр фактов, blocked/gaps
```

Прогон эксперимента:

```bash
# логотипы: нужен torch и веса детектора, поэтому L00 идёт на машине с GPU
bash experiments/logos/L00_smoke/run.sh

# лица: замеры идут по готовым эмбеддингам, GPU не нужен.
# Наборы лежат в data/raw, в git не коммитятся: лицензия некоммерческая.
export BFW_EMB=work/bfw/emb_buffalo_l_n200.npz   # smoke; для F01/F02 нужен полный BFW
export BFW_PAIRS=data/raw/bfw/bfw-datatable.csv
bash experiments/faces/F00_smoke/run.sh
```

Эксперимент сам поднимается до корня репозитория, проверяет константы, пишет
`runs/<run_id>/` и собирает `summary.json`. Прогон без метрик (упавший) остаётся
в `runs/` и явно пропускается при агрегации.

Новый эксперимент:

```bash
python scripts/research/new_experiment.py --id L10 --slug online_registry \
    --question "..." --register
```

Полный перепрогон экспериментов:

```bash
python scripts/research/run_all.py --dry-run          # план и проверка данных
python scripts/research/run_all.py --seeds 7 8 9      # все доступные эксперименты
python scripts/research/run_all.py --only L01 F01     # выборочно
```

Пакетная очередь на ограниченном окне GPU — отдельный план с preflight, логами и
resume: `experiments/run_plan.json`, запуск `scripts/research/run_queue.py`.
Он проверяет GPU, модули и входные файлы до старта, пропускает уже готовые шаги
и в конце пересобирает отчёт:

```bash
python scripts/research/run_queue.py --dry-run
python scripts/research/run_queue.py --only l19 f11 f12
```

Снимки кода не хранятся: вместо них фиксируются git-состояние, окружение и
команда прогона, а перепрогон идёт из текущего дерева.

Отчёт:

```bash
python scripts/report/build.py                   # весь конвейер: проверки → facts.json → DOCX
python scripts/report/build.py --check           # то же без записи DOCX (CI)
python scripts/report/build.py --show            # ещё и показательная версия NTO_show.docx
```

`build.py` по порядку запускает `check_constants.py`, генерацию карты
`make_report_map.py`, `sync.py`, `render.py`, `check_report.py` и
`assemble_docx.py`, останавливаясь на первой ошибке. Отдельные шаги остаются
доступны, но запускать их вручную по одному не нужно.

Собираются четыре DOCX: `NTO.docx` (отчёт), `ПМИ.docx` (ПМИ),
`Протокол_тестирования.docx` (протокол) и `Акт_тестирования.docx` (акт).
Перед сборкой `render.py` подставляет числа из сводок и реестра фактов;
в DOCX маркеров не остаётся, `assemble_docx.py --strict` это проверяет.
Как править текст, не ломая числа, — `docs/report/EDITING.md`.

## Два домена, один контур

Методологический контур общий: git-состояние и окружение, манифесты с хэшами, заморозка,
кластерный bootstrap, парные сравнения, запрет подбора на тесте. Правила
различаются и не смешиваются:

| | Логотипы (L) | Лица (F) |
|---|---|---|
| Основная метрика | mAP@0,5 (VOC) | TAR@FAR=10⁻³ |
| Кластер интервала | кадр | человек |
| Наборы | QMUL-P, FlickrLogos-47, LogoDet-3K, OSLD, LITW; собственные `za_logos`/`za_synth`/`african_brands_dataset` | BFW, RFW |
| Целевой показатель | mAP ≥ 0,78; FPR ≤ 2 % | TAR ≥ 0,90; разрыв ≤ 2 п.п. |

## Правила

- Тест открывается один раз, после `frozen`; пороги подбираются на train/dev.
- Неудачные прогоны не удаляются.
- Числа в отчёт — только маркерами `{{ summary: ID.путь }}`.
- Данные публичных наборов в git не коммитятся: лицензии некоммерческие.
- Данные заказчика не используются до подтверждения правового основания по
  POPIA.

Подробно — `docs/PROTOCOL.md` и `docs/SAP.md`.
