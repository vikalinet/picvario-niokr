# L12 — что осталось до прогона

Набор собран и лежит на диске: `data/raw/za_synth/` (1048 кадров, 60 негативов),
`data/raw/za_logos/` (133 файла), `data/raw/za_backgrounds/` (834 фона),
манифест `data/manifests/logos/za_synth.json` (test 517 / dev 249 / train 282,
130 брендов в оценке). Дальше — только код прогона и запуск.

## 1. `scripts/run_experiment_real.py`: убрать хардкод QMUL

Сейчас жёстко зашито:

- `RAW_DIR = data/raw/qmul_openlogo`, читается `RAW_DIR/subset_manifest.json`;
- `IMAGES_DIR = RAW_DIR/JPEGImages` — и кадры оценки, и источник эталонов;
- в `build_gallery(...)` передаётся `IMAGES_DIR` (строка ~363).

Нужно добавить:

- `--manifest PATH` — описание выборки в формате
  `{test: [...], dev: [...], exemplars: [...]}` (как у `prepare_qmul_data.py`),
  по умолчанию — прежний `RAW_DIR/subset_manifest.json`;
- `--images-dir PATH` — каталог кадров (по умолчанию `IMAGES_DIR`), он же идёт
  в `build_gallery` вместо модульной константы.

## 2. Экспорт za_synth в формат прогона

Нового файла `subset_manifest.json` у za_synth нет. Нужен экспорт (отдельный
скрипт или ветка в `build_za_synth.py`), который из `data/raw/za_synth/inventory.json`
собирает:

- `test` / `dev` — записи `{file, width, height, detections: [{label, bbox_rel}]}`;
  в `inventory.json` есть `split` и `detections`, но **нет `width`/`height`** —
  размеры читать через PIL по файлу кадра;
- `exemplars` — см. п. 3 (готовые логотипы, а не кропы из кадров).

Манифест `za_synth.json` для этого не подходит: `frames`/`dev_frames` содержат
только `file` и `sha256`, без размеров и разметки.

## 3. Эталоны из `data/raw/za_logos/`

`build_gallery()` умеет только нарезать кропы из кадров по `manifest["exemplars"]`
(`file` + `bbox_rel`). Для za_synth эталон — чистый логотип из `za_logos/`,
а не вклеенный в сцену фрагмент.

Варианты:

- предпочтительно: `--logo-dir data/raw/za_logos` в `run_experiment_real.py`,
  регистрация файлов напрямую через `load_logos()` из `build_za_synth.py`
  (там уже есть `cut_on_flat_background()` для файлов без альфы);
- либо собрать `--exemplar-set` в формате `exemplar_crops()`
  (`{image_catalog, sets:{key:{brand:[{file,bbox}]}}}`), bbox = весь файл.

Учесть k=1/3/5 из спеки: при одном файле на бренд k>1 закрывается
`--synthetic-per-class` (`augment_exemplar`), это и есть SY2 из схемы.

## 4. `run.sh` L12

Текущий вызов `--test-images data/raw/za_synth/images --exemplars 3` не работает:
`--test-images` грузит кадры с пустыми `detections` (mAP не посчитать), а
эталоны всё равно берутся из QMUL, которого нет.

Нужно:

- кадры оценки — через новый `--manifest`/`--images-dir` (split test из inventory);
- эталоны — через `--logo-dir`;
- k = 1, 3, 5 и сиды 7/8/9 — как в `experiment.json`;
- отдельный прогон по `data/raw/za_synth/negatives` для FPR (H3);
- фоновые прототипы брать из dev-кадров (`--eval-set dev`), а не из test.

## 5. Спека

- `experiment.json` → `datasets[0].manifest_sha256`: сейчас заглушка,
  подставить sha256 от `data/manifests/logos/za_synth.json`
  (считать после финальной пересборки, иначе значение устареет).

## 6. Прогон

- torch/transformers на этой машине нет (PIL/numpy/scipy есть), GPU тоже нет;
- 8 GB RAM: сборка кадров уже упиралась в память, инференс на 517 кадрах
  локально не гарантирован;
- план: перенести `data/raw/za_logos`, `za_backgrounds`, `za_synth` и
  `data/manifests/logos/za_synth.json` на машину с GPU, там `bash
  experiments/logos/L12_za_local/run.sh`.

## 7. Ограничение для отчёта

Набор синтетический: проверяет узнавание знака на правдоподобной сцене, но не
заменяет реальный домен. Для валидного вывода нужны 200–300 реальных
юар-фотографий от партнёра (Phungela Holdings). Уже зафиксировано в README и в
поле `limitations` манифеста.
