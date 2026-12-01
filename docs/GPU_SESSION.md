# Сессия на A10: BFW + F01/F02

Цель сессии — получить подтверждённые `F01`/`F02` на полном BFW без снимков
кода и без ручных чисел. Ориентир: **2 часа аренды**, из них полезной работы
10–30 минут, остальное — запас на подключение, перенос и проверку.

## 1. Что должно быть на сервере

- GPU и `nvidia-smi`;
- Python с `onnxruntime-gpu` (или старый venv проекта лиц);
- ONNX-веса `~/.insightface/models/{buffalo_s,buffalo_l,antelopev2}`;
- данные BFW: `data/raw/bfw/noncrop` и `data/raw/bfw/bfw-datatable.csv`;
- код этого репозитория (архив рабочего дерева, не git clone: коммитов ещё нет).

Проверки:

```bash
nvidia-smi
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
ls ~/.insightface/models
ls data/raw/bfw/noncrop | head
ls -lh data/raw/bfw/bfw-datatable.csv
```

Если `CUDAExecutionProvider` в списке нет — поставить `onnxruntime-gpu`:

```bash
pip install onnxruntime-gpu
```

## 2. Проверить старые полные эмбеддинги

На старом сервере они могли остаться:

```bash
ls -lh /root/face_recognition/work/bfw/emb_*.npz
```

Если там есть `emb_buffalo_s.npz`, `emb_buffalo_l.npz`,
`emb_antelopev2.npz` — скопировать в `work/bfw/` и пропустить шаг 3.

## 3. Полные эмбеддинги BFW

Если готовых нет:

```bash
python scripts/embed_bfw_onnx.py --device cuda
```

Ожидаемое время на A10 по старому логу: детекция ~90 с, эмбеддинги
buffalo_s ~21 с, buffalo_l ~30 с, antelopev2 ~43 с.

Проверка:

```bash
ls -lh work/bfw/landmarks.npz work/bfw/emb_*.npz
python - <<'PY'
import numpy as np
for tag in ("buffalo_s", "buffalo_l", "antelopev2"):
    p = f"work/bfw/emb_{tag}.npz"
    try:
        d = np.load(p)
        print(tag, d["emb"].shape)
    except FileNotFoundError:
        print(tag, "нет")
PY
```

## 4. F01/F02 на ResNet50 (M1)

Для первой сессии берём M1 — это основная гипотеза F01. M0/M2 не смешивать в
одном `summary.json`: агрегатор усреднит разные модели как сиды.

```bash
export BFW_PAIRS="$PWD/data/raw/bfw/bfw-datatable.csv"
export BFW_EMB="$PWD/work/bfw/emb_buffalo_l.npz"
export SEED=7

bash experiments/faces/F01_target_tar/run.sh
bash experiments/faces/F02_subgroup_gap/run.sh
```

Проверка результата:

```bash
cat experiments/faces/F01_target_tar/summary.json
cat experiments/faces/F02_subgroup_gap/summary.json
```

## 5. Забрать артефакты

Скопировать на локальную машину:

- `work/bfw/landmarks.npz`;
- `work/bfw/emb_buffalo_s.npz`, `emb_buffalo_l.npz`, `emb_antelopev2.npz`;
- `experiments/faces/F01_target_tar/{summary.json,runs,figures}`;
- `experiments/faces/F02_subgroup_gap/{summary.json,runs,figures}`.

После этого выключить A10.

## 6. Если останется время

M0 (MobileFaceNet) и M2 (ResNet100) запускать **отдельными копиями
эксперимента** или отдельными results-каталогами, чтобы не смешать модели в
одном summary. Это отдельная задача; для первой сессии достаточно M1.

## Ориентир по времени

| Шаг | Время |
|---|---:|
| Подключение, проверки | 10–20 мин |
| Перенос кода/данных | 10–30 мин |
| Эмбеддинги BFW (если нужны) | ~3 мин |
| F01/F02 на одной модели | 10–20 мин |
| Проверка и выгрузка | 10 мин |
| **Итого** | **45–90 мин** |

Арендовать 2 часа с запасом; если всё уже лежит на сервере — хватит 1 часа.

## 7. Сессия L01/L03/L05 (логотипы)

Отдельный сценарий: полный QMUL и две ступени. Порядок важен, потому что
матрицы L03/L05 используют детектор, обученный в L01.

### 7.1. Что должно быть

```bash
/root/venv/bin/python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
ls data/raw/qmul_openlogo/Annotations | wc -l        # 27 083
ls data/raw/qmul_openlogo/JPEGImages | wc -l         # 27 924
ls models/                                            # stage1.pt + symlinks на SigLIP
```

`models/siglip_known_itii` и `models/siglip_ft_itii` — символические ссылки на
`/root/logo_detection/work/…`; сами веса в репозиторий не копируются.

### 7.2. Данные

Если `subset_manifest.json` остался от старой подвыборки — удалить и собрать
заново, иначе оценка пойдёт на 1 344 аннотациях вместо 27 083:

```bash
rm -f data/raw/qmul_openlogo/samples.json data/raw/qmul_openlogo/subset_manifest.json
python scripts/prepare_qmul_data.py --qmul-root data/raw/qmul_openlogo \
  --split-mode finetune --brand-set data/brand_descriptions.json \
  --eval-size 600 --exemplars 5 --dev-size 200 --seed 7
```

Ожидаемо: train 26 483, test 600, кадров с эталонами 235.

### 7.3. L01: два детектора с одинаковым бюджетом

`--max-images 4000` обязателен: без него обучение идёт на 26 483 кадрах и
занимает часы. Одинаковый бюджет у known и new нужен, чтобы разрыв нельзя было
списать на объём данных.

```bash
bash experiments/logos/L01_known_vs_new/run.sh        # сид 7
```

Шаги: 4 замера на 600 кадрах (known/new × «Баланс»/«Полнота») и сводка
`summary.json` с разрывом. Время: два детектора ~32 мин, замеры ~10 мин.

### 7.4. L03 и L05

```bash
bash experiments/logos/L03_encoder_transfer/run.sh    # ~12 мин
bash experiments/logos/L05_detector_vs_encoder/run.sh # ~25 мин
```

L03 требует `work/L01_known_vs_new/seed7/detector_new.pt`. Первая строка L03
считает предложения и кэширует их в `work/L03_encoder_transfer/seed7/`.

Сторонние модели — отдельные эксперименты, ставятся после основных:

```bash
bash experiments/logos/L13_external_encoders/run.sh    # SigLIP2, DINOv2
pip install ultralytics                                 # только для YOLO-World
bash experiments/logos/L14_external_detectors/run.sh    # Grounding DINO, YOLO-World
```

L13 качает ~1,2 ГБ весов, L14 — ~0,7 ГБ. Лицензия YOLO-World — AGPL-3.0:
в отчёт она идёт как точка сравнения, не как рекомендация к поставке.

### 7.5. Забрать артефакты

- `experiments/logos/L01_known_vs_new/{summary.json,known_vs_new.md,results,runs}`;
- `experiments/logos/L03_encoder_transfer/{summary.json,matrix.md,results,runs}`;
- `experiments/logos/L05_detector_vs_encoder/{summary.json,matrix.md,results,runs}`;
- `work/L01_known_vs_new/seed7/detector_{known,new}.pt` — если понадобятся локально.

После этого A10 можно выключать: числа уже в `summary.json`, пересчёт идёт
локально.
