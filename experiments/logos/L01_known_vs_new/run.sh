#!/usr/bin/env bash
# L01 — знакомые и новые бренды. Главное число отчёта.
#
# Шаги идут последовательно и каждый переиспользует уже сделанное: снятые
# веса и подготовленные данные не пересоздаются. Измерения оборачиваются в
# scripts/research/run.py — остаются артефакты, git-состояние и окружение.
set -euo pipefail
# Без этого python в фоновом прогоне копит вывод в буфере, и по логу не видно,
# на каком шаге обучение: строки появляются пачками раз в несколько минут.
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/../../.."   # корень репозитория
ROOT="$(pwd)"
EXP="experiments/logos/L01_known_vs_new"
SEED="${SEED:-7}"
WORK="work/L01_known_vs_new/seed${SEED}"
# У каждого сида свой манифест: иначе сид 8 возьмёт разбиение и эталоны от 7.
MANIFEST="$WORK/subset_manifest.json"
SAMPLES="$WORK/samples.json"
# Сид 7 уже лежит в results/ корнем; новые сиды — в results/seedN.
RESULTS="$EXP/results/seed${SEED}"
if [ "$SEED" = "7" ] && [ -d "$EXP/results/known_bal600" ]; then
    RESULTS="$EXP/results"
fi
QMUL="data/raw/qmul_openlogo"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

mkdir -p "$WORK" "$RESULTS"
export LOGO_RESULTS_DIR="$PWD/$RESULTS"

echo "=== 0. проверка констант и тестов ($(date -u +%T)) ==="
python scripts/research/check_constants.py
python -m unittest discover -s tests

echo "=== 1. подготовка данных ($(date -u +%T)) ==="
if [ ! -f "$MANIFEST" ]; then
    python scripts/prepare_qmul_data.py --qmul-root "$QMUL" --out "$WORK" --split-mode finetune \
        --brand-set data/brand_descriptions.json --eval-size 600 --exemplars 5 --dev-size 200 --seed "$SEED"
fi

echo "=== 2. детектор, known (бренды зачёта в обучении) ($(date -u +%T)) ==="
DET_KNOWN="$WORK/detector_known.pt"
if [ ! -f "$DET_KNOWN" ]; then
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_det_known" \
        --results-dir "$RESULTS" --weight "$DET_KNOWN" \
        --note "детектор: все train-кадры" \
        -- python scripts/finetune_detector.py --samples "$SAMPLES" \
            --images "$QMUL/JPEGImages" --epochs 3 --max-images 4000 --seed "$SEED" --output "$DET_KNOWN"
fi

echo "=== 3. детектор, new (бренды зачёта исключены) ($(date -u +%T)) ==="
DET_NEW="$WORK/detector_new.pt"
if [ ! -f "$DET_NEW" ]; then
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_det_new" \
        --results-dir "$RESULTS" --weight "$DET_NEW" \
        --note "детектор: кадры без брендов зачёта" \
        -- python scripts/finetune_detector.py --samples "$SAMPLES" \
            --images "$QMUL/JPEGImages" --epochs 3 --max-images 4000 --seed "$SEED" --exclude-test-brands \
            --manifest "$MANIFEST" --output "$DET_NEW"
fi

echo "=== 4. кодировщик, known ($(date -u +%T)) ==="
ENC_KNOWN="$WORK/siglip_known"
if [ ! -d "$ENC_KNOWN" ]; then
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_enc_known" \
        --results-dir "$RESULTS" --weight "$ENC_KNOWN" \
        --note "SigLIP: обучение с брендами зачёта" \
        -- python scripts/finetune_encoder.py --samples "$SAMPLES" \
            --images "$QMUL/JPEGImages" --loss it+ii --include-test-brands --seed "$SEED" \
            --output "$ENC_KNOWN" --report "$RESULTS/finetune_known.json"
fi

echo "=== 5. кодировщик, broad (без брендов зачёта) ($(date -u +%T)) ==="
ENC_BROAD="$WORK/siglip_broad"
if [ ! -d "$ENC_BROAD" ]; then
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_enc_broad" \
        --results-dir "$RESULTS" --weight "$ENC_BROAD" \
        --note "SigLIP: обучение без брендов зачёта" \
        -- python scripts/finetune_encoder.py --samples "$SAMPLES" \
            --images "$QMUL/JPEGImages" --loss it+ii --seed "$SEED" \
            --output "$ENC_BROAD" --report "$RESULTS/finetune_broad.json"
fi

echo "=== 6. замеры: known и new в двух рабочих точках ($(date -u +%T)) ==="

python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_known_bal600" \
    --results-dir "$RESULTS/known_bal600" --weight "$DET_KNOWN" \
    --note "known, точка «Баланс», 600 кадров" \
    -- python scripts/run_experiment_real.py --top-k 10 --exemplars 5 \
        --detector finetuned --weights "$DET_KNOWN" --encoder "$ENC_KNOWN" \
        --manifest "$MANIFEST" --text-feature --rule --text-threshold 0.06 --min-final-score 1.3 \
        --background-prototypes 120 --suppress-contained --tag known_bal600

python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_known_recall600" \
    --results-dir "$RESULTS/known_recall600" --weight "$DET_KNOWN" \
    --note "known, точка «Полнота», 600 кадров" \
    -- python scripts/run_experiment_real.py --top-k 10 --exemplars 5 \
        --detector finetuned --weights "$DET_KNOWN" --encoder "$ENC_KNOWN" \
        --manifest "$MANIFEST" --text-feature --rule --text-threshold 0.06 --min-final-score 0.0 \
        --background-prototypes 120 --suppress-contained --tag known_recall600

python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_new_bal600" \
    --results-dir "$RESULTS/new_bal600" --weight "$DET_NEW" \
    --note "new, точка «Баланс», 600 кадров" \
    -- python scripts/run_experiment_real.py --top-k 10 --exemplars 5 \
        --detector finetuned --weights "$DET_NEW" --encoder "$ENC_BROAD" \
        --manifest "$MANIFEST" --text-feature --rule --text-threshold 0.06 --min-final-score 1.3 \
        --background-prototypes 120 --suppress-contained --tag new_bal600

python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_new_recall600" \
    --results-dir "$RESULTS/new_recall600" --weight "$DET_NEW" \
    --note "new, точка «Полнота», 600 кадров" \
    -- python scripts/run_experiment_real.py --top-k 10 --exemplars 5 \
        --detector finetuned --weights "$DET_NEW" --encoder "$ENC_BROAD" \
        --manifest "$MANIFEST" --text-feature --rule --text-threshold 0.06 --min-final-score 0.0 \
        --background-prototypes 120 --suppress-contained --tag new_recall600

echo "=== 7. сводка known vs new ($(date -u +%T)) ==="
python scripts/research/summarize_l01_seeds.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
