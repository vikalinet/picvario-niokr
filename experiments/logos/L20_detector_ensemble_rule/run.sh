#!/usr/bin/env bash
# L20 — detector_ensemble_rule. Повтор конфигурации прежнего проекта:
# 3 эталона, негативы SigLIP, logoness 0,015, текстовый признак и правило 0,06.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."
EXP="experiments/logos/L20_detector_ensemble_rule"
RESULTS="$EXP/results"
if [ "$SEED" != "7" ]; then
    # Сид 7 лежит в results/ корнем; повторы — в results/seedN, чтобы не затереть его.
    RESULTS="$EXP/results/seed${SEED}"
fi
WORK="work/L20_detector_ensemble_rule/seed${SEED}"
CAL_REF="work/L19_detector_ensemble/seed${SEED}/calibration"
CAL="$WORK/calibration"
DETECTOR="${DETECTOR_NEW:-models/detector_new.pt}"
MANIFEST="${QMUL_MANIFEST:-data/raw/qmul_openlogo/subset_manifest.json}"
IMAGES="${QMUL_IMAGES:-data/raw/qmul_openlogo/JPEGImages}"
ENCODER="${ENCODER_BROAD:-models/siglip_ft_itii}"
NEGATIVES="${NEGATIVES_SIGLIP:-data/negatives/siglip}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

if [ ! -f "$DETECTOR" ] && [ -f "work/L01_known_vs_new/seed${SEED}/detector_new.pt" ]; then
    DETECTOR="work/L01_known_vs_new/seed${SEED}/detector_new.pt"
fi
if [ ! -d "$ENCODER" ] && [ -d "work/L01_known_vs_new/seed${SEED}/siglip_broad" ]; then
    ENCODER="work/L01_known_vs_new/seed${SEED}/siglip_broad"
fi

if [ ! -f "$DETECTOR" ]; then
    echo "Нет весов detector_new: $DETECTOR" >&2
    exit 2
fi
if [ ! -f "$MANIFEST" ]; then
    echo "Нет манифеста QMUL-P: $MANIFEST" >&2
    exit 2
fi
if [ ! -d "$NEGATIVES" ]; then
    echo "Нет негативов SigLIP: $NEGATIVES" >&2
    exit 2
fi

mkdir -p "$RESULTS" "$CAL"
export LOGO_RESULTS_DIR="$RESULTS"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

# Калибровка должна быть той же, что в L19: иначе сравнение «правило против
# без правила» смешается со сменой калибровки.
if [ -f "$CAL_REF/calibration_owlvit.json" ]; then
    CAL="$CAL_REF"
else
    echo "=== калибровка на dev ($(date -u +%T)) ==="
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_calibration" \
        --results-dir "$RESULTS" \
        --note "L20: калибровка на dev (L19 отсутствует)" \
        -- python scripts/fit_detector_calibration.py \
            --manifest "$MANIFEST" \
            --images-dir "$IMAGES" \
            --finetuned-weights "$DETECTOR" \
            --out-dir "$CAL"
fi

COMMON=(
    --top-k 10
    --exemplars 3
    --encoder "$ENCODER"
    --suppress-contained
    --manifest "$MANIFEST"
    --images-dir "$IMAGES"
    --negatives "$NEGATIVES"
    --logoness-threshold 0.015
    --text-feature
    --rule
    --text-threshold 0.06
    --min-final-score 0.0
    --tag
)

run_one() {
    local tag="$1"; shift
    echo "=== ${tag} ($(date -u +%T)) ==="
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_${tag}" \
        --results-dir "$RESULTS" \
        --note "L20: ${tag}" \
        -- python scripts/run_experiment_real.py "${COMMON[@]}" "$tag" "$@"
}

run_one ens_owlvit --detector owlvit
run_one ens_frcnn_new --detector finetuned --weights "$DETECTOR"
for fusion in wbf nms soft_nms proben; do
    run_one "ens_${fusion}" --detector ensemble --weights "$DETECTOR" --fusion "$fusion" \
        --calibration "$CAL/calibration_owlvit.json" "$CAL/calibration_finetuned.json"
done

echo "=== сводка ($(date -u +%T)) ==="
if [ "$SEED" = "7" ]; then
    python scripts/research/summarize_l19.py --exp "$EXP" --seed "$SEED"
else
    python scripts/research/summarize_l19.py --exp "$EXP" --seed "$SEED" \
        --results-dir "$RESULTS" \
        --summary-out "$EXP/summary_seed${SEED}.json" \
        --matrix-out "$EXP/matrix_seed${SEED}.md"
fi

echo "=== готово ($(date -u +%T)) ==="
