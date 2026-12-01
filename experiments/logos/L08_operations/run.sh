#!/usr/bin/env bash
# L08 — operations. FPR в двух толкованиях, max_area и скорость в рабочей точке.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."
EXP="experiments/logos/L08_operations"
RESULTS="$EXP/results"
DETECTOR="${DETECTOR_NEW:-models/detector_new.pt}"
MANIFEST="${QMUL_MANIFEST:-data/raw/qmul_openlogo/subset_manifest.json}"
IMAGES="${QMUL_IMAGES:-data/raw/qmul_openlogo/JPEGImages}"
ENCODER="${ENCODER_BROAD:-models/siglip_ft_itii}"
NEGATIVES="${NEGATIVES_FPR:-data/negatives_fpr/picsum}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

if [ ! -f "$DETECTOR" ] && [ -f "work/L01_known_vs_new/seed${SEED}/detector_new.pt" ]; then
    DETECTOR="work/L01_known_vs_new/seed${SEED}/detector_new.pt"
fi
if [ ! -d "$ENCODER" ] && [ -d "work/L01_known_vs_new/seed${SEED}/siglip_broad" ]; then
    ENCODER="work/L01_known_vs_new/seed${SEED}/siglip_broad"
fi
if [ ! -f "$DETECTOR" ] || [ ! -f "$MANIFEST" ] || [ ! -d "$NEGATIVES" ]; then
    echo "Нет данных: detector=$DETECTOR manifest=$MANIFEST negatives=$NEGATIVES" >&2
    exit 2
fi

mkdir -p "$RESULTS"
export LOGO_RESULTS_DIR="$RESULTS"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

COMMON=(
    --top-k 10
    --exemplars 5
    --encoder "$ENCODER"
    --detector finetuned
    --weights "$DETECTOR"
    --suppress-contained
    --rule
    --text-threshold 0.06
    --min-final-score 1.3
    --manifest "$MANIFEST"
    --images-dir "$IMAGES"
)

run_one() {
    local tag="$1"; shift
    echo "=== ${tag} ($(date -u +%T)) ==="
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_${tag}" \
        --results-dir "$RESULTS" --note "L08: ${tag}" \
        -- python scripts/run_experiment_real.py "${COMMON[@]}" --tag "$tag" "$@"
}

for area in 0.6 0.9; do
    run_one "ops_a${area}_pos" --max-area-fraction "$area"
    run_one "ops_a${area}_neg" --max-area-fraction "$area" --test-images "$NEGATIVES"
done

# Сырые находки без порога: только по ним строится кривая FPR, а не одна точка.
run_one "ops_a0.9_pos_raw" --max-area-fraction 0.9 --min-final-score 0.0
run_one "ops_a0.9_neg_raw" --max-area-fraction 0.9 --test-images "$NEGATIVES" --min-final-score 0.0

echo "=== кривая FPR ($(date -u +%T)) ==="
python scripts/research/fpr_curve.py \
    --positives "$RESULTS/predictions_ops_a0.9_pos_raw.json" \
    --negatives "$RESULTS/predictions_ops_a0.9_neg_raw.json" \
    --truth "$RESULTS/truth_ops_a0.9_pos_raw.json" \
    --negative-images "$NEGATIVES" \
    --out "$RESULTS/fpr_curve.json"

echo "=== сводка ($(date -u +%T)) ==="
python scripts/research/summarize_l08.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
