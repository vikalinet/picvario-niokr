#!/usr/bin/env bash
# L09 — отрицательные ветки. Проверяемая гипотеза одна:
# синтетические варианты эталонов помогают ли на ЧУЖОМ наборе (LogoDet-3K).
# Схема, веса, эталоны и правило — как в L06; меняется только синтетика.
set -euo pipefail
export PYTHONUNBUFFERED=1
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."
EXP="experiments/logos/L09_negative_results"
CACHE="${PROPOSAL_CACHE:-experiments/logos/L06_external_datasets/cache/logodet_ens.json}"
DETECTOR="${DETECTOR_NEW:-models/detector_new.pt}"
ENCODER="${ENCODER_BROAD:-models/siglip_ft_itii}"
NEGATIVES="${NEGATIVES_FPR:-data/negatives_fpr/picsum}"
RESULTS="$EXP/results/seed${SEED}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

if [ ! -f "$DETECTOR" ] && [ -f "work/L01_known_vs_new/seed${SEED}/detector_new.pt" ]; then
    DETECTOR="work/L01_known_vs_new/seed${SEED}/detector_new.pt"
fi
if [ ! -d "$ENCODER" ] && [ -d "work/L01_known_vs_new/seed${SEED}/siglip_broad" ]; then
    ENCODER="work/L01_known_vs_new/seed${SEED}/siglip_broad"
fi
[ -f "$DETECTOR" ] || { echo "Нет detector_new: $DETECTOR" >&2; exit 2; }
[ -d "$ENCODER" ] || { echo "Нет кодировщика: $ENCODER" >&2; exit 2; }
[ -d "$NEGATIVES" ] || { echo "Нет негативов: $NEGATIVES" >&2; exit 2; }
[ -d "data/raw/logodet_3k/LogoDet-3K" ] || { echo "Нет LogoDet-3K" >&2; exit 2; }

mkdir -p "$RESULTS"
export LOGO_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

run_one() {
    local tag="$1"; shift
    echo "=== ${tag} ($(date -u +%T)) ==="
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_${tag}" \
        --results-dir "$RESULTS" --note "L09: ${tag}" \
        -- python scripts/research/external_datasets_eval.py \
            --dataset logodet --brands 48 --test-limit 1000 \
            --detector finetuned --weights "$DETECTOR" --encoder "$ENCODER" \
            --exemplars 3 --top-k 10 \
            --negative-images "$NEGATIVES" --negative-limit 500 \
            --rule --text-threshold 0.06 --min-final-score 0.0 \
            --text-feature --logoness-threshold 0.015 \
            --proposal-cache "$CACHE" --tag "$tag" "$@"
}

run_one logodet_base_k3
run_one logodet_synth4_k3 --synthetic-per-class 4

echo "=== сводка ($(date -u +%T)) ==="
python scripts/research/summarize_l09.py --exp "$EXP" --seed "$SEED"

echo "=== готово ($(date -u +%T)) ==="
