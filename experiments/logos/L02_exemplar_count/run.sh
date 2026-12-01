#!/usr/bin/env bash
# L02 — сколько эталонов нужно. Кривая mAP и R@1 по k = 0, 1, 3, 5.
# SCENARIO=new (по умолчанию): detector_new + широкий кодировщик, qmul_p_new.
# SCENARIO=known: detector_known + SigLIP known — тот же вопрос для знакомых брендов.
set -euo pipefail
export PYTHONUNBUFFERED=1
SEED="${SEED:-8}"
SCENARIO="${SCENARIO:-new}"
cd "$(dirname "$0")/../../.."
EXP="experiments/logos/L02_exemplar_count"
WORK="work/L01_known_vs_new/seed${SEED}"
MANIFEST="${QMUL_MANIFEST:-$WORK/subset_manifest.json}"
IMAGES="${QMUL_IMAGES:-data/raw/qmul_openlogo/JPEGImages}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}_${SCENARIO}"

if [ "$SCENARIO" = "known" ]; then
    DETECTOR="${DETECTOR_KNOWN:-$WORK/detector_known.pt}"
    ENCODER="${ENCODER_KNOWN:-$WORK/siglip_known}"
    RESULTS="$EXP/results/seed${SEED}_known"
else
    DETECTOR="${DETECTOR_NEW:-$WORK/detector_new.pt}"
    ENCODER="${ENCODER_BROAD:-$WORK/siglip_broad}"
    RESULTS="$EXP/results/seed${SEED}"
fi

for path in "$MANIFEST" "$DETECTOR" "$ENCODER"; do
    [ -e "$path" ] || { echo "Нет: $path" >&2; exit 2; }
done

mkdir -p "$RESULTS"
export LOGO_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

for k in 0 1 3 5; do
    echo "=== k=${k}, ${SCENARIO} ($(date -u +%T)) ==="
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_ex${k}" \
        --results-dir "$RESULTS/ex${k}" --weight "$DETECTOR" \
        --note "L02: ${k} эталонов, ${SCENARIO}" \
        -- python scripts/run_experiment_real.py --top-k 10 --exemplars "$k" \
            --detector finetuned --weights "$DETECTOR" --encoder "$ENCODER" \
            --manifest "$MANIFEST" --text-feature --rule --text-threshold 0.06 \
            --min-final-score 0.0 --background-prototypes 120 --suppress-contained \
            --images-dir "$IMAGES" --tag "ex${k}"
done

echo "=== сводка ($(date -u +%T)) ==="
python scripts/research/summarize_l02.py --exp "$EXP" --seed "$SEED" --scenario "$SCENARIO"

echo "=== готово ($(date -u +%T)) ==="
