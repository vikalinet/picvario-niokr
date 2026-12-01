#!/usr/bin/env bash
# L06 — external_datasets. Перенос на FlickrLogos-47 и LogoDet-3K.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."
EXP="experiments/logos/L06_external_datasets"
RESULTS="$EXP/results"
CACHE="$EXP/cache"
DETECTOR="${DETECTOR_NEW:-models/detector_new.pt}"
ENCODER="${ENCODER_BROAD:-models/siglip_ft_itii}"
NEGATIVES="${NEGATIVES_FPR:-data/negatives_fpr/picsum}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

if [ ! -f "$DETECTOR" ] && [ -f "work/L01_known_vs_new/seed${SEED}/detector_new.pt" ]; then
    DETECTOR="work/L01_known_vs_new/seed${SEED}/detector_new.pt"
fi
if [ ! -d "$ENCODER" ] && [ -d "work/L01_known_vs_new/seed${SEED}/siglip_broad" ]; then
    ENCODER="work/L01_known_vs_new/seed${SEED}/siglip_broad"
fi
[ -f "$DETECTOR" ] || { echo "Нет detector_new: $DETECTOR" >&2; exit 2; }
[ -d "$NEGATIVES" ] || { echo "Нет негативов: $NEGATIVES" >&2; exit 2; }

mkdir -p "$RESULTS" "$CACHE"
export LOGO_RESULTS_DIR="$RESULTS"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

run_one() {
    local tag="$1"; shift
    echo "=== ${tag} ($(date -u +%T)) ==="
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_${tag}" \
        --results-dir "$RESULTS" --note "L06: ${tag}" \
        -- python scripts/research/external_datasets_eval.py --tag "$tag" "$@"
}

# Основная схема: detector_new + дообученный SigLIP, правило 0,06.
for dataset in flickr47 logodet; do
    extra=()
    if [ "$dataset" = "logodet" ]; then
        extra=(--brands 48 --test-limit 1000)
    fi
    for k in 1 3 5; do
        run_one "${dataset}_ens_k${k}" \
            --dataset "$dataset" "${extra[@]}" \
            --detector finetuned --weights "$DETECTOR" \
            --encoder "$ENCODER" --exemplars "$k" --top-k 10 \
            --negative-images "$NEGATIVES" --negative-limit 500 \
            --rule --text-threshold 0.06 --min-final-score 0.0 \
            --text-feature --logoness-threshold 0.015 \
            --proposal-cache "$CACHE/${dataset}_ens.json"
    done
done

# Базовая схема: OWL-ViT + zero-shot SigLIP, только для сравнения.
for dataset in flickr47 logodet; do
    extra=()
    if [ "$dataset" = "logodet" ]; then
        extra=(--brands 48 --test-limit 1000)
    fi
    run_one "${dataset}_base_k3" \
        --dataset "$dataset" "${extra[@]}" \
        --detector owlvit --encoder google/siglip-base-patch16-224 \
        --exemplars 3 --top-k 10 --margin-threshold 0.10 --logoness-threshold 0.015 \
        --negative-images "$NEGATIVES" --negative-limit 500 \
        --proposal-cache "$CACHE/${dataset}_base.json"
done

echo "=== сводка ($(date -u +%T)) ==="
python scripts/research/summarize_l06.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
