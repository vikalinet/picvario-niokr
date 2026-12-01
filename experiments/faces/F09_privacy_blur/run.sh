#!/usr/bin/env bash
# F09 — privacy_blur. Контроль, блюр фона и блюр лица на полном BFW.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."
EXP="experiments/faces/F09_privacy_blur"
RESULTS="$EXP/results"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

BFW_PAIRS="${BFW_PAIRS:-data/raw/bfw/bfw-datatable.csv}"
[ -f "$BFW_PAIRS" ] || { echo "Нет BFW_PAIRS: $BFW_PAIRS" >&2; exit 2; }
[ -f work/bfw/landmarks.npz ] || { echo "Нет work/bfw/landmarks.npz" >&2; exit 2; }
mkdir -p "$RESULTS"
export BFW_PAIRS
export FACE_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант домена faces ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain faces

for mode in none background face; do
    echo "=== эмбеддинги privacy_${mode} ($(date -u +%T)) ==="
    python scripts/augment_privacy.py --pack buffalo_l --mode "$mode" --device cuda
    echo "=== метрики privacy_${mode} ($(date -u +%T)) ==="
    python scripts/research/run.py --exp "$EXP" --run-id "${RUN_ID}_privacy_${mode}" \
        --results-dir "$RESULTS" --note "F09: privacy_${mode}" \
        -- python scripts/measure_faces.py --experiment "$EXP" --tag "privacy_${mode}" \
             --emb "work/bfw/emb_buffalo_l_privacy_${mode}.npz" --bootstrap 10000 --seed "$SEED"
done

echo "=== сводка ($(date -u +%T)) ==="
python scripts/research/summarize_f09.py --exp "$EXP"
echo "=== готово ($(date -u +%T)) ==="
