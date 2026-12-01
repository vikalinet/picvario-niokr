#!/usr/bin/env bash
# F03 — calibration. TAR и разрыв при общем пороге, пороге на подгруппу и FSN.
# Только готовые эмбеддинги, GPU не нужен.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."   # корень репозитория
EXP="experiments/faces/F03_calibration"
RESULTS="$EXP/results"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

BFW_PAIRS="${BFW_PAIRS:-data/raw/bfw/bfw-datatable.csv}"
if [ ! -f "$BFW_PAIRS" ]; then
    echo "Нет BFW_PAIRS: $BFW_PAIRS" >&2
    exit 2
fi
mkdir -p "$RESULTS"
export FACE_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант домена faces ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain faces

for spec in "m0:buffalo_s" "m1:buffalo_l" "m2:antelopev2"; do
    tag="${spec%%:*}"; pack="${spec##*:}"
    emb="work/bfw/emb_${pack}.npz"
    if [ ! -f "$emb" ]; then
        echo "Нет эмбеддингов $emb — пропуск $tag"
        continue
    fi
    echo "=== F03 ${tag} ($(date -u +%T)) ==="
    python scripts/research/run.py --exp "$EXP" --run-id "${RUN_ID}_${tag}" \
        --results-dir "$RESULTS" \
        --note "F03: калибровка ${tag}" \
        -- python scripts/research/measure_calibration.py \
            --emb "$emb" --pairs "$BFW_PAIRS" --tag "$tag" --results-dir "$RESULTS"
done

echo "=== сводка ($(date -u +%T)) ==="
python scripts/research/summarize_f03.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
