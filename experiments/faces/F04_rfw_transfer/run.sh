#!/usr/bin/env bash
# F04 — rfw_transfer. Независимая проверка разрыва на RFW.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."   # корень репозитория
EXP="experiments/faces/F04_rfw_transfer"
RESULTS="$EXP/results"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

# RFW лежит в data/raw/rfw/test: txt-разметка, пары и landmarks уже в наборе.
# BFW_EMB здесь не нужен: эмбеддинги считаются из кадров RFW.
if [ ! -d "data/raw/rfw/test/txts" ]; then
    echo "Нет data/raw/rfw/test/txts — положите RFW (см. docs/DATASETS.md)" >&2
    exit 2
fi

mkdir -p "$RESULTS"
export FACE_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант домена faces ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain faces

echo "=== RFW: M0 и M1 ($(date -u +%T)) ==="
python scripts/research/run.py --exp "$EXP" --run-id "$RUN_ID" \
    --results-dir "$RESULTS" \
    --note "F04: RFW, buffalo_s и buffalo_l" \
    -- python scripts/eval_rfw.py \
        --packs buffalo_s buffalo_l \
        --out "$RESULTS/rfw_results.json"

echo "=== сводка ($(date -u +%T)) ==="
python scripts/research/summarize_rfw.py \
    --input "$RESULTS/rfw_results.json" \
    --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
