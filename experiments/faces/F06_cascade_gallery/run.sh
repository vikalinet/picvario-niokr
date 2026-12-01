#!/usr/bin/env bash
# F06 — cascade_gallery. Прогон замеров домена «лица» через общий контур.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."   # корень репозитория
EXP="experiments/faces/F06_cascade_gallery"
RESULTS="$EXP/results"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

# Наборы BFW лежат вне репозитория: лицензия некоммерческая.
: "${BFW_EMB:?задайте BFW_EMB — путь к npz с эмбеддингами BFW}"
: "${BFW_PAIRS:?задайте BFW_PAIRS — путь к bfw-datatable.csv}"

mkdir -p "$RESULTS"
export FACE_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант домена faces ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain faces

echo "=== прогон ($(date -u +%T)) ==="
python scripts/research/run.py --exp "$EXP" --run-id "$RUN_ID" \
    --results-dir "$RESULTS" \
    --note "F06: cascade_gallery" \
    -- python scripts/measure_faces.py --experiment "$EXP" --seed "$SEED"

echo "=== агрегация ($(date -u +%T)) ==="
python scripts/research/aggregate.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
