#!/usr/bin/env bash
# L07 — data_budget. Прогон замеров домена «лица» через общий контур.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."   # корень репозитория
EXP="experiments/logos/L07_data_budget"
RESULTS="$EXP/results"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

mkdir -p "$RESULTS"
export LOGO_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант домена faces ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

echo "=== прогон ($(date -u +%T)) ==="
python scripts/research/run.py --exp "$EXP" --run-id "$RUN_ID" \
    --results-dir "$RESULTS" \
    --note "L07: data_budget" \
    -- python scripts/run_experiment_real.py --top-k 10 --tag smoke

echo "=== агрегация ($(date -u +%T)) ==="
python scripts/research/aggregate.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
