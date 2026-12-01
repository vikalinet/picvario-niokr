#!/usr/bin/env bash
# Дымовой тест измерительного контура: 20 кадров, базовая схема.
# Проверяет, что артефакты пишутся и метрики пересчитываются. Научных
# выводов не даёт.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."   # корень репозитория
EXP="experiments/logos/L00_smoke"
RESULTS="$EXP/results"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_smoke"

mkdir -p "$RESULTS"
export LOGO_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py

echo "=== unit-тесты ($(date -u +%T)) ==="
python -m unittest discover -s tests

echo "=== прогон на 20 кадрах ($(date -u +%T)) ==="
python scripts/research/run.py \
    --exp "$EXP" --run-id "$RUN_ID" --results-dir "$RESULTS" \
    --note "дымовой тест, 20 кадров" \
    -- python scripts/run_experiment_real.py \
        --top-k 10 --exemplars 1 --limit 20 --tag smoke

echo "=== агрегация ($(date -u +%T)) ==="
python scripts/research/aggregate.py --exp "$EXP" --resamples 1000

echo "=== готово ($(date -u +%T)) ==="
