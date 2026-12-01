#!/usr/bin/env bash
# L14 — external_detectors. Сторонние детекторы при одном кодировщике.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # корень репозитория
SEED="${SEED:-7}"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

echo "=== сторонние детекторы, сид ${SEED} ($(date -u +%T)) ==="
python scripts/research/run_model_matrix.py \
    --exp experiments/logos/L14_external_detectors \
    --scenario external_detectors \
    --top-k 10 \
    --seed "$SEED"

echo "=== готово ($(date -u +%T)) ==="
