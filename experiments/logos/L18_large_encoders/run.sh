#!/usr/bin/env bash
# L18 — large_encoders. Крупные и быстрые кодировщики при одном детекторе.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # корень репозитория
SEED="${SEED:-7}"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

echo "=== крупные кодировщики, сид ${SEED} ($(date -u +%T)) ==="
python scripts/research/run_model_matrix.py \
    --exp experiments/logos/L18_large_encoders \
    --scenario large_encoders \
    --top-k 10 \
    --seed "$SEED"

echo "=== готово ($(date -u +%T)) ==="
