#!/usr/bin/env bash
# L03 — encoder_transfer. Матрица кодировщиков при одном детекторе.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # корень репозитория
SEED="${SEED:-7}"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

echo "=== матрица кодировщиков, сид ${SEED} ($(date -u +%T)) ==="
python scripts/research/run_model_matrix.py \
    --exp experiments/logos/L03_encoder_transfer \
    --scenario encoders \
    --top-k 10 \
    --seed "$SEED"

echo "=== готово ($(date -u +%T)) ==="
