#!/usr/bin/env bash
# L16 — za_detector_matrix. Все детекторы на африканской синтетике.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # корень репозитория
SEED="${SEED:-7}"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

echo "=== детекторы на za_synth, сид ${SEED} ($(date -u +%T)) ==="
python scripts/research/run_model_matrix.py \
    --exp experiments/logos/L16_za_detector_matrix \
    --scenario za_detectors \
    --top-k 10 \
    --seed "$SEED"

echo "=== готово ($(date -u +%T)) ==="
