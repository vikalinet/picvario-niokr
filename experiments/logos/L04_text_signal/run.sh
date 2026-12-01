#!/usr/bin/env bash
# L04 — text_signal. Вклад текста бренда при фиксированных детекторе и кодировщике.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # корень репозитория
SEED="${SEED:-7}"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

echo "=== текстовый сигнал, сид ${SEED} ($(date -u +%T)) ==="
python scripts/research/run_model_matrix.py \
    --exp experiments/logos/L04_text_signal \
    --scenario text_signal \
    --top-k 10 \
    --seed "$SEED"

echo "=== готово ($(date -u +%T)) ==="
