#!/usr/bin/env bash
# L15 — multimodal_search. Свободный поиск по описанию на отложенных кадрах.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # корень репозитория
SEED="${SEED:-7}"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

echo "=== свободный поиск, сид ${SEED} ($(date -u +%T)) ==="
python scripts/research/eval_multimodal_search.py \
    --proposals "work/L04_text_signal/seed${SEED}/proposals_detector_new_k10_nall.json" \
    --encoder models/siglip_ft_itii \
    --queries data/search_queries.json \
    --top-k 10 \
    --out experiments/logos/L15_multimodal_search

echo "=== готово ($(date -u +%T)) ==="
