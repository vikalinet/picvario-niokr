#!/usr/bin/env bash
# L12 — za_local. Сборка синтетики ЮАР и прогон лучшей схемы L01 на ней.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."   # корень репозитория
EXP="experiments/logos/L12_za_local"
RESULTS="$EXP/results"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"

mkdir -p "$RESULTS"
export LOGO_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант домена ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

echo "=== данные: логотипы, фоны, синтетика ($(date -u +%T)) ==="
# Если набор уже собран, повторная сборка не нужна: она ходит в сеть и
# перезаписывает кадры. На чистой машине шаги выполняются по порядку.
if [ ! -f data/raw/za_synth/subset_manifest.json ]; then
    python scripts/research/harvest_za_logos.py --data-root data/raw
    python scripts/research/harvest_za_backgrounds.py --data-root data/raw
    python scripts/research/build_za_synth.py --per-brand 8 --negatives 60 --seed "$SEED"
    python scripts/research/export_za_synth_manifest.py
else
    echo "набор уже собран: data/raw/za_synth/subset_manifest.json"
fi

 echo "=== прогон ($(date -u +%T)) ==="
for SEED in 7 8 9; do
    for K in 1 3 5; do
        python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_seed${SEED}_k${K}" \
            --results-dir "$RESULTS" \
            --note "L12: синтетика ЮАР, сид ${SEED}, k=${K}" \
            -- python scripts/run_experiment_real.py \
                --manifest data/raw/za_synth/subset_manifest.json \
                --images-dir data/raw/za_synth/images --logo-dir data/raw/za_logos \
                --exemplars 1 --synthetic-per-class "$((K - 1))" --seed "$SEED" \
                --background-prototypes 40 --top-k 10 --tag "za_seed${SEED}_k${K}"
    done
    python scripts/research/run.py --exp "$EXP" --run-id "${STAMP}_seed${SEED}_fpr" \
        --results-dir "$RESULTS" --note "L12: FPR, сид ${SEED}" \
        -- python scripts/run_experiment_real.py \
            --manifest data/raw/za_synth/subset_manifest.json \
            --images-dir data/raw/za_synth/images --logo-dir data/raw/za_logos \
            --test-images data/raw/za_synth/negatives --exemplars 1 --seed "$SEED" \
            --tag "za_seed${SEED}_fpr"
done

echo "=== агрегация ($(date -u +%T)) ==="
python scripts/research/aggregate.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
