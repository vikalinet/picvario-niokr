#!/usr/bin/env bash
# L11 — масштаб галереи unseen-классов: 47 / 500 / 2000 / 12140 брендов.
# Запросы не меняются (600 кадров QMUL), меняется только галерея.
set -euo pipefail
export PYTHONUNBUFFERED=1
SEED="${SEED:-8}"
cd "$(dirname "$0")/../../.."
EXP="experiments/logos/L11_gallery_scale"
WORK="work/L01_known_vs_new/seed${SEED}"
MANIFEST="${QMUL_MANIFEST:-$WORK/subset_manifest.json}"
DETECTOR="${DETECTOR_NEW:-$WORK/detector_new.pt}"
ENCODER="${ENCODER_BROAD:-$WORK/siglip_broad}"
IMAGES="${QMUL_IMAGES:-data/raw/qmul_openlogo/JPEGImages}"
OSLD="${OSLD_ROOT:-data/raw/osld}"
RESULTS="$EXP/results/seed${SEED}"
OUT="$RESULTS/gallery_scale.json"

for path in "$MANIFEST" "$DETECTOR" "$ENCODER"; do
    [ -e "$path" ] || { echo "Нет: $path" >&2; exit 2; }
done
[ -d "$OSLD/logo-images" ] || { echo "Нет OSLD: $OSLD/logo-images" >&2; exit 2; }

mkdir -p "$RESULTS"
export LOGO_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain logos

echo "=== масштаб галереи ($(date -u +%T)) ==="
python scripts/research/run.py --exp "$EXP" --run-id "$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}" \
    --results-dir "$RESULTS" --weight "$DETECTOR" \
    --note "L11: галерея 47/500/2000/12140" \
    -- python scripts/research/eval_gallery_scale.py \
        --manifest "$MANIFEST" --qmul-images "$IMAGES" --osld-root "$OSLD" \
        --detector "$DETECTOR" --encoder "$ENCODER" \
        --top-k 10 --sizes 47 500 2000 12140 --seed "$SEED" \
        --out "$OUT"

echo "=== сводка ($(date -u +%T)) ==="
cp "$OUT" "$EXP/summary.json"

echo "=== готово ($(date -u +%T)) ==="
