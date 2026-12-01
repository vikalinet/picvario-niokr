#!/usr/bin/env bash
# F10 — new_backbones_gap. Новые модели M5–M7 против текущего стека.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."   # корень репозитория
EXP="experiments/faces/F10_new_backbones_gap"
RESULTS="$EXP/results"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

# Наборы BFW лежат вне репозитория: лицензия некоммерческая.
: "${BFW_EMB:?задайте BFW_EMB — путь к npz с эмбеддингами BFW (M1 уже посчитан)}"
: "${BFW_PAIRS:?задайте BFW_PAIRS — путь к bfw-datatable.csv}"
# Весов M5–M7 в реестре InsightFace нет — они скачиваются отдельно (см. DATASETS.md),
# путь к папке с .onnx задаётся явно.
: "${FACES_MODEL_DIR:?задайте FACES_MODEL_DIR — папка с resnet152/ghostface/vit .onnx}"

mkdir -p "$RESULTS"
export FACE_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант домена faces ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain faces

# Шаг 1. Эмбеддинги новых моделей (GPU; только для моделей, которых ещё нет в work/bfw).
for spec in "ir152:resnet152.onnx" "ghostface:ghostface_nfs.onnx" "vitb:facex_vit_b.onnx"; do
    name="${spec%%:*}"; file="${spec##*:}"
    if [ ! -f "work/bfw/emb_${name}.npz" ]; then
        echo "=== эмбеддинги ${name} ($(date -u +%T)) ==="
        python scripts/embed_bfw.py --onnx "$FACES_MODEL_DIR/$file" --name "$name" --device cuda
    fi
done

# Шаг 2. Метрики по готовым эмбеддингам — по каждой модели эксперимента.
for tag in buffalo_l ir152 ghostface vitb; do
    echo "=== прогон ${tag} ($(date -u +%T)) ==="
    python scripts/research/run.py --exp "$EXP" --run-id "${RUN_ID}_${tag}" \
        --results-dir "$RESULTS" \
        --note "F10: new_backbones_gap ${tag}" \
        -- python scripts/measure_faces.py --experiment "$EXP" --tag "$tag" \
             --emb "work/bfw/emb_${tag}.npz" --seed "$SEED"
done

echo "=== агрегация ($(date -u +%T)) ==="
python scripts/research/aggregate.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
