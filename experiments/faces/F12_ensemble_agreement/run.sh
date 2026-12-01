#!/usr/bin/env bash
# F12 — ensemble_agreement. Согласие моделей и ансамблевый выигрыш.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."   # корень репозитория
EXP="experiments/faces/F12_ensemble_agreement"
RESULTS="$EXP/results"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

# Наборы BFW лежат вне репозитория: лицензия некоммерческая.
# Готовые эмбеддинги здесь не обязательны: шаг 1 считает отсутствующие сам.
BFW_PAIRS="${BFW_PAIRS:-data/raw/bfw/bfw-datatable.csv}"
if [ ! -f "$BFW_PAIRS" ]; then
    echo "Нет BFW_PAIRS: $BFW_PAIRS" >&2
    exit 2
fi
export BFW_PAIRS

mkdir -p "$RESULTS"
export FACE_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант домена faces ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain faces

# Шаг 1. ITA и эмбеддинги трёх моделей: M0 (buffalo_s), M1 (buffalo_l), M2 (antelopev2).
# Уже посчитанные эмбеддинги не пересчитываются: это часы инференса.
if [ ! -f "work/bfw/ita.npz" ]; then
    echo "=== ITA ($(date -u +%T)) ==="
    python scripts/compute_ita.py --landmarks work/bfw/landmarks.npz
fi
for pack in buffalo_s buffalo_l antelopev2; do
    if [ ! -f "work/bfw/emb_${pack}.npz" ]; then
        echo "=== эмбеддинги ${pack} ($(date -u +%T)) ==="
        python scripts/embed_bfw.py --pack "$pack" --device cuda
    fi
done

# Шаг 2. Анализ расхождений моделей.
echo "=== анализ расхождений ($(date -u +%T)) ==="
python scripts/eval_disagreement.py \
    --light buffalo_s --heavy buffalo_l \
    --ita work/bfw/ita.npz \
    --out "$RESULTS/disagreement_bs_vs_bl.json"

python scripts/eval_disagreement.py \
    --light buffalo_s --heavy antelopev2 \
    --ita work/bfw/ita.npz \
    --out "$RESULTS/disagreement_bs_vs_av2.json"

python scripts/eval_disagreement.py \
    --light buffalo_l --heavy antelopev2 \
    --ita work/bfw/ita.npz \
    --out "$RESULTS/disagreement_bl_vs_av2.json"

# Шаг 3. Метрики по каждой модели для F12 — с аннотацией, что это ансамблевый эксперимент.
for tag in buffalo_s buffalo_l antelopev2; do
    echo "=== метрики ${tag} ($(date -u +%T)) ==="
    python scripts/research/run.py --exp "$EXP" --run-id "${RUN_ID}_${tag}" \
        --results-dir "$RESULTS" \
        --note "F12: ensemble_agreement ${tag}" \
        -- python scripts/measure_faces.py --experiment "$EXP" --tag "$tag" \
             --emb "work/bfw/emb_${tag}.npz" --seed "$SEED"
done

echo "=== агрегация ($(date -u +%T)) ==="
python scripts/research/aggregate.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
