#!/usr/bin/env bash
# F11 — illumination_aug. Аугментация освещения: влияет ли на разрыв по подгруппам.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
SEED="${SEED:-7}"
cd "$(dirname "$0")/../../.."   # корень репозитория
EXP="experiments/faces/F11_illumination_aug"
RESULTS="$EXP/results"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_seed${SEED}"

# Наборы BFW лежат вне репозитория: лицензия некоммерческая.
# Путь по умолчанию — стандартный layout; переменная окружения переопределяет.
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

# Шаг 1. Landmarks: без них не построить выровненный кроп 112×112.
if [ ! -f "work/bfw/landmarks.npz" ]; then
    echo "=== детекция BFW ($(date -u +%T)) ==="
    python scripts/detect_bfw.py --device "${DEVICE:-cuda}"
fi

# Шаг 2. Аугментация и эмбеддинги для M0 и M1.
# augment_faces.py сам выравнивает кроп по landmarks и пишет
# work/bfw/emb_<pack>_<level>.npz в формате embed_bfw.py — отдельный вызов
# embed_bfw.py здесь не нужен и раньше был ошибкой: у него нет --aug-dir.
for pack in buffalo_s buffalo_l; do
    echo "=== аугментация и эмбеддинги ${pack} ($(date -u +%T)) ==="
    python scripts/augment_faces.py \
        --pack "$pack" \
        --device "${DEVICE:-cuda}" \
        --landmarks "work/bfw/landmarks.npz" \
        --levels none gamma_light gamma_strong blur
done

# Шаг 3. Метрики.
# Порог подбирается на исходных (none) эмбеддингах, чтобы сравнение шло
# при одном пороге — это зашито в measure_faces.py для данного эксперимента.
for aug in none gamma_light gamma_strong blur; do
    for tag in buffalo_s_${aug} buffalo_l_${aug}; do
        echo "=== метрики ${tag} ($(date -u +%T)) ==="
        python scripts/research/run.py --exp "$EXP" --run-id "${RUN_ID}_${tag}" \
            --results-dir "$RESULTS" \
            --note "F11: illumination_aug ${tag}" \
            -- python scripts/measure_faces.py --experiment "$EXP" --tag "$tag" \
                 --emb "work/bfw/emb_${tag}.npz" --seed "$SEED"
    done
done

echo "=== агрегация ($(date -u +%T)) ==="
python scripts/research/aggregate.py --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
