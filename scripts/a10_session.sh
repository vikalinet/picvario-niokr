#!/usr/bin/env bash
# Одна сессия на A10: самое необходимое, чтобы не включать сервер на 5 минут.
#
# Что делает:
#   1. проверяет GPU, onnxruntime и веса antelopev2;
#   2. полная детекция BFW (если landmarks.npz ещё нет) — 3–5 мин;
#   3. F04/run_m2.sh — M0/M1/M2 на RFW, включая antelopev2 — 10–15 мин;
#   4. F10, если задан FACES_MODEL_DIR и в нём есть три .onnx — 20–40 мин;
#   5. складывает результаты в work/a10_session_<UTC>.tar.gz.
#
# Запуск из корня репозитория на A10:
#   bash scripts/a10_session.sh
#
# F10 можно выключить: SESSION_F10=0 bash scripts/a10_session.sh
# Если F10 не нужен, но веса уже лежат — всё равно пропустится без флага.
set -euo pipefail
cd "$(dirname "$0")/.."   # корень репозитория
export PYTHONIOENCODING=utf-8
# На A10 системный python не имеет onnxruntime/insightface; рабочий — в venv.
VENV="${A10_VENV:-/root/face_recognition/.venv}"
if [ -f "$VENV/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
    echo "venv: $VENV"
fi
# onnxruntime-gpu ищет libcudnn.so без версии; в venv лежат только .so.9.
# Собираем каталог симлинков и добавляем его в LD_LIBRARY_PATH.
NV="${A10_NVIDIA_LIBS:-/root/face_recognition/.venv/lib/python3.12/site-packages/nvidia}"
if [ -d "$NV" ]; then
    mkdir -p /root/onnxlibs
    for f in "$NV"/cudnn/lib/*.so.* "$NV"/cu13/lib/*.so.*; do
        [ -e "$f" ] || continue
        b=$(basename "$f")
        base=${b%%.so*}
        ln -sf "$f" "/root/onnxlibs/${base}.so"
    done
    export LD_LIBRARY_PATH="/root/onnxlibs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p work
ARCHIVE="work/a10_session_${STAMP}.tar.gz"
LOG="work/a10_session_${STAMP}.log"
EXAMPLES="work/a10_session_${STAMP}/bfw_detections"
RUN_F10="${SESSION_F10:-auto}"
# Полный лог сессии: воспроизводимый след вместо скриншота терминала.
exec > >(tee -a "$LOG") 2>&1

echo "=== A10: проверка окружения ($(date -u +%T)) ==="
nvidia-smi --query-gpu=name,memory.total,utilization.gpu --format=csv,noheader
python - <<'PY'
import onnxruntime as ort
providers = ort.get_available_providers()
print("onnxruntime:", providers)
if "CUDAExecutionProvider" not in providers:
    raise SystemExit("нет CUDAExecutionProvider: установите onnxruntime-gpu")
PY

if [ ! -d "data/raw/rfw/test/txts" ]; then
    echo "Нет data/raw/rfw/test/txts — сначала залейте RFW (1,3 ГБ)." >&2
    exit 2
fi
ANTELOPE="${HOME}/.insightface/models/antelopev2/glintr100.onnx"
if [ ! -f "$ANTELOPE" ] && [ -f "${HOME}/.insightface/models/antelopev2/antelopev2/glintr100.onnx" ]; then
    ANTELOPE="${HOME}/.insightface/models/antelopev2/antelopev2/glintr100.onnx"
fi
if [ ! -f "$ANTELOPE" ]; then
    echo "Нет весов antelopev2: ${HOME}/.insightface/models/antelopev2/glintr100.onnx" >&2
    exit 2
fi

echo "=== 1/3. Полная детекция BFW ($(date -u +%T)) ==="
if [ -f "work/bfw/landmarks.npz" ]; then
    echo "work/bfw/landmarks.npz уже есть — сохраняем только примеры детекции."
    python scripts/detect_bfw.py --device cuda --examples-only \
        --examples-dir "$EXAMPLES" --examples 12 \
        2>&1 | tee work/bfw/detect_examples.log
else
    mkdir -p work/bfw
    python scripts/detect_bfw.py --device cuda \
        --examples-dir "$EXAMPLES" --examples 12 \
        2>&1 | tee work/bfw/detect_full.log
fi

echo "=== 2/3. F04: RFW, M0/M1/M2 ($(date -u +%T)) ==="
bash experiments/faces/F04_rfw_transfer/run_m2.sh

F10_READY=0
if [ "$RUN_F10" != "0" ] && [ -n "${FACES_MODEL_DIR:-}" ]; then
    for name in resnet152.onnx ghostface_nfs.onnx facex_vit_b.onnx; do
        [ -f "$FACES_MODEL_DIR/$name" ] || { F10_READY=0; break; }
        F10_READY=1
    done
fi
if [ "$RUN_F10" != "0" ] && [ "$F10_READY" = "1" ]; then
    echo "=== 3/3. F10: новые бэкбоны ($(date -u +%T)) ==="
    export BFW_EMB="$PWD/work/bfw/emb_buffalo_l.npz"
    export BFW_PAIRS="$PWD/data/raw/bfw/bfw-datatable.csv"
    bash experiments/faces/F10_new_backbones_gap/run.sh
else
    echo "=== 3/3. F10 пропущен: нет FACES_MODEL_DIR или трёх .onnx ==="
fi

echo "=== упаковка артефактов ($(date -u +%T)) ==="
FILES=(
    "$LOG"
    "work/bfw/landmarks.npz"
    "experiments/faces/F04_rfw_transfer/results"
    "experiments/faces/F04_rfw_transfer/summary.json"
    "experiments/faces/F04_rfw_transfer/rfw.md"
)
if [ -d "$EXAMPLES" ]; then
    FILES+=( "$EXAMPLES" )
fi
if [ -d "experiments/faces/F10_new_backbones_gap/results" ]; then
    FILES+=(
        "experiments/faces/F10_new_backbones_gap/results"
        "experiments/faces/F10_new_backbones_gap/summary.json"
    )
fi
tar -czf "$ARCHIVE" "${FILES[@]}" 2>/dev/null || true
echo "Архив: $ARCHIVE"
ls -lh "$ARCHIVE" || true
echo "=== готово ($(date -u +%T)) ==="
