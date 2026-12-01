#!/usr/bin/env bash
# F04 — дополнительный прогон на A10: M2 (antelopev2) на RFW.
#
# Основной run.sh исторически считал M0/M1 на CPU. Этот файл запускает все три
# модели на одном железе (A10): M0/M1 — для сверки, M2 — новый результат.
# Один results-файл на одном железе проще, чем склейка CPU- и GPU-прогонов.
#
# Запуск на A10 из корня репозитория:
#   bash experiments/faces/F04_rfw_transfer/run_m2.sh
#
# После прогона summary.json пересобирается уже с M0/M1/M2.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # корень репозитория
# На A10 системный python не имеет onnxruntime/insightface; рабочий — в venv.
VENV="${A10_VENV:-/root/face_recognition/.venv}"
if [ -f "$VENV/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
fi
# onnxruntime-gpu ищет libcudnn.so без версии; в venv лежат только .so.9.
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
EXP="experiments/faces/F04_rfw_transfer"
RESULTS="$EXP/results"
OUT="$RESULTS/rfw_results_a10.json"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_rfw_a10"
export PYTHONIOENCODING=utf-8

if [ ! -d "data/raw/rfw/test/txts" ]; then
    echo "Нет data/raw/rfw/test/txts — положите RFW (см. docs/DATASETS.md)" >&2
    exit 2
fi

MODEL="${HOME}/.insightface/models/antelopev2/glintr100.onnx"
# В некоторых установках архив распакован с лишним уровнем antelopev2/.
if [ ! -f "$MODEL" ] && [ -f "${HOME}/.insightface/models/antelopev2/antelopev2/glintr100.onnx" ]; then
    MODEL="${HOME}/.insightface/models/antelopev2/antelopev2/glintr100.onnx"
fi
if [ ! -f "$MODEL" ]; then
    echo "Нет весов antelopev2: $MODEL" >&2
    echo "Без них M2 на RFW не посчитать. Проверьте ~/.insightface/models." >&2
    exit 2
fi

echo "=== GPU и onnxruntime ($(date -u +%T)) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python - <<'PY'
import onnxruntime as ort
providers = ort.get_available_providers()
print("onnxruntime:", providers)
if "CUDAExecutionProvider" not in providers:
    raise SystemExit("нет CUDAExecutionProvider: установите onnxruntime-gpu")
PY

mkdir -p "$RESULTS"
export FACE_RESULTS_DIR="$PWD/$RESULTS"

echo "=== проверка констант домена faces ($(date -u +%T)) ==="
python scripts/research/check_constants.py --domain faces

echo "=== RFW: buffalo_s, buffalo_l, antelopev2 ($(date -u +%T)) ==="
python scripts/research/run.py --exp "$EXP" --run-id "$RUN_ID" \
    --results-dir "$RESULTS" \
    --note "F04: RFW на A10, M0/M1/M2, включая antelopev2" \
    -- python scripts/eval_rfw.py \
        --packs buffalo_s buffalo_l antelopev2 \
        --providers CUDAExecutionProvider CPUExecutionProvider \
        --out "$OUT"

echo "=== сводка ($(date -u +%T)) ==="
python scripts/research/summarize_rfw.py --input "$OUT" --exp "$EXP"

echo "=== готово ($(date -u +%T)) ==="
echo "Проверьте $EXP/summary.json: должны быть M0, M1 и M2."
