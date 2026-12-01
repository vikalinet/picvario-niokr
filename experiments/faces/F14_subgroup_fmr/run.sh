#!/usr/bin/env bash
# F14 — subgroup_fmr. Пересчёт по сохранённым эмбеддингам BFW, без GPU.
# После первого запуска файл не меняется; изменение схемы — новый ID.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # корень репозитория
export PYTHONIOENCODING=utf-8

python scripts/measure_faces_subgroups.py
