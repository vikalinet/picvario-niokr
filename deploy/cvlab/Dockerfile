# Образ стенда cvlab.kalinet.tech: логотипы и лица одним приложением
# (src/niokr/api/main.py: логотипы в корне, лица под /faces, интерфейс под /app).
#
#   docker compose -f deploy/cvlab/docker-compose.yml build
#
# Собирается из корня репозитория (см. context в docker-compose.yml).

# Этап 1: интерфейс (frontend/, Next.js) собирается в статику out/. Node нужен
# только здесь — в итоговый образ попадает только каталог out/.
FROM node:24-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Этап 2: сервис — API обоих доменов и собранный интерфейс (под /app).
#
# Python 3.12, не 3.13: torch 2.4.1 из requirements.txt собран до выхода
# 3.13, колёс cp313 у него нет — на 3.13 pip полез бы собирать torch из
# исходников и сборка образа падала бы.
FROM python:3.12-slim
WORKDIR /app

# libgomp1 нужен onnxruntime (домен лиц), без него импорт падает на старте.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    # Веса моделей (OWL-ViT/OWLv2, SigLIP, ~2 ГБ) скачиваются при первом запуске
    # в этот каталог; в docker-compose он вынесен в том, чтобы не качать заново
    # при пересборке образа.
    HF_HOME=/cache/huggingface

# torch отдельно и из отдельного источника: с PyPI приходит сборка с CUDA,
# ~2.5 ГБ и требование к видеокарте, а видеотракта стенду не нужно.
RUN pip install torch==2.4.1 torchvision==0.19.1 \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY src ./src
# Пресеты порогов и словарь брендов: сервис читает их из <корень>/config.
COPY config ./config
# Набор манифестов фактов (data/manifests) — читается src/niokr/domains.py.
COPY data/manifests ./data/manifests
# Сюжетные фоны для синтетики при регистрации бренда (synth/onboarding.py:
# data/backgrounds_context). Без них генерируются только искажения фрагмента,
# а не композиция на фотографии.
COPY data/backgrounds_context ./data/backgrounds_context
# Домен «лица» работает не через пакет insightface (он ломается при сборке без
# Visual Studio), а гоняет ONNX-веса напрямую кодом scripts/live_demo.py —
# face_service/pipeline.py добавляет scripts/ в sys.path и импортирует его.
# scripts/bfw_subgroup_tar.json нужен графику разрыва по подгруппам
# (face_service/api/routes_demo.py).
COPY scripts/live_demo.py scripts/bfw_subgroup_tar.json ./scripts/
COPY --from=frontend /frontend/out ./frontend/out

# Не от root. Каталоги данных создаём заранее и с нужным владельцем: том,
# примонтированный к пустому пути, Docker создаёт от root, и процесс не смог бы
# в него писать. work/ — галерея лиц (face_service/gallery.py: ROOT/work/gallery),
# data/gallery — галерея брендов логотипов (gallery_db.py), .insightface/models —
# ONNX-веса лиц (scripts/live_demo.py: Path.home()/.insightface/models).
RUN useradd --create-home niokr \
    && mkdir -p /data /cache /app/work/gallery /app/data/gallery \
       /home/niokr/.insightface/models \
    && chown -R niokr /data /cache /app/work /app/data /home/niokr
USER niokr

EXPOSE 8000
# start_period с запасом: первая проверка приходит до того, как успеют
# подтянуться веса моделей.
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "niokr.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
