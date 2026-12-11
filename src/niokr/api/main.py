"""Единое веб-приложение НИОКР: логотипы и лица.

Логотипы — в корне (маршруты /brands, /api/detect, /api/video-checks и т. д.),
лица — под /faces (/faces/api/gallery, /faces/api/search и т. д.).

Запуск:
    uvicorn niokr.api.main:app --reload --port 8000 --app-dir src
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

# ── логотипы ────────────────────────────────────────────────────────────────
from logo_service.annotation.dataset import DATASET_DIR
from logo_service.annotation.db import get_engine
from logo_service.api.routes_brands import router as brands_router
from logo_service.api.routes_checks import router as checks_router
from logo_service.api.routes_classes import router as classes_router
from logo_service.api.routes_dataset import router as dataset_router
from logo_service.api.routes_detect import router as detect_router
from logo_service.api.routes_research import router as research_router
from logo_service.api.routes_video_checks import router as video_checks_router
from logo_service.api.routes_web import router as web_router
from sqlalchemy import text

# ── объединённый поиск ──────────────────────────────────────────────────────
from niokr.api.routes_combined import router as combined_router

# ── лица ────────────────────────────────────────────────────────────────────
from face_service.api.routes_demo import router as face_demo_router
from face_service.api.routes_gallery import router as face_gallery_router
from face_service.api.routes_group import router as face_group_router
from face_service.api.routes_search import router as face_search_router
from face_service.api.routes_video import router as face_video_router

# Статическая сборка фронтенда (Next.js, npm run build → frontend/out).
FRONTEND_BUILD = Path(__file__).resolve().parents[3] / "frontend" / "out"

app = FastAPI(
    title="picvario НИОКР",
    description="Единый сервис: распознавание логотипов и лиц",
    version="0.1.0",
)

# CORS для разработки (next dev на другом порту).
_ALL_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("NIOKR_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if _ALL_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ALL_ORIGINS,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# ── логотипы: в корне ───────────────────────────────────────────────────────
app.include_router(classes_router)
app.include_router(checks_router)
app.include_router(video_checks_router)
app.include_router(brands_router)
app.include_router(detect_router)
app.include_router(research_router)
app.include_router(web_router)
app.include_router(dataset_router)

# ── лица: под /faces ────────────────────────────────────────────────────────
_FACES = "/faces"
app.include_router(face_demo_router, prefix=_FACES)
app.include_router(face_gallery_router, prefix=_FACES)
app.include_router(face_search_router, prefix=_FACES)
app.include_router(face_group_router, prefix=_FACES)
app.include_router(face_video_router, prefix=_FACES)

# ── объединённый поиск: в корне, обращается к обоим доменам сразу ───────────
app.include_router(combined_router)

# Демо-ассеты лиц (work/demo) — только если каталог существует.
_DEMO_ASSETS = Path(__file__).resolve().parents[3] / "work" / "demo"
if _DEMO_ASSETS.exists():
    app.mount("/faces/demo", StaticFiles(directory=_DEMO_ASSETS), name="demo-assets")

# Фронтенд (Next.js, статическая сборка) — под /app. Один билд покрывает оба
# домена: страницы логотипов в корне сборки, страницы лиц — в разделе /faces,
# поэтому отдельная раздача для лиц не нужна.
if FRONTEND_BUILD.exists():
    app.mount("/app", StaticFiles(directory=FRONTEND_BUILD, html=True), name="app-ui")


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/app/")


logger = logging.getLogger(__name__)


def _database_available() -> bool:
    """Проверка БД только когда набор настроен: режиму детекции база не нужна."""
    if not os.environ.get("LOGO_DATABASE_URL", "").strip():
        return True
    try:
        engine = get_engine(DATASET_DIR)
        with engine.connect() as connection:
            connection.execute(text("select 1"))
    except Exception as error:
        logger.warning("health: database check failed: %s", type(error).__name__)
        return False
    return True


@app.get("/health", tags=["health"])
def health() -> JSONResponse:
    if _database_available():
        return JSONResponse({"status": "ok"})
    return JSONResponse({"status": "error", "database": "unavailable"}, status_code=503)
