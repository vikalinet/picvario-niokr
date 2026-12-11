"""Объединённый поиск: маршрут, его подключение и фронтенд должны сойтись.

Сам запрос требует тяжёлых моделей обоих доменов, поэтому здесь проверяется
только то, что ломается чаще всего и молча: маршрут объявлен, подключён к
единому приложению, доступен фронтенду в режиме разработки и вызывается тем
путём, которым объявлен.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_ROUTE = "/api/combined/search"


class RouteTest(unittest.TestCase):
    """Маршрут объявлен и подключён к единому приложению."""

    def test_route_declared(self):
        source = (ROOT / "src/niokr/api/routes_combined.py").read_text(encoding="utf-8")
        self.assertIn(f'@router.post("{_ROUTE}")', source)

    def test_route_attached_to_app(self):
        main = (ROOT / "src/niokr/api/main.py").read_text(encoding="utf-8")
        self.assertIn("from niokr.api.routes_combined import router as combined_router", main)
        self.assertIn("app.include_router(combined_router)", main)

    def test_route_not_under_faces_prefix(self):
        """Маршрут обращается к обоим доменам, поэтому он в корне, а не под /faces."""
        main = (ROOT / "src/niokr/api/main.py").read_text(encoding="utf-8")
        # include_router(combined_router) не должен иметь prefix
        self.assertNotIn("app.include_router(combined_router, prefix=", main)


class PipelineTest(unittest.TestCase):
    """Конвейер логотипов должен содержать метод поиска по описанию."""

    def test_pipeline_has_text_search(self):
        source = (ROOT / "src/logo_service/pipeline.py").read_text(encoding="utf-8")
        self.assertIn("def search_text(self, query: str", source)


class FrontendTest(unittest.TestCase):
    """Фронтенд: страница, клиент и dev-прокси должны быть согласованы."""

    def test_page_and_layout_exist(self):
        self.assertTrue(
            (ROOT / "frontend/src/app/search/page.tsx").exists(),
            "страница объединённого поиска не найдена",
        )
        self.assertTrue(
            (ROOT / "frontend/src/app/search/layout.tsx").exists(),
            "layout страницы не найден",
        )

    def test_client_calls_correct_route(self):
        client = (ROOT / "frontend/src/lib/search.ts").read_text(encoding="utf-8")
        self.assertIn(_ROUTE, client)

    def test_dev_proxy_covers_the_route(self):
        """next.config.ts уже переписывает /api/* — маршрут должен остаться под ним."""
        config = (ROOT / "frontend/next.config.ts").read_text(encoding="utf-8")
        self.assertIn('{ source: "/api/:path*"', config)

    def test_nav_links_mention_combined_search(self):
        """Оба раздела должны иметь ссылку на объединённый поиск."""
        detect_shell = (ROOT / "frontend/src/components/detect/DetectShell.tsx").read_text(encoding="utf-8")
        self.assertIn('href="/search"', detect_shell)
        faces_shell = (ROOT / "frontend/src/components/faces/FacesShell.tsx").read_text(encoding="utf-8")
        self.assertIn('href="/search"', faces_shell)

    def test_main_page_mentions_combined_search(self):
        self.assertIn('href="/search"', (ROOT / "frontend/src/app/page.tsx").read_text(encoding="utf-8"))
