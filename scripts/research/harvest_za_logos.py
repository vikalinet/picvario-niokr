"""Собирает логотипы южноафриканских брендов из Wikimedia Commons.

Источник — категория ``Category:Logos of companies of South Africa`` и её
подкатегории (151 файл на момент 2026-11-18). Ручной список EXTRA_FILES
добавляет бренды, которых в категории нет, но которые важны для партнёра:
банки, телеком, ретейл, страхование, медицина, FMCG.

Отобранные файлы скачиваются в ``data/raw/za_logos/`` (в git не коммитится),
рядом пишется ``manifest.json`` с sha256, размером и лицензией каждого файла.

SVG на Commons отдаётся как PNG-превью стандартной ширины: это и нужен нам
растровый вход с прозрачностью, поэтому отдельный растеризатор не требуется.

    python scripts/research/harvest_za_logos.py --dry-run
    python scripts/research/harvest_za_logos.py --data-root data/raw

Троттлинг обязателен: Commons отвечает 429 на пачку быстрых запросов к API.
Отдельная ловушка — оригиналы: файл, который уже ширины превью, отдаётся
ссылкой на upload.wikimedia.org, а этот хост держит свой, куда более строгий
лимит (429 с Retry-After 600). Скрипт поэтому просит превью меньшей ширины,
которое лежит на thumb.wikimedia.org и отдаётся без блокировок.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, now_iso  # noqa: E402

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "picvario-niokr-logo-harvest/0.1 (research, non-commercial)"
CATEGORY = "Category:Logos of companies of South Africa"

RENDER_WIDTH = 500
REQUEST_PAUSE_S = 1.5
DOWNLOAD_PAUSE_S = 3.0
RETRIES = 4

EXTRA_FILES: dict[str, str] = {
    "shoprite": "ShopRite Logo.png",
    "standard_bank": "Standard Bank Headquarters logo at Johannesburg.jpg",
    "nedbank": "NEDBANK N SYMBOL CMYK.jpg",
    "takealot": "Takealot logo.svg",
    "mediclinic": "Mediclinicgrouplogo.png",
    "airlink": "Airlink PNG logo.png",
    "bidvest": "Bidvest-insurance-logo.png",
    "superspar": "SUPERSPAR-Logo.png",
    "kwikspar": "KWIKSPAR-Logo.png",
}

STOP_WORDS = {
    "logo", "logotype", "logos", "brand", "symbol", "mark", "wordmark",
    "new", "old", "official", "current", "alternative", "final", "used",
    "vector", "cmyk", "rgb", "ar21", "icon", "stacked", "full", "colour",
    "color", "vertical", "verticle", "main", "primary", "colophon", "print",
    "banner", "web", "website", "image", "file", "slogan",
    "small", "white", "black", "text", "word", "letter", "letters",
    "company", "companies", "corporation", "corp", "holdings", "group",
    "limited", "ltd", "plc", "npc", "pty", "ltda",
}
STOP_SUFFIXES = ("logo", "logotype", "brand", "symbol", "mark", "wordmark", "colophon")

BRAND_OVERRIDE: dict[str, str] = {
    "cell c": "cell_c",
    "cellc": "cell_c",
    "telkomsa": "telkom",
    "telkom": "telkom",
    "suid afrikaanse lugdiens": "south_african_airways",
    "south african airways": "south_african_airways",
    "muggbean": "mugg_bean",
    "frankie pappas": "frankie_pappas",
    "frankiepappas": "frankie_pappas",
    "shoprite isle of man": "shoprite",
    "sasfin bank": "sasfin",
    "mtn": "mtn",
    "glc": "glc",
}


def api_call(params: dict, timeout: int = 60) -> dict:
    """Запрос к MediaWiki API с троттлингом и повтором при 429."""
    url = API + "?" + urllib.parse.urlencode(dict(params, format="json", maxlag=5))
    for attempt in range(RETRIES):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            time.sleep(REQUEST_PAUSE_S)
            return payload
        except urllib.error.HTTPError as error:
            if error.code == 429 and attempt < RETRIES - 1:
                wait = 25 * (attempt + 1)
                print(f"    429 Too Many Requests, пауза {wait} c", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Commons не отвечает после {RETRIES} попыток: {url}")


def category_files(category: str, max_depth: int = 2) -> list[str]:
    """Имена файлов категории и подкатегорий (рекурсивно, с защитой от цикла)."""
    titles: list[str] = []
    seen: set[str] = set()

    def members(cat: str, ctype: str) -> list[dict]:
        out, cont = [], None
        while True:
            params = dict(
                action="query", list="categorymembers", cmtitle=cat, cmlimit=500, cmtype=ctype
            )
            if cont:
                params.update(cont)
            data = api_call(params)
            out += data.get("query", {}).get("categorymembers", [])
            cont = data.get("continue")
            if not cont:
                break
        return out

    def walk(cat: str, depth: int) -> None:
        if depth > max_depth or cat in seen:
            return
        seen.add(cat)
        titles.extend(m["title"] for m in members(cat, "file"))
        for sub in members(cat, "subcat"):
            walk(sub["title"], depth + 1)

    walk(category, 0)
    return titles


def strip_extension(name: str) -> str:
    return re.sub(r"\.(svg|png|jpe?g|gif|webp|tiff?)$", "", name, flags=re.I)


def normalize_key(title: str) -> str:
    """Ключ бренда из имени файла: без расширения, оформления и годов."""
    base = strip_extension(title.replace("File:", ""))
    base = re.sub(r"\(.*?\)", " ", base)
    base = re.sub(r"\b(?:19|20)\d\d\b", " ", base)
    base = re.sub(r"[-_.\s]+", " ", base).strip().lower()
    base = re.sub(r"[^a-z ]", "", base)
    base = re.sub(r"logos|logotype|logo", " ", base)
    tokens = [t for t in base.split() if t and t not in STOP_WORDS]
    while tokens and tokens[0] in ("of", "the"):
        tokens.pop(0)
    while tokens and tokens[-1] in STOP_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def brand_for(title: str) -> str | None:
    """Имя бренда по файлу: нормализация, затем точный override."""
    key = normalize_key(title)
    if not key:
        return None
    return BRAND_OVERRIDE.get(key, key).replace(" ", "_")


def preferred(candidates: list[str]) -> str:
    """Из нескольких файлов одного бренда — тот, что надёжнее передаёт знак.

    Приоритет: растр (PNG/JPG) над SVG, внутри — по имени: вариант без
    служебных слов («wordmark», «white», «black») предпочтён полному.
    """
    def rank(title: str) -> tuple[int, int, int]:
        raster = 1 if re.search(r"\.(png|jpe?g)$", title, flags=re.I) else 0
        plain = 0 if re.search(r"white|black|small|text|cmyk|rgb", title, flags=re.I) else 1
        return (raster, plain, -len(title))

    return max(candidates, key=rank)


def file_info(titles: list[str]) -> dict[str, dict]:
    """imageinfo пачками по 50: URL превью, размер, mime, лицензия."""
    out: dict[str, dict] = {}
    for start in range(0, len(titles), 50):
        chunk = titles[start : start + 50]
        data = api_call(
            dict(
                action="query",
                titles="|".join(chunk),
                prop="imageinfo",
                iiprop="url|size|mime|extmetadata",
                iiurlwidth=RENDER_WIDTH,
            )
        )
        for page in data.get("query", {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata") or {}
            out[page.get("title", "")] = {
                "url": info.get("thumburl") or info.get("url"),
                "width": info.get("width"),
                "height": info.get("height"),
                "mime": info.get("mime"),
                "license": (meta.get("LicenseShortName") or {}).get("value", ""),
            }
    return out


def thumb_url(title: str, width: int) -> str | None:
    """URL превью заданной ширины или None, если MediaWiki отдаёт оригинал."""
    data = api_call(
        dict(action="query", titles=title, prop="imageinfo", iiprop="url", iiurlwidth=width)
    )
    page = list(data.get("query", {}).get("pages", {}).values())[0]
    info = (page.get("imageinfo") or [{}])[0]
    url = info.get("thumburl")
    return url if url and "thumb.wikimedia.org" in url else None


def raster_url(title: str, width: int, height: int, url: str) -> tuple[str, int]:
    """Гарантирует URL с thumb.wikimedia.org: перебирает стандартные ширины.

    Оригиналы с upload.wikimedia.org отвечают 429 почти всегда, а превью
    шириной меньше исходной отдаются нормально. Поэтому для мелких файлов
    берётся уменьшенное превью — 120–330 px для логотипа в кадре достаточно
    (compose вклеивает его в 10–30 % ширины фона).
    """
    if "thumb.wikimedia.org" in url:
        return url, width
    for candidate in (330, 250, 120, 60):
        if candidate >= width:
            continue
        time.sleep(REQUEST_PAUSE_S)
        found = thumb_url(title, candidate)
        if found:
            return found, candidate
    return url, width


def download(url: str, target: Path) -> tuple[int, str]:
    """Скачивание с повтором при 429; пауза между файлами — в вызывающем коде."""
    for attempt in range(RETRIES):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=90) as response:
                data = response.read()
            target.write_bytes(data)
            return len(data), hashlib.sha256(data).hexdigest()
        except urllib.error.HTTPError as error:
            if error.code == 429 and attempt < RETRIES - 1:
                wait = 30 * (attempt + 1)
                print(f"    429 при скачивании, пауза {wait} c", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"не скачалось после {RETRIES} попыток: {url}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "data" / "raw", help="куда складывать логотипы"
    )
    parser.add_argument("--min-side", type=int, default=120, help="отсечь значки меньше стороны, px")
    parser.add_argument("--dry-run", action="store_true", help="только список, без скачивания")
    args = parser.parse_args()

    out_dir = args.data_root / "za_logos"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Категория Commons: {CATEGORY}")
    titles = category_files(CATEGORY)
    print(f"  файлов в категории и подкатегориях: {len(titles)}")

    groups: dict[str, list[str]] = {}
    for title in titles:
        brand = brand_for(title)
        if brand:
            groups.setdefault(brand, []).append(title)

    for brand, name in EXTRA_FILES.items():
        groups.setdefault(brand, []).append(f"File:{name}")

    print(f"  брендов после дедупликации: {len(groups)}")

    chosen = {brand: preferred(items) for brand, items in groups.items()}
    if args.dry_run:
        for brand, title in sorted(chosen.items()):
            print(f"    {brand:<32} {title.replace('File:', '')}")
        return 0

    info = file_info(sorted(set(chosen.values())))

    entries, skipped = [], []
    for brand, title in sorted(chosen.items()):
        meta = info.get(title) or {}
        url, mime = meta.get("url"), meta.get("mime") or ""
        width, height = meta.get("width") or 0, meta.get("height") or 0
        if not url or not mime.startswith("image/"):
            skipped.append((brand, "нет доступного превью"))
            continue
        if max(width, height) < args.min_side:
            skipped.append((brand, f"мелкий ({width}x{height})"))
            continue

        suffix = ".png" if "svg" in mime else Path(urllib.parse.urlparse(url).path).suffix.lower()
        if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
            suffix = ".png"
        target = out_dir / f"{brand}{suffix}"
        if target.exists():
            print(f"  = {target.name:<34} уже есть, пропуск")
            continue
        url, served_width = raster_url(title, width, height, url)
        if served_width != width:
            print(f"  ~ {brand:<32} превью {served_width}px вместо оригинала {width}px")
        time.sleep(DOWNLOAD_PAUSE_S)
        try:
            size, sha = download(url, target)
        except Exception as error:
            skipped.append((brand, f"скачивание: {error}"))
            continue
        entries.append(
            {
                "brand": brand,
                "file": target.name,
                "bytes": size,
                "sha256": sha,
                "source_page": "https://commons.wikimedia.org/wiki/"
                + urllib.parse.quote(title.replace(" ", "_")),
                "source_mime": mime,
                "source_width": width,
                "source_height": height,
                "served_width": served_width,
                "license": meta.get("license") or "см. страницу файла",
            }
        )
        print(f"  + {target.name:<34} {size // 1024:>5} KiB  {meta.get('license', '')[:22]}")

    manifest_path = out_dir / "manifest.json"
    previous = {}
    if manifest_path.exists():
        previous = {e["brand"]: e for e in json.loads(manifest_path.read_text(encoding="utf-8"))["logos"]}
    merged = {**previous, **{e["brand"]: e for e in entries}}

    for brand, title in sorted(chosen.items()):
        if brand in merged:
            continue
        meta = info.get(title) or {}
        candidates = [out_dir / f"{brand}{suffix}" for suffix in (".png", ".jpg", ".jpeg", ".webp", ".gif")]
        found = next((path for path in candidates if path.exists() and path.stat().st_size > 0), None)
        if found is None:
            continue
        data = found.read_bytes()
        merged[brand] = {
            "brand": brand,
            "file": found.name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "source_page": "https://commons.wikimedia.org/wiki/"
            + urllib.parse.quote(title.replace(" ", "_")),
            "source_mime": meta.get("mime") or "",
            "source_width": meta.get("width"),
            "source_height": meta.get("height"),
            "served_width": None,
            "license": meta.get("license") or "см. страницу файла",
            "restored": True,
        }
        print(f"  ^ {found.name:<34} восстановлен в манифест (был вне описи)")

    manifest = {
        "dataset": "za_logos",
        "domain": "logos",
        "name": "Логотипы южноафриканских брендов (Wikimedia Commons)",
        "source": "https://commons.wikimedia.org/wiki/Category:Logos_of_companies_of_South_Africa",
        "license": (
            "каждый файл под своей лицензией Commons; товарные знаки принадлежат "
            "владельцам — только некоммерческое исследование"
        ),
        "created_at": now_iso(),
        "render_width": RENDER_WIDTH,
        "brands": len(merged),
        "logos": [merged[k] for k in sorted(merged)],
        "skipped": [{"brand": b, "reason": r} for b, r in skipped],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nБрендов в манифесте: {manifest['brands']}, отклонено в этом запуске: {len(skipped)}")
    for brand, reason in skipped:
        print(f"  - {brand:<30} {reason}")
    print(f"Манифест: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
