"""Скачивает уличные фото ЮАР с HuggingFace — фоны для синтетики.

Источник — датасет ``charlottev/google-streetview-images-by-country``
(лицензия MIT, скачивание без ключей и без входа). Нас интересует только
каталог ``dataset/South Africa/`` — 853 снимка Google Street View, снятых на
улицах ЮАР. Это фон, на который ``compose()`` вклеивает логотип: сцены должны
быть местными, иначе цвет, свет и фактуры выдают чужой город.

Файлы кладутся в ``data/raw/za_backgrounds/`` (в git не коммитится), рядом
пишется ``manifest.json`` с sha256, размером и лицензией каждого файла.

    python scripts/research/harvest_za_backgrounds.py --dry-run
    python scripts/research/harvest_za_backgrounds.py --data-root data/raw --limit 100

Троттлинг тот же, что в harvest_za_logos.py: HF отдаёт файлы через CDN и
терпит паузу, но массовая выборка без пауз выглядит как скрейпинг, а не как
одноразовая подготовка данных.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, now_iso  # noqa: E402

REPO = "charlottev/google-streetview-images-by-country"
COUNTRY_DIR = "dataset/South Africa"
TREE_API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
USER_AGENT = "picvario-niokr-bg-harvest/0.1 (research, non-commercial)"

REQUEST_PAUSE_S = 1.0
DOWNLOAD_PAUSE_S = 1.0
RETRIES = 4
PAGE_SIZE = 1000


def api_call(path: str, timeout: int = 60) -> list[dict]:
    """Листинг каталога HF с повтором при 429/5xx."""
    url = TREE_API + urllib.parse.quote(path) + f"?recursive=false"
    for attempt in range(RETRIES):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            time.sleep(REQUEST_PAUSE_S)
            return payload
        except urllib.error.HTTPError as error:
            if error.code in (429, 500, 502, 503) and attempt < RETRIES - 1:
                wait = 10 * (attempt + 1)
                print(f"    HTTP {error.code}, пауза {wait} c", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"HF не отвечает после {RETRIES} попыток: {url}")


def country_files(path: str = COUNTRY_DIR) -> list[dict]:
    """Файлы каталога страны: имя, размер, oid — всё, что даёт tree API."""
    entries: list[dict] = []
    seen: set[str] = set()
    while True:
        chunk = api_call(path)
        fresh = [e for e in chunk if e["path"] not in seen]
        if not fresh:
            break
        seen.update(e["path"] for e in fresh)
        entries.extend(e for e in fresh if e["type"] == "file")
        if len(chunk) < PAGE_SIZE:
            break
    return entries


def download(url: str, target: Path) -> tuple[int, str]:
    """Скачивание с повтором при 429; пауза между файлами — в вызывающем коде."""
    for attempt in range(RETRIES):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            target.write_bytes(data)
            return len(data), hashlib.sha256(data).hexdigest()
        except urllib.error.HTTPError as error:
            if error.code in (429, 500, 502, 503) and attempt < RETRIES - 1:
                wait = 15 * (attempt + 1)
                print(f"    HTTP {error.code} при скачивании, пауза {wait} c", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"не скачалось после {RETRIES} попыток: {url}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "data" / "raw", help="куда складывать фоны"
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="сколько файлов взять (0 — все, для отладки малое число)"
    )
    parser.add_argument("--dry-run", action="store_true", help="только список, без скачивания")
    args = parser.parse_args()

    out_dir = args.data_root / "za_backgrounds"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Датасет HF: {REPO}")
    print(f"Каталог: {COUNTRY_DIR}")
    files = country_files()
    files.sort(key=lambda e: e["path"])
    print(f"  файлов: {len(files)}")
    if args.limit:
        files = files[: args.limit]
        print(f"  ограничено --limit: {len(files)}")

    if args.dry_run:
        for entry in files[:10]:
            print(f"    {Path(entry['path']).name:<56} {entry.get('size', 0) // 1024:>5} KiB")
        if len(files) > 10:
            print(f"    … ещё {len(files) - 10}")
        return 0

    entries, skipped = [], []
    for index, entry in enumerate(files, 1):
        name = Path(entry["path"]).name
        target = out_dir / name
        if target.exists() and target.stat().st_size > 0:
            continue
        url = RESOLVE + urllib.parse.quote(entry["path"])
        time.sleep(DOWNLOAD_PAUSE_S)
        try:
            size, sha = download(url, target)
        except Exception as error:
            skipped.append({"file": name, "reason": f"скачивание: {error}"})
            continue
        entries.append(
            {
                "file": name,
                "bytes": size,
                "sha256": sha,
                "source_path": entry["path"],
                "license": "MIT (датасет), снимки — Google Street View",
            }
        )
        print(f"  [{index:>4}/{len(files)}] + {name:<50} {size // 1024:>5} KiB", flush=True)

    manifest_path = out_dir / "manifest.json"
    previous = {}
    if manifest_path.exists():
        previous = {
            e["file"]: e
            for e in json.loads(manifest_path.read_text(encoding="utf-8")).get("backgrounds", [])
        }
    merged = {**previous, **{e["file"]: e for e in entries}}
    for path in sorted(out_dir.glob("*.jpg")):
        if path.name not in merged and path.stat().st_size > 0:
            merged[path.name] = {
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source_path": f"{COUNTRY_DIR}/{path.name}",
                "license": "MIT (датасет), снимки — Google Street View",
            }

    manifest = {
        "dataset": "za_backgrounds",
        "domain": "logos",
        "name": "Уличные снимки ЮАР (Google Street View by country)",
        "source": f"https://huggingface.co/datasets/{REPO}",
        "license": "MIT; сами снимки — Google Street View, только некоммерческое исследование",
        "created_at": now_iso(),
        "country_dir": COUNTRY_DIR,
        "available": len(files),
        "backgrounds": [merged[k] for k in sorted(merged)],
        "count": len(merged),
        "skipped": skipped,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    total_mb = sum(e["bytes"] for e in merged.values()) / (1024 * 1024)
    print(f"\nФонов в манифесте: {manifest['count']} ({total_mb:.1f} МиБ)")
    for item in skipped:
        print(f"  - {item['file']:<50} {item['reason']}")
    print(f"Манифест: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
