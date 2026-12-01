"""Экспорт inventory za_synth в формат run_experiment_real.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / "data/raw/za_synth/inventory.json")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "data/raw/za_synth/images")
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw/za_synth/subset_manifest.json")
    parser.add_argument("--logo-dir", type=Path, default=ROOT / "data/raw/za_logos")
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    manifest: dict[str, list[dict]] = {"test": [], "dev": [], "exemplars": []}
    for item in inventory.get("frames", []):
        if item.get("split") not in ("test", "dev"):
            continue
        path = args.images_dir / item["file"]
        with Image.open(path) as image:
            width, height = image.size
        record = {
            "file": item["file"],
            "width": width,
            "height": height,
            "detections": item["detections"],
        }
        manifest[item["split"]].append(record)
    if args.logo_dir.exists():
        for path in sorted(args.logo_dir.iterdir()):
            if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".gif") and path.name != "manifest.json":
                manifest["exemplars"].append({"file": path.name, "label": path.stem})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Манифест: {args.output} (test={len(manifest['test'])}, dev={len(manifest['dev'])}, logos={len(manifest['exemplars'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
