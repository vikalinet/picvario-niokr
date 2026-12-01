"""Манифесты данных: состав, хэши, разбиения и проверка пересечений.

Для каждого набора манифест отвечает на вопросы: сколько кадров и объектов,
какие бренды или люди, какие именно файлы попали в оценку, чем они
пересекаются с другими наборами. Это то, что превращает «прогон на наборе» в
проверяемое утверждение.

Домен выбирается флагом --domain; манифесты кладутся в свою папку
(data/manifests/logos, data/manifests/faces) и коммитятся: пути к данным не
записываются (только подсказка), поэтому манифест не привязан к машине.

    python scripts/research/manifest.py --domain logos --dataset qmul --data-root <root>
    python scripts/research/manifest.py --domain logos --dataset osld --data-root <root>
    python scripts/research/manifest.py --domain faces --dataset bfw --data-root <root>
    python scripts/research/manifest.py --domain faces --dataset rfw --data-root <root>
    python scripts/research/manifest.py --domain logos --overlap
    python scripts/research/manifest.py --domain faces --overlap
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from common import ROOT, now_iso, sha256_file, write_json  # noqa: E402

from niokr.domains import Domain, get  # noqa: E402


def manifest_dir(domain: Domain) -> Path:
    return ROOT / domain.manifest_dir


def normalize_brand(label: str) -> str:
    """Имя бренда без варианта написания и без хвостовых цифр."""
    base = label.lower()
    for suffix in ("_symbol", "_text"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    base = re.sub(r"[^a-z0-9а-яё]", "", base)
    return re.sub(r"\d+$", "", base)


def hash_frames(paths: list[Path]) -> list[dict]:
    """Хэши файлов оценки: по ним проверяется пересечение наборов."""
    out = []
    for path in sorted(paths, key=lambda p: str(p)):
        if not path.exists():
            continue
        out.append({"file": path.name, "sha256": sha256_file(path)})
    return out


def digest(items: list[dict]) -> str:
    return hashlib.sha256("\n".join(sorted(i["sha256"] for i in items)).encode("utf-8")).hexdigest()




def manifest_qmul(
    data_root: Path, seed: int, eval_size: int, brand_set_path: Path, dev_size: int = 0
) -> dict:
    """Манифест основного протокола.

    Разбиение считается тем же кодом, что и при подготовке данных
    (scripts/prepare_qmul_data.py), иначе манифест и данные разойдутся.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    from prepare_qmul_data import (  # noqa: E402
        brand_base,
        build_samples,
        build_subset_manifest,
        load_brand_set,
    )

    base = data_root / "qmul_openlogo"
    brand_set = load_brand_set(brand_set_path)
    samples_doc = build_samples(base, "finetune", eval_size, seed, brand_set)
    manifest = build_subset_manifest(samples_doc, 0, 5, seed, dev_size)

    frames = hash_frames([base / "JPEGImages" / item["file"] for item in manifest["test"]])
    dev_frames = hash_frames([base / "JPEGImages" / item["file"] for item in manifest["dev"]])
    labels = sorted({d["label"] for item in manifest["test"] for d in item["detections"]})
    objects = sum(len(item["detections"]) for item in manifest["test"])
    train_images = sum(1 for s in samples_doc["samples"] if s["split"] == "train")
    dev_files = {item["file"] for item in manifest["dev"]}
    exemplar_files = {item["file"] for item in manifest["exemplars"]}
    return {
        "dataset": "qmul_p",
        "domain": "logos",
        "name": "QMUL-OpenLogo (продуктовый протокол)",
        "source": "https://qmul-openlogo.github.io/",
        "license": "только некоммерческое исследование",
        "root_hint": "<data-root>/qmul_openlogo",
        "split": {
            "mode": "finetune",
            "seed": seed,
            "eval_size": eval_size,
            "test_images": len(manifest["test"]),
            "test_objects": objects,
            "test_labels": len(labels),
            "test_brands": len({brand_base(label) for label in labels}),
            "exemplar_frames": len(manifest["exemplars"]),
            "train_images": train_images,
            "all_images": len(samples_doc["samples"]),
            "dev_images": len(manifest["dev"]),
            "dev_objects": sum(len(item["detections"]) for item in manifest["dev"]),
            "dev_brands": len(
                {brand_base(d["label"]) for item in manifest["dev"] for d in item["detections"]}
            ),
            "dev_excludes_exemplar_frames": len(dev_files & exemplar_files) == 0,
            "dev_excludes_test_frames": len(dev_files & {f["file"] for f in frames}) == 0,
            "split_rule": "кадры, где все логотипы принадлежат набору зачёта; выборка сидом",
            "dev_rule": (
                "dev_size кадров из train, где все логотипы принадлежат набору зачёта; "
                "исключая кадры эталонов и оценки"
            ),
            "brand_set_source": str(brand_set_path.name),
        },
        "brands": labels,
        "brands_normalized": sorted({brand_base(label) for label in labels}),
        "frames": frames,
        "frames_digest": digest(frames),
        "dev_frames": dev_frames,
        "dev_frames_digest": digest(dev_frames),
    }




def manifest_flickr47(data_root: Path) -> dict:
    base = data_root / "flickrlogos_32" / "FlickrLogos_47"
    names: dict[int, str] = {}
    for line in (base / "className2ClassID.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1].isdigit():
            names[int(parts[-1])] = " ".join(parts[:-1])

    def read_split(split: str) -> tuple[list[Path], int]:
        rels = (base / split / "filelist.txt").read_text(encoding="utf-8").split()
        paths, objects = [], 0
        for rel in rels:
            rel = rel.removeprefix("./")
            image = base / split / rel
            gt = image.with_suffix(".gt_data.txt")
            if not gt.exists():
                continue
            paths.append(image)
            for line in gt.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                difficult = len(parts) > 7 and parts[7] == "1"
                if difficult:
                    continue
                objects += 1
        return paths, objects

    test_paths, test_objects = read_split("test")
    train_paths, train_objects = read_split("train")
    frames = hash_frames(test_paths)
    return {
        "dataset": "flickr47",
        "domain": "logos",
        "name": "FlickrLogos-47",
        "source": "https://www.cvl.iis.u-tokyo.ac.jp/projects/logo_classification/",
        "license": "проверить условия перед публикацией артефактов",
        "root_hint": "<data-root>/flickrlogos_32/FlickrLogos_47",
        "split": {
            "mode": "official",
            "test_images": len(test_paths),
            "test_objects": test_objects,
            "train_images": len(train_paths),
            "train_objects": train_objects,
            "brands": len(names),
            "split_rule": "официальные filelist.txt; объекты с difficult=1 исключены",
        },
        "brands": sorted(names.values()),
        "brands_normalized": sorted({normalize_brand(b) for b in names.values()}),
        "frames": frames,
        "frames_digest": digest(frames),
    }




def manifest_logodet(data_root: Path, seed: int, brands: int, test_limit: int) -> dict:
    base = data_root / "logodet_3k" / "LogoDet-3K"
    by_brand: dict[str, list[Path]] = {}
    for xml_path in base.rglob("*.xml"):
        by_brand.setdefault(xml_path.parent.name, []).append(xml_path)
    rng = random.Random(seed)
    chosen = sorted(rng.sample(sorted(by_brand), min(brands, len(by_brand))))

    train_files: list[str] = []
    test_paths: list[Path] = []
    test_objects = 0
    for brand in chosen:
        for xml_path in sorted(by_brand[brand]):
            rel = xml_path.relative_to(base).as_posix()
            image = xml_path.with_suffix(".jpg")
            if not image.exists():
                continue
            is_test = hashlib.md5(rel.encode()).digest()[0] % 2 == 1
            if is_test:
                test_paths.append(image)
                tree = ET.parse(xml_path).getroot()
                for obj in tree.findall("object"):
                    if (obj.findtext("name") or "").strip() == brand:
                        test_objects += 1
            else:
                train_files.append(rel)

    if test_limit and len(test_paths) > test_limit:
        rng2 = random.Random(seed)
        test_paths = sorted(rng2.sample(test_paths, test_limit), key=lambda p: str(p))
    frames = hash_frames(test_paths)
    return {
        "dataset": "logodet3k",
        "domain": "logos",
        "name": "LogoDet-3K",
        "source": "https://github.com/Wangjing1551/LogoDet-3K-Dataset",
        "license": "не указана; в поставку не идёт",
        "root_hint": "<data-root>/logodet_3k/LogoDet-3K",
        "split": {
            "mode": "path_hash_50_50",
            "seed": seed,
            "brands_available": len(by_brand),
            "brands_selected": len(chosen),
            "brands": chosen,
            "train_images": len(train_files),
            "test_images": len(test_paths),
            "test_objects": test_objects,
            "test_limit": test_limit,
            "split_rule": "md5(relative_path)[0] % 2 == 1 -> test",
        },
        "brands": chosen,
        "brands_normalized": sorted({normalize_brand(b) for b in chosen}),
        "frames": frames,
        "frames_digest": digest(frames),
    }




def manifest_osld(data_root: Path) -> dict:
    """Манифест OSLD: 20K товаров, 12.1K классов, open-set (test ∩ train = ∅).

    Аннотации в JSON: {filename: [([x1,y1,x2,y2], canon_file), ...]}, где
    canon_file — "brand-N.jpg" из logo-images. Бренд извлекается из stem по
    правилу «снять хвостовой -N» (файлы вроде "dockers.jpg" без суффикса так и
    остаются "dockers"). "__unknown__" — bbox без метки, в зачёт брендов не идёт.
    """
    base = data_root / "osld"
    annot_dir = base / "annotations"
    logo_dir = base / "logo-images"

    def brand_of(canon_file: str) -> str:
        return re.sub(r"-\d+$", "", Path(canon_file).stem)

    logo_files = sorted(p for p in logo_dir.glob("*.jpg")) if logo_dir.exists() else []
    all_brands = sorted({brand_of(p.name) for p in logo_files})

    frames: list[Path] = []
    stats: dict[str, dict] = {}
    brand_sets: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        ann_path = annot_dir / f"osld-{split}.json"
        if not ann_path.exists():
            continue
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        paths: list[Path] = []
        labeled = objects = unknown = 0
        brands: set[str] = set()
        for fname, entries in ann.items():
            img = base / "product-images" / fname
            if not img.exists():
                continue
            paths.append(img)
            if entries:
                labeled += 1
            for bb, canon_name in entries:
                objects += 1
                if canon_name == "__unknown__":
                    unknown += 1
                else:
                    brands.add(brand_of(canon_name))
            if split == "test":
                frames = paths
                brand_sets["test"] = brands
            else:
                brand_sets[split] = brands
        stats[split] = {
            "images": len(paths),
            "labeled": labeled,
            "objects": objects,
            "unknown_bbox": unknown,
            "brands": len(brands),
        }

    test_brands = brand_sets.get("test", set())
    train_brands = brand_sets.get("train", set())
    unseen_in_test = sorted(test_brands - train_brands)
    hashed = hash_frames(frames)
    eval_brands = sorted(test_brands)

    return {
        "dataset": "osld",
        "domain": "logos",
        "name": "OSLD (Open Set Logo Detection)",
        "source": "https://github.com/mubastan/osld",
        "license": "CC BY-NC 4.0; только некоммерческое исследование",
        "root_hint": "<data-root>/osld",
        "split": {
            "mode": "official_train_val_test",
            "train_images": stats.get("train", {}).get("images", 0),
            "train_objects": stats.get("train", {}).get("objects", 0),
            "train_labeled": stats.get("train", {}).get("labeled", 0),
            "train_unknown_bbox": stats.get("train", {}).get("unknown_bbox", 0),
            "train_brands": stats.get("train", {}).get("brands", 0),
            "val_images": stats.get("val", {}).get("images", 0),
            "val_objects": stats.get("val", {}).get("objects", 0),
            "val_brands": stats.get("val", {}).get("brands", 0),
            "test_images": stats.get("test", {}).get("images", 0),
            "test_objects": stats.get("test", {}).get("objects", 0),
            "test_labeled": stats.get("test", {}).get("labeled", 0),
            "test_unknown_bbox": stats.get("test", {}).get("unknown_bbox", 0),
            "test_brands": stats.get("test", {}).get("brands", 0),
            "canonical_logo_files": len(logo_files),
            "logo_classes": len(all_brands),
            "test_brands_unseen_in_train": len(unseen_in_test),
            "test_train_brand_overlap": len(test_brands & train_brands),
            "split_rule": "официальные train/val/test; тестовые бренды не видены в train",
        },
        "brands": eval_brands,
        "brands_normalized": sorted({normalize_brand(b) for b in eval_brands}),
        "frames": hashed,
        "frames_digest": digest(hashed),
    }




def manifest_bfw(data_root: Path, folds: int = 5) -> dict:
    """Манифест BFW: люди, подгруппы и пары по фолдам.

    Разметка подгрупп берётся из имени папки набора
    (asian_females/n000009/...), а не оценивается по ITA: ITA — свойство
    освещения и тона кожи, а не метка группы (см. experiments/faces/F02).
    """
    import csv

    base = data_root / "bfw"
    images_dir = base / "noncrop"
    table = base / "bfw-datatable.csv"
    rows = list(csv.DictReader(table.open(encoding="utf-8")))

    identities: dict[str, dict] = {}
    for image in sorted(images_dir.rglob("*.jpg")):
        subgroup = image.relative_to(images_dir).parts[0]
        person = image.relative_to(images_dir).parts[1]
        identities.setdefault(person, {"person": person, "subgroup": subgroup, "images": 0})
        identities[person]["images"] += 1

    subgroup_counts: dict[str, int] = {}
    for item in identities.values():
        subgroup_counts[item["subgroup"]] = subgroup_counts.get(item["subgroup"], 0) + 1

    pair_counts: dict[str, int] = {}
    for row in rows:
        fold = row.get("fold") or row.get("Fold") or "0"
        pair_counts[fold] = pair_counts.get(fold, 0) + 1

    return {
        "dataset": "bfw",
        "domain": "faces",
        "name": "BFW (Balanced Faces in the Wild)",
        "source": "https://github.com/visionjo/facerec-bias-bfw",
        "license": "только некоммерческое исследование; в поставку не идёт",
        "root_hint": "<data-root>/bfw",
        "split": {
            "mode": "folds",
            "folds": folds,
            "pairs": len(rows),
            "pairs_by_fold": pair_counts,
            "identities": len(identities),
            "images": sum(item["images"] for item in identities.values()),
            "identities_by_subgroup": subgroup_counts,
            "split_rule": "порог подбирается на 4 фолдах, качество меряется на пятом",
        },
        "subgroups": sorted(subgroup_counts),
        "people": sorted(identities.values(), key=lambda i: (i["subgroup"], i["person"])),
        "frames_digest": hashlib.sha256(
            "\n".join(f"{i['person']}\t{i['subgroup']}\t{i['images']}" for i in identities.values()).encode("utf-8")
        ).hexdigest(),
    }




def manifest_rfw(data_root: Path) -> dict:
    """Манифест RFW: пары по четырём этническим группам."""
    base = data_root / "rfw"
    races: dict[str, dict] = {}
    for race_dir in sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []:
        pairs_file = next(iter(sorted(race_dir.glob("*.txt"))), None)
        count = 0
        if pairs_file is not None:
            count = sum(1 for line in pairs_file.read_text(encoding="utf-8").splitlines() if line.strip())
        races[race_dir.name] = {"pairs": count}
    return {
        "dataset": "rfw",
        "domain": "faces",
        "name": "RFW (Racial Faces in the Wild)",
        "source": "http://www.whdeng.cn/RFW/index.html",
        "license": "только некоммерческое исследование; в поставку не идёт",
        "root_hint": "<data-root>/rfw",
        "split": {
            "mode": "official_pairs",
            "races": races,
            "split_rule": "официальные списки пар; порог подбирается на train-парах, качество — на test",
        },
        "subgroups": sorted(races),
        "frames_digest": hashlib.sha256(
            "\n".join(f"{name}\t{info['pairs']}" for name, info in sorted(races.items())).encode("utf-8")
        ).hexdigest(),
    }




def load_manifests(domain: Domain) -> dict[str, dict]:
    out = {}
    directory = manifest_dir(domain)
    if not directory.exists():
        return out
    for path in sorted(directory.glob("*.json")):
        if path.stem == "overlap":
            continue
        out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return out


def overlap_report(domain: Domain) -> dict:
    """Пересечения наборов домена: общие сущности и общие файлы.

    У логотипов сущность — бренд, у лиц — человек; поле выбирается по домену,
    чтобы отчёт не сравнивал бренды с людьми.
    """
    manifests = load_manifests(domain)
    names = sorted(manifests)
    pairs = {}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            a, b = manifests[left], manifests[right]
            if domain.id == "faces":
                people_a = {f"{p['subgroup']}/{p['person']}" for p in a.get("people", [])}
                people_b = {f"{p['subgroup']}/{p['person']}" for p in b.get("people", [])}
                pairs[f"{left}|{right}"] = {
                    "common_people": sorted(people_a & people_b),
                    "common_people_count": len(people_a & people_b),
                    "people_a": len(people_a),
                    "people_b": len(people_b),
                }
                continue
            brands_a = set(a.get("brands_normalized", []))
            brands_b = set(b.get("brands_normalized", []))
            frames_a = {f["sha256"] for f in a.get("frames", [])}
            frames_b = {f["sha256"] for f in b.get("frames", [])}
            pairs[f"{left}|{right}"] = {
                "common_brands": sorted(brands_a & brands_b),
                "common_brand_count": len(brands_a & brands_b),
                "common_frames": len(frames_a & frames_b),
                "frames_a": len(frames_a),
                "frames_b": len(frames_b),
            }
    return {"created": now_iso(), "domain": domain.id, "pairs": pairs}




def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=["logos", "faces"], default="logos")
    parser.add_argument("--dataset", choices=["qmul", "flickr47", "logodet3k", "osld", "bfw", "rfw"])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--brand-set",
        type=Path,
        default=ROOT / "data" / "brand_descriptions.json",
        help="набор брендов зачёта для QMUL",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-size", type=int, default=600)
    parser.add_argument(
        "--dev-size",
        type=int,
        default=200,
        help="размер dev-выборки QMUL (docs/PROTOCOL.md §2.1); 0 — не фиксировать",
    )
    parser.add_argument("--brands", type=int, default=48)
    parser.add_argument("--test-limit", type=int, default=1000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--overlap", action="store_true", help="только пересечения по готовым манифестам")
    args = parser.parse_args()

    domain = get(args.domain)
    target_dir = manifest_dir(domain)
    target_dir.mkdir(parents=True, exist_ok=True)

    if args.overlap:
        report = overlap_report(domain)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        write_json(target_dir / "overlap.json", report)
        return 0

    if not args.dataset or not args.data_root:
        parser.error("нужны --dataset и --data-root (или --overlap)")

    logos = {"qmul", "flickr47", "logodet3k", "osld"}
    faces = {"bfw", "rfw"}
    if args.dataset in logos and domain.id != "logos":
        parser.error(f"набор {args.dataset} относится к домену logos")
    if args.dataset in faces and domain.id != "faces":
        parser.error(f"набор {args.dataset} относится к домену faces")

    if args.dataset == "qmul":
        data = manifest_qmul(args.data_root, args.seed, args.eval_size, args.brand_set, args.dev_size)
    elif args.dataset == "flickr47":
        data = manifest_flickr47(args.data_root)
    elif args.dataset == "logodet3k":
        data = manifest_logodet(args.data_root, args.seed, args.brands, args.test_limit)
    elif args.dataset == "osld":
        data = manifest_osld(args.data_root)
    elif args.dataset == "bfw":
        data = manifest_bfw(args.data_root, args.folds)
    else:
        data = manifest_rfw(args.data_root)

    data["created_at"] = now_iso()
    data["constants"] = json.loads((ROOT / domain.constants).read_text(encoding="utf-8"))
    path = write_json(target_dir / f"{data['dataset']}.json", data)
    print(f"Манифест: {path}")
    frames = len(data.get("frames", []))
    brands = len(data.get("brands", []))
    people = len(data.get("people", []))
    print(f"  файлов в оценке: {frames}, брендов: {brands}, людей: {people}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
