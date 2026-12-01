"""Рисунки для отчёта: строятся из summary.json, руками ничего не рисуется.

    python scripts/report/make_figures.py

Пишет PNG в docs/report/figures/. Стиль — под ГОСТ: без сетки, чёрно-серые
линии, подписи по-русски, размер под ширину полосы набора.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "docs" / "report" / "figures"
LOGO = ROOT / "experiments" / "logos"
FACES = ROOT / "experiments" / "faces"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.figsize": (6.3, 3.6),
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def l02_exemplars() -> None:
    data = read(LOGO / "L02_exemplar_count/summary.json")
    scenarios = data.get("scenarios", {})
    new = scenarios.get("new", data.get("by_k", {}))
    known = scenarios.get("known", {})
    ks = [0, 1, 3, 5]
    figure, axis = plt.subplots()
    axis.plot(ks, [new[str(k)]["mAP_brand"] for k in ks], marker="o", color="black", label="новые бренды")
    if known:
        axis.plot(ks, [known[str(k)]["mAP_brand"] for k in ks], marker="s", color="0.55", label="знакомые бренды")
    axis.set_xlabel("Число эталонов на бренд")
    axis.set_ylabel("mAP@0,5 по брендам")
    axis.set_xticks(ks)
    axis.legend(frameon=False)
    figure.savefig(FIGURES / "l02_exemplars.png")
    plt.close(figure)


def l11_gallery() -> None:
    data = read(LOGO / "L11_gallery_scale/summary.json")
    sizes = [47, 500, 2000, 12140]
    values = [data["by_size"][str(size)]["mAP@0.5"] for size in sizes]
    figure, axis = plt.subplots()
    axis.plot(sizes, values, marker="o", color="black")
    axis.set_xscale("log")
    axis.set_xlabel("Число брендов в галерее")
    axis.set_ylabel("mAP@0,5")
    axis.set_xticks(sizes)
    axis.set_xticklabels([f"{size:,}".replace(",", " ") for size in sizes])
    interval = data.get("bootstrap_first_vs_last")
    if interval:
        axis.annotate(
            f"Δ = {interval['mean'] * 100:+.1f} п.п.\n[{interval['p2_5'] * 100:+.1f}; {interval['p97_5'] * 100:+.1f}]",
            xy=(sizes[-1], values[-1]),
            xytext=(-110, 25),
            textcoords="offset points",
            fontsize=9,
        )
    figure.savefig(FIGURES / "l11_gallery.png")
    plt.close(figure)


def fpr_curves() -> None:
    figure, axis = plt.subplots()
    for name, label, color in (("fpr_curve.json", "веса сида 7", "black"), ("fpr8_curve.json", "веса сида 8", "0.55")):
        path = LOGO / "L08_operations/results" / name
        if not path.exists():
            continue
        points = read(path)["points"]
        xs = [point["FPR_photo"] * 100 for point in points if point["recall"] > 0]
        ys = [point["recall"] for point in points if point["recall"] > 0]
        axis.plot(xs, ys, color=color, label=label)
    axis.set_xlabel("Доля чистых фото с находкой, %")
    axis.set_ylabel("Полнота на QMUL")
    axis.axvline(2.0, color="0.7", linestyle="--", linewidth=1)
    axis.text(2.2, 0.02, "цель 2 %", fontsize=8, color="0.4")
    axis.legend(frameon=False)
    figure.savefig(FIGURES / "fpr_curve.png")
    plt.close(figure)


def f04_rfw() -> None:
    data = read(FACES / "F04_rfw_transfer/summary.json")
    races = ["African", "Asian", "Caucasian", "Indian"]
    specs = [
        ("M0", "MobileFaceNet (M0)", "0.78"),
        ("M1", "ResNet50 (M1)", "black"),
        ("M2", "ResNet100 (M2)", "0.45"),
    ]
    present = [item for item in specs if item[0] in data["by_model"]]
    positions = range(len(races))
    width = 0.8 / len(present)
    figure, axis = plt.subplots()
    for index, (model, label, color) in enumerate(present):
        values = [data["by_model"][model]["by_race"][race]["tar"] for race in races]
        offset = (index - (len(present) - 1) / 2) * width
        axis.bar([p + offset for p in positions], values, width=width * 0.9, color=color, label=label)
    axis.set_xticks(list(positions))
    axis.set_xticklabels(["African", "Asian", "Caucasian", "Indian"])
    axis.set_ylabel("TAR при FAR = 10⁻³")
    axis.set_ylim(0, 1.05)
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=len(present), fontsize=8)
    figure.subplots_adjust(top=0.86)
    figure.savefig(FIGURES / "f04_rfw.png", bbox_inches="tight")
    plt.close(figure)


def l01_seeds() -> None:
    data = read(LOGO / "L01_known_vs_new/summary.json")
    seeds = sorted(data["seeds"], key=int)
    gaps = [data["seeds"][seed]["gap_recall_pp"] for seed in seeds]
    figure, axis = plt.subplots()
    axis.bar(seeds, gaps, color="0.4")
    mean = data["seed_gaps"]["recall_pp"]["mean"]
    axis.axhline(mean, color="black", linestyle="--", linewidth=1)
    axis.text(len(seeds) - 0.6, mean + 0.4, f"среднее {mean:.1f}", ha="right", fontsize=9)
    axis.set_xlabel("Сид разбиения")
    axis.set_ylabel("Разрыв known − new, п.п.")
    axis.set_ylim(0, max(gaps) + 4)
    figure.savefig(FIGURES / "l01_seeds.png")
    plt.close(figure)


def l01_sizes() -> None:
    known = read(LOGO / "L01_known_vs_new/results/seed8/known_recall600/summary_known_recall600.json")
    new = read(LOGO / "L01_known_vs_new/results/seed8/new_recall600/summary_new_recall600.json")
    keys = [("AP@0.5_small", "мелкие"), ("AP@0.5_medium", "средние"), ("AP@0.5_large", "крупные")]
    labels = [label for _, label in keys]
    known_values = [known.get(key, 0) for key, _ in keys]
    new_values = [new.get(key, 0) for key, _ in keys]
    positions = range(len(keys))
    figure, axis = plt.subplots()
    axis.bar([p - 0.18 for p in positions], known_values, width=0.36, color="0.75", label="знакомые бренды")
    axis.bar([p + 0.18 for p in positions], new_values, width=0.36, color="black", label="новые бренды")
    axis.set_xticks(list(positions))
    axis.set_xticklabels(labels)
    axis.set_ylabel("AP@0,5")
    axis.legend(frameon=False)
    figure.savefig(FIGURES / "l01_sizes.png")
    plt.close(figure)


def l19_sizes() -> None:
    base = LOGO / "L19_detector_ensemble/results/seed8"
    rows = [
        ("detector_new", "summary_ens_frcnn_new.json", "0.75"),
        ("Soft-NMS", "summary_ens_soft_nms.json", "0.4"),
        ("OWL-ViT", "summary_ens_owlvit.json", "black"),
    ]
    keys = ["AP@0.5_small", "AP@0.5_medium", "AP@0.5_large"]
    labels = ["мелкие", "средние", "крупные"]
    width = 0.25
    figure, axis = plt.subplots()
    for offset, (label, filename, color) in enumerate(rows):
        data = read(base / filename)
        values = [data.get(key, 0) for key in keys]
        positions = [index + (offset - 1) * width for index in range(len(keys))]
        axis.bar(positions, values, width=width, color=color, label=label)
    axis.set_xticks(list(range(len(keys))))
    axis.set_xticklabels(labels)
    axis.set_ylabel("AP@0,5")
    axis.legend(frameon=False)
    figure.savefig(FIGURES / "l19_sizes.png")
    plt.close(figure)


def _crop(path: Path, box: tuple[int, int, int, int], margin: float = 0.18, height: int = 150):
    from PIL import Image

    image = Image.open(path).convert("RGB")
    x, y, w, h = box
    dx, dy = int(w * margin), int(h * margin)
    left, top = max(0, x - dx), max(0, y - dy)
    right = min(image.width, x + w + dx)
    bottom = min(image.height, y + h + dy)
    crop = image.crop((left, top, right, bottom))
    scale = height / crop.height
    crop = crop.resize((max(1, int(crop.width * scale)), height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (max(220, crop.width), height), "white")
    canvas.paste(crop, ((canvas.width - crop.width) // 2, 0))
    return canvas


def _base_brand(name: str) -> str:
    import re

    return re.sub(r"_text$", "", re.sub(r"\d+$", "", name))


def _annotations() -> dict[str, list[tuple[str, tuple[int, int, int, int]]]]:
    import re

    result: dict[str, list[tuple[str, tuple[int, int, int, int]]]] = {}
    for path in (ROOT / "data/raw/qmul_openlogo/Annotations").glob("*.xml"):
        text = path.read_text(encoding="utf-8", errors="replace")
        objects = []
        for raw in re.findall(r"<object>(.*?)</object>", text, re.S):
            name = re.search(r"<name>(.*?)</name>", raw)
            box = re.search(
                r"<xmin>(\d+)</xmin>.*?<ymin>(\d+)</ymin>.*?<xmax>(\d+)</xmax>.*?<ymax>(\d+)</ymax>",
                raw,
                re.S,
            )
            if name and box:
                x1, y1, x2, y2 = map(int, box.groups())
                objects.append((name.group(1).strip(), (x1, y1, x2 - x1, y2 - y1)))
        result[path.stem + ".jpg"] = objects
    return result


def logo_reference_hits() -> None:
    """Эталон, вырез и результат: верные примеры и одна ошибка бренда."""
    annotations = _annotations()
    predictions = read(LOGO / "L01_known_vs_new/results/seed8/known_recall600/predictions_known_recall600.json")
    by_file: dict[str, list[dict]] = {}
    for prediction in predictions:
        by_file.setdefault(prediction["file"], []).append(prediction)

    cases = [
        ("logos32plus_004658.jpg", "guinness", True),
        ("logos32plus_003022.jpg", "dhl", True),
        ("logos32plus_000622.jpg", "apple", True),
        ("colgateimg000142.jpg", "colgate", False),
    ]
    pretty = {
        "guinness": "Guinness", "dhl": "DHL", "apple": "Apple",
        "colgate": "Colgate", "cocacola": "Coca-Cola", "kia": "Kia",
        "volkswagen": "Volkswagen", "hyundai": "Hyundai",
    }

    rows = []
    for filename, true_brand, correct in cases:
        objects = annotations.get(filename, [])
        true_box = max(
            (box for brand, box in objects if brand == true_brand),
            key=lambda b: b[2] * b[3],
            default=None,
        )
        if true_box is None:
            continue
        predictions_for_file = by_file.get(filename, [])
        if correct:
            candidates = [p for p in predictions_for_file if p["class_name"] == true_brand]
        else:
            candidates = [
                p for p in predictions_for_file
                if _base_brand(p["class_name"]) != _base_brand(true_brand)
            ]
        if not candidates:
            continue
        prediction = max(candidates, key=lambda p: p["final_score"])

        reference = None
        for other, other_objects in annotations.items():
            if other == filename:
                continue
            boxes = [box for brand, box in other_objects if brand == true_brand]
            if boxes:
                candidate = max(boxes, key=lambda b: b[2] * b[3])
                if reference is None or candidate[2] * candidate[3] > reference[1][2] * reference[1][3]:
                    reference = (other, candidate)
        if reference is None:
            continue

        rows.append((filename, true_brand, correct, reference, true_box, prediction))

    figure, axes = plt.subplots(len(rows), 3, figsize=(7.4, 1.75 * len(rows)))
    for row, (filename, true_brand, correct, reference, true_box, prediction) in enumerate(rows):
        reference_image = _crop(ROOT / "data/raw/qmul_openlogo/JPEGImages" / reference[0], reference[1])
        hit_image = _crop(ROOT / "data/raw/qmul_openlogo/JPEGImages" / filename, true_box)

        axes[row, 0].imshow(reference_image)
        axes[row, 0].set_title(f"Эталон: {pretty.get(true_brand, true_brand)}", fontsize=9)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(hit_image)
        axes[row, 1].set_title("Вырез из кадра", fontsize=9)
        axes[row, 1].axis("off")
        color = "black" if correct else "#a00000"
        for spine in axes[row, 1].spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(2)

        axes[row, 2].axis("off")
        if correct:
            axes[row, 2].text(
                0.0, 0.5,
                f"верно: {pretty.get(true_brand, true_brand)}\nscore {prediction['final_score']:.2f}",
                fontsize=9, color="black", va="center",
            )
        else:
            predicted = _base_brand(prediction["class_name"])
            axes[row, 2].text(
                0.0, 0.5,
                f"предсказано: {pretty.get(predicted, predicted)}\nверно: {pretty.get(true_brand, true_brand)}\nscore {prediction['final_score']:.2f}",
                fontsize=9, color="#a00000", va="center",
            )

    figure.tight_layout()
    figure.savefig(FIGURES / "logo_reference_hits.png")
    plt.close(figure)


def l01_brand_tail() -> None:
    """Полнота по брендам: сводный mAP скрывает хвост."""
    def per_brand(path: Path) -> list[float]:
        import re

        data = read(path)
        buckets: dict[str, list[int]] = {}
        for item in data:
            brand = re.sub(r"_text$", "", re.sub(r"\d+$", "", item["label"]))
            hit = int(bool(item.get("proposal_hit")) and bool(item.get("named_on_truth")))
            buckets.setdefault(brand, []).append(hit)
        return sorted((sum(values) / len(values) for values in buckets.values()), reverse=True)

    known = per_brand(LOGO / "L01_known_vs_new/results/seed8/known_recall600/diagnostics_known_recall600.json")
    new = per_brand(LOGO / "L01_known_vs_new/results/seed8/new_recall600/diagnostics_new_recall600.json")
    figure, axis = plt.subplots()
    axis.plot(range(1, len(known) + 1), known, color="0.55", linewidth=2, label="знакомые бренды")
    axis.plot(range(1, len(new) + 1), new, color="black", linewidth=2, label="новые бренды")
    axis.set_xlabel("Бренды, отсортированные по полноте")
    axis.set_ylabel("Доля верных находок")
    axis.set_ylim(0, 1.02)
    axis.legend(frameon=False)
    figure.savefig(FIGURES / "l01_brand_tail.png")
    plt.close(figure)


def detector_tradeoff() -> None:
    """Точность против времени на кадр для детекторов первой ступени."""
    points = [
        ("Faster R-CNN, QMUL", 0.5664, 0.10, (8, 8)),
        ("Faster R-CNN, новые", 0.4856, 0.10, (-125, -20)),
        ("OWLv2", 0.4783, 1.18, (-10, 8)),
        ("OWL-ViT", 0.4505, 0.19, (8, 8)),
        ("Grounding DINO", 0.4312, 0.24, (8, -14)),
        ("YOLO-World", 0.1814, 0.04, (8, 8)),
        ("Faster R-CNN, COCO", 0.0919, 0.10, (8, -14)),
    ]
    figure, axis = plt.subplots()
    for label, quality, seconds, offset in points:
        axis.scatter([seconds], [quality], color="black", s=28, zorder=3)
        arrow = {"arrowstyle": "-", "color": "0.6", "lw": 0.8} if label.endswith("новые") else None
        axis.annotate(
            label, (seconds, quality), textcoords="offset points", xytext=offset,
            fontsize=8, arrowprops=arrow,
        )
    axis.set_xscale("log")
    axis.set_xlabel("Секунд на кадр (A10, логарифмическая шкала)")
    axis.set_ylabel("mAP@0,5 по брендам")
    axis.set_ylim(0, 0.62)
    figure.savefig(FIGURES / "detector_tradeoff.png")
    plt.close(figure)


def bfw_subgroups() -> None:
    """TAR по восьми подгруппам BFW для трёх моделей."""
    paths = {
        "M0": FACES / "F02_subgroup_gap/runs/20261120T090016Z_m0/summary_f02_m0.json",
        "M1": FACES / "F02_subgroup_gap/runs/20261120T085335Z_seed7/summary_f02.json",
        "M2": FACES / "F02_subgroup_gap/runs/20261120T090047Z_m2/summary_f02_m2.json",
    }
    groups = [
        "asian_females", "asian_males", "black_females", "black_males",
        "indian_females", "indian_males", "white_females", "white_males",
    ]
    labels = [
        "азиат.\nж.", "азиат.\nм.", "чёрные\nж.", "чёрные\nм.",
        "инд.\nж.", "инд.\nм.", "белые\nж.", "белые\nм.",
    ]
    values = {
        model: [read(path)["verification"]["per_subgroup"][group] for group in groups]
        for model, path in paths.items()
    }
    width = 0.26
    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    legend = {"M0": "M0 MobileFaceNet", "M1": "M1 ResNet50", "M2": "M2 ResNet100"}
    for offset, (model, color) in enumerate((("M0", "0.78"), ("M1", "0.45"), ("M2", "black"))):
        positions = [index + (offset - 1) * width for index in range(len(groups))]
        axis.bar(positions, values[model], width=width, color=color, label=legend[model])
    axis.set_xticks(list(range(len(groups))))
    axis.set_xticklabels(labels, fontsize=8, rotation=25, ha="right")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("TAR при FAR = 10⁻³")
    axis.legend(frameon=False, ncol=3, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.02))
    figure.savefig(FIGURES / "bfw_subgroups.png")
    plt.close(figure)


def f03_calibration() -> None:
    """Разрыв TAR при разных правилах калибровки."""
    data = read(FACES / "F03_calibration/summary.json")["by_model"]
    modes = [("global", "общий порог"), ("calibrated", "порог на подгруппу"), ("fsn", "FSN")]
    models = ["M0", "M1", "M2"]
    legend = {"M0": "M0 MobileFaceNet", "M1": "M1 ResNet50", "M2": "M2 ResNet100"}
    width = 0.25
    figure, axis = plt.subplots()
    for offset, (model, color) in enumerate(zip(models, ("0.78", "0.45", "black"))):
        positions = [index + (offset - 1) * width for index in range(len(modes))]
        values = [data[model]["by_mode"][mode]["gap_pp"] for mode, _ in modes]
        axis.bar(positions, values, width=width, color=color, label=legend[model])
    axis.set_xticks(list(range(len(modes))))
    axis.set_xticklabels([label for _, label in modes])
    axis.set_ylabel("Разрыв TAR, п.п.")
    axis.set_ylim(0, max(max(data[m]["by_mode"][mode]["gap_pp"] for mode, _ in modes) for m in models) * 1.2)
    axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8)
    figure.subplots_adjust(top=0.84)
    figure.savefig(FIGURES / "f03_calibration.png", bbox_inches="tight")
    plt.close(figure)


def f07_int8() -> None:
    """Квантование int8: TAR и разрыв для двух моделей."""
    baseline = {"M0": (0.8438, 18.01), "M1": (0.8975, 12.51)}
    variants = {
        "M0": [
            ("FP32", baseline["M0"][0], baseline["M0"][1]),
            ("int8, поканальное", read(FACES / "F07_quantization/results_f07_m0_pc/summary_f07_m0_pc.json")["TAR@FAR=1e-3"], read(FACES / "F07_quantization/results_f07_m0_pc/summary_f07_m0_pc.json")["subgroup_gap_pp"]),
            ("int8, потензорное", read(FACES / "F07_quantization/results_f07_m0_pt/summary_f07_m0_pt.json")["TAR@FAR=1e-3"], read(FACES / "F07_quantization/results_f07_m0_pt/summary_f07_m0_pt.json")["subgroup_gap_pp"]),
        ],
        "M1": [
            ("FP32", baseline["M1"][0], baseline["M1"][1]),
            ("int8, поканальное", read(FACES / "F07_quantization/results_f07_m1_pc/summary_f07_m1_pc.json")["TAR@FAR=1e-3"], read(FACES / "F07_quantization/results_f07_m1_pc/summary_f07_m1_pc.json")["subgroup_gap_pp"]),
            ("int8, потензорное", read(FACES / "F07_quantization/results_f07_m1_pt/summary_f07_m1_pt.json")["TAR@FAR=1e-3"], read(FACES / "F07_quantization/results_f07_m1_pt/summary_f07_m1_pt.json")["subgroup_gap_pp"]),
        ],
    }
    legend = {"M0": "M0 MobileFaceNet", "M1": "M1 ResNet50"}
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for axis, index, ylabel in ((axes[0], 1, "TAR при FAR = 10⁻³"), (axes[1], 2, "Разрыв TAR, п.п.")):
        for offset, (model, color) in enumerate((("M0", "0.65"), ("M1", "black"))):
            positions = [i + (offset - 0.5) * 0.36 for i in range(3)]
            values = [row[index] for row in variants[model]]
            axis.bar(positions, values, width=0.36, color=color, label=legend[model])
        axis.set_xticks(list(range(3)))
        axis.set_xticklabels(["FP32", "int8\nпоканальное", "int8\nпотензорное"], fontsize=8)
        axis.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    figure.savefig(FIGURES / "f07_int8.png")
    plt.close(figure)


def l11_latency() -> None:
    """Время сопоставления с галереей при росте числа брендов."""
    data = read(LOGO / "L11_gallery_scale/summary.json")
    sizes = [47, 500, 2000, 12140]
    values = [data["by_size"][str(size)]["sec_matching"] for size in sizes]
    figure, axis = plt.subplots()
    axis.plot(sizes, values, marker="o", color="black")
    axis.set_xscale("log")
    axis.set_xlabel("Число брендов в галерее")
    axis.set_ylabel("Секунд на сопоставление")
    axis.set_xticks(sizes)
    axis.set_xticklabels([f"{size:,}".replace(",", " ") for size in sizes])
    axis.annotate(f"{values[-1]:.2f} с", xy=(sizes[-1], values[-1]), xytext=(-50, 10), textcoords="offset points", fontsize=9)
    figure.savefig(FIGURES / "l11_latency.png")
    plt.close(figure)


def bfw_examples() -> None:
    """BFW: верная пара, пограничный пропуск и ложное совпадение."""
    from PIL import Image

    root = ROOT / "data/raw/bfw/cropped"
    rows = [
        ("black_males/n004824/0001_01.jpg", "black_males/n004824/0324_01.jpg",
         "одна персона\nсходство 0,98 > порога", "black"),
        ("asian_females/n003153/0172_02.jpg", "asian_females/n003153/0470_01.jpg",
         "одна персона\n0,26 < порога — пропуск", "#a00000"),
        ("asian_females/n005077/0002_01.jpg", "asian_females/n007378/0019_01.jpg",
         "разные люди\n0,40 > порога — ложное совпадение", "#a00000"),
    ]
    figure, axes = plt.subplots(len(rows), 3, figsize=(7.2, 1.65 * len(rows)))
    for row, (first, second, label, color) in enumerate(rows):
        for column, relative in enumerate((first, second)):
            image = Image.open(root / relative).convert("RGB").resize((150, 150), Image.Resampling.LANCZOS)
            axes[row, column].imshow(image)
            axes[row, column].axis("off")
            for spine in axes[row, column].spines.values():
                spine.set_visible(True)
                spine.set_color(color)
                spine.set_linewidth(2)
        axes[row, 0].set_title("эталон" if row == 0 else "кадр 1", fontsize=9)
        axes[row, 1].set_title("найдено" if row == 0 else "кадр 2", fontsize=9)
        axes[row, 2].axis("off")
        axes[row, 2].text(0.0, 0.5, label, fontsize=8.5, color=color, va="center")
    figure.tight_layout()
    figure.savefig(FIGURES / "bfw_examples.png")
    plt.close(figure)


def rfw_examples() -> None:
    """RFW, African: одна персона и разные персоны."""
    from PIL import Image

    root = ROOT / "data/raw/rfw/test/data/African"
    rows = [
        ("m.010lz5/m.010lz5_0001.jpg", "m.010lz5/m.010lz5_0002.jpg", "одна персона"),
        ("m.011y5k/m.011y5k_0001.jpg", "m.01257s/m.01257s_0001.jpg", "разные персоны"),
    ]
    figure, axes = plt.subplots(len(rows), 2, figsize=(4.6, 2.4 * len(rows)))
    for row, (first, second, label) in enumerate(rows):
        for column, relative in enumerate((first, second)):
            image = Image.open(root / relative).convert("RGB").resize((170, 170), Image.Resampling.LANCZOS)
            axes[row, column].imshow(image)
            axes[row, column].axis("off")
        axes[row, 0].set_title(label, fontsize=9)
        axes[row, 1].set_title("", fontsize=9)
    figure.tight_layout()
    figure.savefig(FIGURES / "rfw_examples.png")
    plt.close(figure)


def l15_text() -> None:
    """L15: текстовый поиск против случайного кадра."""
    data = read(LOGO / "L15_multimodal_search/summary.json")["by_group"]["visual"]
    text = data["text"]
    values = [
        text["region_recall@10"] * 100,
        text["region_recall@50"] * 100,
        text["frame_recall@10"] * 100,
        data["random_frame_recall@10"] * 100,
    ]
    labels = ["область@10", "область@50", "кадр@10", "случайный\nкадр@10"]
    figure, axis = plt.subplots()
    colors = ["black", "black", "black", "0.75"]
    axis.bar(labels, values, color=colors)
    axis.set_ylabel("Полнота, %")
    axis.set_ylim(0, 100)
    axis.text(
        0.02, 0.96,
        f"MRR@10 = {text['mrr@10']:.2f}",
        transform=axis.transAxes, ha="left", va="top", fontsize=9,
    )
    figure.savefig(FIGURES / "l15_text.png")
    plt.close(figure)


def l15_first_hit() -> None:
    """L15: на каком месте впервые находится бренд по 27 описаниям."""
    rows = [
        row
        for row in read(LOGO / "L15_multimodal_search/summary.json")["rows"]
        if row["type"] == "visual"
    ]
    categories = [
        ("1", lambda rank: rank == 1),
        ("2", lambda rank: rank == 2),
        ("3–5", lambda rank: rank is not None and 3 <= rank <= 5),
        ("6–10", lambda rank: rank is not None and 6 <= rank <= 10),
        ("не найдено", lambda rank: rank is None or rank > 10),
    ]
    channels = [
        ("text", "текст", "0.35"),
        ("visual", "эталон", "0.75"),
        ("combined", "комбинация", "0.50"),
    ]
    values = {
        key: [sum(1 for row in rows if test(row[key]["first_hit_rank"])) for _, test in categories]
        for key, _, _ in channels
    }
    positions = list(range(len(categories)))
    width = 0.26
    figure, axis = plt.subplots(figsize=(7.0, 3.8))
    for index, (key, label, color) in enumerate(channels):
        offset = (index - 1) * width
        bars = axis.bar(
            [p + offset for p in positions],
            values[key],
            width=width,
            color=color,
            label=label,
        )
        for bar, value in zip(bars, values[key]):
            if value:
                axis.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.3,
                    str(value),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    axis.set_xticks(positions)
    axis.set_xticklabels([name for name, _ in categories])
    axis.set_xlabel("Место первого попадания")
    axis.set_ylabel("Число описаний")
    axis.set_ylim(0, max(max(v) for v in values.values()) + 3)
    axis.legend(frameon=False, ncol=3, loc="upper right")
    figure.savefig(FIGURES / "l15_first_hit.png")
    plt.close(figure)


def video_metadata_flow() -> None:
    """Схема обработки видео и метаданных: реализованное и проектное."""
    from matplotlib.patches import FancyBboxPatch

    figure, axis = plt.subplots(figsize=(8.4, 5.2))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 7)
    axis.axis("off")

    def box(x, y, width, height, text, dashed=False):
        patch = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor="white", edgecolor="black", linewidth=1.2,
            linestyle="--" if dashed else "-",
        )
        axis.add_patch(patch)
        axis.text(x + width / 2, y + height / 2, text, ha="center", va="center",
                  fontsize=7.5, linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        axis.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops={"arrowstyle": "->", "color": "0.3", "lw": 1.1,
                        "shrinkA": 2, "shrinkB": 2},
        )

    box(0.2, 5.6, 1.8, 0.9, "Актив:\nфото / видео")
    box(2.4, 5.6, 2.8, 0.9, "Нормализация:\nкадры, EXIF, превью")
    box(5.8, 5.6, 2.2, 0.9, "Детекция\nлоготипов")
    box(8.6, 5.6, 3.0, 0.9, "Трекинг и OBB\n(план)", dashed=True)
    box(5.8, 4.0, 2.2, 0.9, "Эмбеддинги\nи словари")
    box(8.6, 3.9, 3.0, 1.0, "Экспозиция:\nдлительность,\nплощадь (план)", dashed=True)
    box(8.6, 2.4, 3.0, 0.9, "Автотеги\n(проект)", dashed=True)
    box(5.4, 1.0, 4.2, 0.9, "Карточка актива,\nпоиск и API")

    arrow(2.0, 6.05, 2.4, 6.05)
    arrow(5.2, 6.05, 5.8, 6.05)
    arrow(8.0, 6.05, 8.6, 6.05)
    arrow(10.1, 5.6, 10.1, 4.9)
    arrow(10.1, 3.9, 10.1, 3.3)
    arrow(5.0, 5.6, 6.2, 4.9)
    arrow(8.0, 4.45, 8.6, 2.85)
    arrow(6.9, 4.0, 6.9, 1.9)
    arrow(8.8, 2.4, 8.8, 1.9)

    axis.text(0.2, 0.35, "Сплошная рамка — реализовано; пунктир — проектный блок, не проверенный на данных.",
              fontsize=7.5, color="0.35")
    figure.savefig(FIGURES / "video_metadata_flow.png", bbox_inches="tight")
    plt.close(figure)


def _ablation_bars(items: list[tuple[str, float, str]], path: Path, xlabel: str) -> None:
    items = sorted(items, key=lambda item: item[1], reverse=True)
    labels = [item[0] for item in items]
    values = [item[1] for item in items]
    colors = [item[2] for item in items]
    figure, axis = plt.subplots(figsize=(6.3, 4.6))
    positions = list(range(len(items)))
    axis.barh(positions, values, color=colors)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels)
    axis.invert_yaxis()
    axis.set_xlabel(xlabel)
    axis.set_xlim(0, max(values) * 1.18)
    for position, value in zip(positions, values):
        axis.text(value + 0.004, position, f"{value:.4f}".replace(".", ","), va="center", fontsize=8)
    figure.savefig(path)
    plt.close(figure)


def ablation_encoders() -> None:
    l03 = read(LOGO / "L03_encoder_transfer/summary.json")["by_model"]
    l13 = read(LOGO / "L13_external_encoders/summary.json")["by_model"]
    l18 = read(LOGO / "L18_large_encoders/summary.json")["by_model"]
    metric = "mAP@0.5 (VOC)"
    items = [
        ("SigLIP, со всеми брендами (верхняя граница)", l03["enc_siglip_known"]["metrics"][metric], "0.75"),
        ("SigLIP, без брендов зачёта (наш)", l13["enc_siglip_ft"]["metrics"][metric], "black"),
        ("MobileCLIP-S1", l18["enc2_mobileclip"]["metrics"][metric], "0.45"),
        ("SigLIP base", l03["enc_siglip"]["metrics"][metric], "0.45"),
        ("SigLIP2 base", l13["enc_siglip2"]["metrics"][metric], "0.45"),
        ("SigLIP2 so400m", l18["enc2_siglip2_so400m"]["metrics"][metric], "0.45"),
        ("CLIP ViT-L/14", l18["enc2_clip_large"]["metrics"][metric], "0.45"),
        ("CLIP ViT-B/32", l03["enc_clip"]["metrics"][metric], "0.45"),
        ("DINOv2 base", l13["enc_dinov2"]["metrics"][metric], "0.45"),
    ]
    _ablation_bars(items, FIGURES / "ablation_encoders.png", "mAP@0,5 по кадрам")


def ablation_detectors() -> None:
    l05 = read(LOGO / "L05_detector_vs_encoder/summary.json")["by_model"]
    l14 = read(LOGO / "L14_external_detectors/summary.json")["by_model"]
    metric = "mAP@0.5 (VOC)"
    items = [
        ("Faster R-CNN, со всеми брендами (верхняя граница)", l05["det_frcnn_known"]["metrics"][metric], "0.75"),
        ("Faster R-CNN, без брендов зачёта (наш)", l05["det_frcnn_new"]["metrics"][metric], "black"),
        ("OWLv2", l05["det_owlv2"]["metrics"][metric], "0.45"),
        ("OWL-ViT", l05["det_owlvit"]["metrics"][metric], "0.45"),
        ("Grounding DINO", l14["det_grounding_dino"]["metrics"][metric], "0.45"),
        ("YOLO-World", l14["det_yolo_world"]["metrics"][metric], "0.45"),
        ("Faster R-CNN только COCO", l05["det_frcnn_coco"]["metrics"][metric], "0.45"),
    ]
    _ablation_bars(items, FIGURES / "ablation_detectors.png", "mAP@0,5 по кадрам")


def za_africa_detectors() -> None:
    l16 = read(LOGO / "L16_za_detector_matrix/summary.json")["by_model"]
    l17 = read(LOGO / "L17_africa_logodet_detectors/summary.json")["by_model"]
    metric = "mAP@0.5 (VOC)"
    groups = [
        ("OWLv2", "za_owlv2", "af_owlv2"),
        ("FRCNN\nсо всеми", "za_frcnn_known", "af_frcnn_known"),
        ("FRCNN\nбез зачёта", "za_frcnn_new", "af_frcnn_new"),
        ("Grounding\nDINO", "za_grounding_dino", "af_grounding_dino"),
        ("YOLO-World", "za_yolo_world", "af_yolo_world"),
    ]
    za = [l16[za_key]["metrics"][metric] for _, za_key, _ in groups]
    africa = [l17[af_key]["metrics"][metric] for _, _, af_key in groups]
    labels = [label for label, _, _ in groups]

    figure, axis = plt.subplots(figsize=(7.2, 3.8))
    positions = list(range(len(labels)))
    width = 0.38
    axis.bar([p - width / 2 for p in positions], za, width, color="0.25", label="синтетика ЮАР (L16)")
    axis.bar([p + width / 2 for p in positions], africa, width, color="0.65", label="африканские бренды LogoDet (L17)")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel("mAP@0,5 по кадрам")
    axis.set_ylim(0, 0.85)
    axis.legend(frameon=False, fontsize=8)
    for position, value in zip(positions, za):
        axis.text(position - width / 2, value + 0.015, f"{value:.3f}".replace(".", ","), ha="center", fontsize=7)
    for position, value in zip(positions, africa):
        axis.text(position + width / 2, value + 0.015, f"{value:.3f}".replace(".", ","), ha="center", fontsize=7)
    figure.savefig(FIGURES / "za_africa_detectors.png")
    plt.close(figure)


def f05_shots() -> None:
    data = read(FACES / "F05_shots_curve/summary.json")
    by_run = data["by_model"]["M1"]["by_run"]
    ks = [1, 2, 3, 4, 5]
    recall1 = [by_run[f"Recall@1 (k={k})"]["mean"] * 100 for k in ks]
    recall5 = [by_run[f"Recall@5 (k={k})"]["mean"] * 100 for k in ks]
    figure, axis = plt.subplots()
    axis.plot(ks, recall1, marker="o", color="black", label="Recall@1")
    axis.plot(ks, recall5, marker="s", color="0.55", label="Recall@5")
    axis.set_xlabel("Снимков на человека")
    axis.set_ylabel("Recall, %")
    axis.set_xticks(ks)
    axis.set_ylim(88, 97)
    axis.legend(frameon=False)
    figure.savefig(FIGURES / "f05_shots.png")
    plt.close(figure)


def f06_cascade() -> None:
    data = read(FACES / "F06_cascade_gallery/summary.json")
    identification = data["by_cascade"]["buffalo_l"]["identification"]
    ns = [5, 10, 20, 50, 100]
    recall = [identification[f"n{n}"]["recall@5"] * 100 for n in ns]
    miss = [identification[f"n{n}"]["miss_rate_light"] * 100 for n in ns]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    positions = list(range(len(ns)))
    axes[0].plot(positions, recall, marker="o", color="black")
    axes[0].set_title("Recall@5 каскада")
    axes[0].set_ylim(95.5, 96.3)
    axes[1].plot(positions, miss, marker="s", color="0.45")
    axes[1].set_title("Промах лёгкой модели")
    axes[1].set_ylim(0, 5)
    for axis in axes:
        axis.set_xlabel("Кандидатов N")
        axis.set_xticks(positions)
        axis.set_xticklabels([str(n) for n in ns])
        axis.set_ylabel("%")
    figure.tight_layout()
    figure.savefig(FIGURES / "f06_cascade.png")
    plt.close(figure)


def l20_fusion_example() -> None:
    from PIL import Image, ImageDraw, ImageFont

    base = LOGO / "L20_detector_ensemble_rule/results"
    truth = read(base / "truth_ens_nms.json")
    frame = "logos32plus_002594.jpg"
    image_path = ROOT / "data/raw/qmul_openlogo/JPEGImages" / frame
    source = Image.open(image_path).convert("RGB")
    methods = [
        ("NMS", "predictions_ens_nms.json"),
        ("WBF", "predictions_ens_wbf.json"),
        ("Soft-NMS", "predictions_ens_soft_nms.json"),
    ]
    selected = []
    for title, filename in methods:
        predictions = [
            item for item in read(base / filename) if item["file"] == frame
        ]
        predictions.sort(key=lambda item: item.get("final_score", 0), reverse=True)
        selected.append((title, predictions[:10]))

    boxes = list(truth.get(frame, []))
    for _, predictions in selected:
        boxes.extend(predictions)
    xs = [box["bbox"][0] for box in boxes] + [box["bbox"][0] + box["bbox"][2] for box in boxes]
    ys = [box["bbox"][1] for box in boxes] + [box["bbox"][1] + box["bbox"][3] for box in boxes]
    left = max(0, min(xs) - 30)
    top = max(0, min(ys) - 30)
    right = min(source.width, max(xs) + 30)
    bottom = min(source.height, max(ys) + 30)
    source = source.crop((left, top, right, bottom))

    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        font = ImageFont.load_default()

    panels = []
    for title, predictions in selected:
        image = source.copy()
        draw = ImageDraw.Draw(image)
        for item in truth.get(frame, []):
            x, y, w, h = item["bbox"]
            draw.rectangle([x - left, y - top, x - left + w, y - top + h], outline=(0, 140, 0), width=3)
        for item in predictions:
            x, y, w, h = item["bbox"]
            draw.rectangle([x - left, y - top, x - left + w, y - top + h], outline=(190, 30, 30), width=3)
        image.thumbnail((640, 480))
        panels.append((title, image))

    width = sum(panel.width for _, panel in panels) + 20 * (len(panels) + 1)
    height = max(panel.height for _, panel in panels) + 60
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    offset = 20
    for title, panel in panels:
        canvas.paste(panel, (offset, 50))
        draw.text((offset, 12), title, fill="black", font=font)
        offset += panel.width + 20
    canvas.save(FIGURES / "l20_fusion_example.jpg", quality=92)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    l02_exemplars()
    l11_gallery()
    fpr_curves()
    f04_rfw()
    l01_seeds()
    l01_sizes()
    l19_sizes()
    logo_reference_hits()
    l01_brand_tail()
    detector_tradeoff()
    bfw_subgroups()
    f03_calibration()
    f07_int8()
    l11_latency()
    bfw_examples()
    rfw_examples()
    l15_text()
    video_metadata_flow()
    ablation_encoders()
    ablation_detectors()
    za_africa_detectors()
    f05_shots()
    f06_cascade()
    l15_first_hit()
    l20_fusion_example()
    names = (
        "l02_exemplars", "l11_gallery", "fpr_curve", "f04_rfw", "l01_seeds",
        "l01_sizes", "l19_sizes", "logo_reference_hits", "l01_brand_tail",
        "detector_tradeoff", "bfw_subgroups", "f03_calibration", "f07_int8",
        "l11_latency", "bfw_examples", "rfw_examples", "l15_text",
        "video_metadata_flow", "ablation_encoders", "ablation_detectors",
        "za_africa_detectors", "f05_shots", "f06_cascade", "l15_first_hit",
    )
    for name in names:
        path = FIGURES / f"{name}.png"
        print(f"{path.relative_to(ROOT)} {path.stat().st_size} байт")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
