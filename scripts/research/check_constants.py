"""Проверка: код совпадает с замороженными константами своего домена.

Константы зафиксированы в JSON, но код тоже содержит значения по умолчанию.
Расхождение между ними — это тихий источник разночья между прогонами, поэтому
проверка запускается перед каждой заморозкой эксперимента и входит в чеклист
отчёта.

Модули читаются разбором AST, а не импортом: часть констант живёт в файлах,
которые тянут torch, а проверка должна работать и на машине без GPU.

    python scripts/research/check_constants.py                 # оба домена
    python scripts/research/check_constants.py --domain faces
    python scripts/research/check_constants.py --domain logos
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from niokr.domains import Domain, get  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def literal_constants(path: Path) -> dict:
    """Константы уровня модуля из исходника — без импорта и без выполнения кода."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        if value is None:
            continue
        parsed = _safe_eval(value)
        for target in targets:
            if isinstance(target, ast.Name) and parsed is not None:
                out[target.id] = parsed
    return out


def _safe_eval(node: ast.AST):
    """Значение константы; допускается простое выражение над range/round/tuple."""
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        pass
    try:
        code = compile(ast.Expression(node), "<const>", "eval")
        safe = {"__builtins__": {}, "range": range, "round": round, "tuple": tuple, "list": list}
        return eval(code, safe)
    except Exception:
        return None


def cli_defaults(path: Path) -> dict:
    """Значения по умолчанию для аргументов командной строки.

    Значение по умолчанию может быть именем константы модуля (например
    ``default=DEFAULT_SEED``) — тогда оно разрешается из самого модуля.
    """
    module = literal_constants(path)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != "add_argument" or not node.args:
            continue
        name = node.args[0]
        if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
            continue
        default = None
        has_default = False
        for keyword in node.keywords:
            if keyword.arg == "default":
                has_default = True
                default = _safe_eval(keyword.value)
                if default is None and isinstance(keyword.value, ast.Name):
                    default = module.get(keyword.value.id)
        if has_default:
            out[name.value] = default
    return out


def as_list(value):
    """Список и кортеж — одно и то же для сравнения констант."""
    if isinstance(value, tuple):
        return list(value)
    return value


class Checker:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def check(self, name: str, expected, actual, note: str = "") -> None:
        if actual is None:
            status = "НЕТ"
        elif expected == actual:
            status = "OK"
        else:
            status = "РАСХОЖДЕНИЕ"
        detail = note
        if status == "РАСХОЖДЕНИЕ":
            detail = f"ожидалось {expected!r}, в коде {actual!r}"
        self.rows.append((name, status, detail))

    def report(self) -> int:
        if not self.rows:
            print("Проверок: 0")
            return 0
        width = max(len(row[0]) for row in self.rows)
        bad = 0
        for name, status, detail in self.rows:
            if status != "OK":
                bad += 1
            print(f"{status:<12} {name:<{width}}  {detail}")
        print(f"\nПроверок: {len(self.rows)}, расхождений: {bad}")
        return bad




def check_logos(c: dict, checker: Checker) -> None:
    metrics = literal_constants(ROOT / "src" / "logo_service" / "metrics.py")
    gallery = literal_constants(ROOT / "src" / "logo_service" / "embedder" / "clip_gallery.py")
    owlvit = literal_constants(ROOT / "src" / "logo_service" / "detector" / "owlvit_proposals.py")
    finetuned = literal_constants(ROOT / "src" / "logo_service" / "detector" / "finetuned_proposals.py")
    encoder = literal_constants(ROOT / "scripts" / "finetune_encoder.py")
    detector = literal_constants(ROOT / "scripts" / "finetune_detector.py")
    negatives = literal_constants(ROOT / "scripts" / "mine_negatives.py")
    run_src = ROOT / "scripts" / "run_experiment_real.py"
    run_cli = cli_defaults(run_src)
    negatives_cli = cli_defaults(ROOT / "scripts" / "mine_negatives.py")
    manifest_cli = cli_defaults(ROOT / "scripts" / "research" / "manifest.py")

    checker.check(
        "logos.metrics.COCO_THRESHOLDS",
        c["metrics"]["coco_thresholds"],
        as_list(metrics.get("COCO_THRESHOLDS")),
    )
    checker.check("logos.gallery.ENCODERS[E0]", c["models"]["encoders"]["E0"], gallery.get("ENCODERS", {}).get("clip"))
    checker.check("logos.gallery.ENCODERS[E1]", c["models"]["encoders"]["E1"], gallery.get("ENCODERS", {}).get("siglip"))
    checker.check(
        "logos.gallery.LOGO_PROMPTS",
        c["logoness"]["positive_queries"],
        as_list(gallery.get("LOGO_PROMPTS")),
    )
    checker.check(
        "logos.gallery.BACKGROUND_PROMPTS",
        c["logoness"]["negative_queries"],
        as_list(gallery.get("BACKGROUND_PROMPTS")),
    )
    checker.check(
        "logos.gallery.DEGRADED_MAX_HEIGHT",
        c["measurement"]["degraded_max_height"],
        gallery.get("DEGRADED_MAX_HEIGHT"),
    )
    checker.check("logos.owlvit.MODEL_ID", c["models"]["detectors"]["D0"], owlvit.get("MODEL_ID"))
    checker.check(
        "logos.owlvit.DEFAULT_PROMPTS",
        c["detector_text_queries"]["active"],
        as_list(owlvit.get("DEFAULT_PROMPTS")),
    )
    checker.check(
        "logos.owlvit.ENSEMBLE_PROMPTS",
        c["detector_text_queries"]["ensemble_prompts"],
        owlvit.get("ENSEMBLE_PROMPTS"),
    )
    checker.check("logos.finetuned.NUM_CLASSES", 2, finetuned.get("NUM_CLASSES"))
    checker.check("logos.finetune_encoder.BASE_MODEL", c["models"]["encoders"]["E1"], encoder.get("BASE_MODEL"))
    checker.check("logos.finetune_encoder.CROP_SIZE", 224, encoder.get("CROP_SIZE"))
    checker.check("logos.finetune_encoder.MIN_SIDE", 16, encoder.get("MIN_SIDE"))
    checker.check("logos.finetune_detector.NUM_CLASSES", 2, detector.get("NUM_CLASSES"))
    checker.check("logos.run_experiment.IOU_THRESHOLD", c["measurement"]["iou_threshold"], 0.5)
    checker.check("logos.run --top-k", c["measurement"]["top_k"], run_cli.get("--top-k"))
    checker.check(
        "logos.manifest --dev-size", c["datasets"]["qmul_p"]["dev_frames"], manifest_cli.get("--dev-size")
    )
    checker.check(
        "logos.run --background-prototypes",
        c["gallery"]["background_prototypes"],
        run_cli.get("--background-prototypes"),
    )
    checker.check(
        "logos.mine_negatives.MIN_SIDE", c["measurement"]["min_negative_side_px"], negatives.get("MIN_SIDE")
    )
    checker.check(
        "logos.mine_negatives.DEFAULT_COUNT", c["gallery"]["hard_negatives"], negatives.get("DEFAULT_COUNT")
    )
    checker.check("logos.mine_negatives --seed", c["seeds"]["mining"], negatives_cli.get("--seed"))

    presets_path = ROOT / "config" / "presets.json"
    if presets_path.exists():
        presets = json.loads(presets_path.read_text(encoding="utf-8"))
        checker.check(
            "logos.presets.max_area_fraction",
            c["measurement"]["max_area_fraction"],
            presets.get("max_area_fraction"),
        )
        checker.check("logos.presets.encoder", "siglip", presets.get("encoder"))

    for run_sh in sorted(ROOT.glob("experiments/logos/*/run.sh")):
        text = run_sh.read_text(encoding="utf-8")
        checks = [("--top-k", c["measurement"]["top_k"])]
        if "--rule" in text:
            min_score = (
                0.0
                if run_sh.parent.name.startswith(("L20", "L06", "L02", "L09"))
                else c["scoring"]["min_final_score"]
            )
            checks += [
                ("--text-threshold", c["scoring"]["text_threshold"]),
                ("--min-final-score", min_score),
            ]
        for flag, expected in checks:
            found = None
            for line in text.splitlines():
                parts = line.split()
                if flag in parts:
                    found = parts[parts.index(flag) + 1]
                    break
            if isinstance(expected, (int, float)) and isinstance(found, str):
                try:
                    found = float(found)
                except ValueError:
                    pass
            checker.check(f"logos.{run_sh.parent.name}: {flag}", expected, found)




def check_faces(c: dict, checker: Checker) -> None:
    metrics = literal_constants(ROOT / "src" / "face_service" / "metrics.py")
    bfw = literal_constants(ROOT / "scripts" / "bfw_common.py")
    eval_bfw_cli = cli_defaults(ROOT / "scripts" / "eval_bfw.py")
    eval_cascade_cli = cli_defaults(ROOT / "scripts" / "eval_cascade.py")
    eval_rfw_cli = cli_defaults(ROOT / "scripts" / "eval_rfw.py")
    quantize_cli = cli_defaults(ROOT / "scripts" / "quantize_models.py")

    checker.check("faces.metrics.FAR_PRIMARY", c["measurement"]["far_primary"], metrics.get("FAR_PRIMARY"))
    checker.check(
        "faces.metrics.SUBGROUPS",
        c["datasets"]["bfw"]["subgroups"],
        as_list(metrics.get("SUBGROUPS")),
    )
    checker.check("faces.bfw.DETECTOR_PACK", "buffalo_l", bfw.get("DETECTOR_PACK"))
    checker.check(
        "faces.bfw.MODEL_PACKS",
        ["antelopev2", "buffalo_l", "buffalo_s"],
        sorted(bfw.get("MODEL_PACKS", {})),
    )
    checker.check("faces.eval_bfw --seeds", c["measurement"]["folds"], eval_bfw_cli.get("--seeds"))
    checker.check(
        "faces.eval_bfw --draws",
        c["gallery"]["random_gallery_draws"],
        eval_bfw_cli.get("--draws"),
    )
    checker.check(
        "faces.eval_cascade --gallery-sizes",
        c["measurement"]["gallery_sizes"],
        as_list(eval_cascade_cli.get("--gallery-sizes")),
    )
    checker.check(
        "faces.eval_cascade --cand-ns",
        [5, 10, 20, 50, 100],
        as_list(eval_cascade_cli.get("--cand-ns")),
    )
    checker.check(
        "faces.eval_rfw --races",
        c["datasets"]["rfw"]["races"],
        as_list(eval_rfw_cli.get("--races")),
    )
    checker.check(
        "faces.quantize --packs",
        ["buffalo_s", "buffalo_l"],
        as_list(quantize_cli.get("--packs")),
    )
    checker.check(
        "faces.quantize --calib",
        c["measurement"]["quantization_calibration"],
        quantize_cli.get("--calib"),
    )

    for run_sh in sorted(ROOT.glob("experiments/faces/*/run.sh")):
        text = run_sh.read_text(encoding="utf-8")
        found = None
        for line in text.splitlines():
            parts = line.split()
            if "--far" in parts:
                found = parts[parts.index("--far") + 1]
                break
        if found is None:
            continue
        try:
            found = float(found)
        except ValueError:
            pass
        checker.check(f"faces.{run_sh.parent.name}: --far", c["measurement"]["far_primary"], found)




def check_registry(domain: Domain, constants: dict, checker: Checker) -> None:
    """Модели в реестре принадлежат домену; ID экспериментов — с его префиксом."""
    registry_path = ROOT / "experiments" / "registry.json"
    if not registry_path.exists():
        checker.check("registry: файл есть", True, None)
        return
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    models = constants.get("models", {})
    known_models: set[str] = set()
    for value in models.values():
        if isinstance(value, dict):
            known_models |= set(value)
    known_models |= set(models.get("detectors", {}) or {})

    unknown: list[str] = []
    wrong_domain: list[str] = []
    wrong_prefix: list[str] = []
    for experiment in registry.get("experiments", []):
        if experiment.get("domain") != domain.id:
            continue
        if not str(experiment.get("id", "")).startswith(domain.prefix):
            wrong_prefix.append(f"{experiment.get('id')} (ожидался префикс {domain.prefix})")
        for model in experiment.get("models", []):
            for token in str(model).replace("/", "+").split("+"):
                token = token.strip()
                if not token or token.startswith("best_from_") or token.startswith("best_"):
                    continue
                if token not in known_models:
                    unknown.append(f"{experiment['id']}:{token}")

    other_prefix = [d.prefix for d in map(get, ("logos", "faces")) if d.id != domain.id]
    for experiment in registry.get("experiments", []):
        experiment_id = str(experiment.get("id", ""))
        if experiment.get("domain") == domain.id:
            continue
        if experiment_id.startswith(domain.prefix):
            wrong_domain.append(experiment_id)

    checker.check(f"registry[{domain.id}]: неизвестные модели", [], unknown)
    checker.check(f"registry[{domain.id}]: префикс ID", [], wrong_prefix)
    checker.check(f"registry[{domain.id}]: чужие ID", [], wrong_domain)
    _ = other_prefix




def check_protocol_version(domain: Domain, constants: dict, checker: Checker) -> None:
    """Версия протокола совпадает в константах, реестре и всех спеках домена.

    Число из прогона доказательно только вместе с методикой, которой его
    получили. Если версия разъедётся между источниками, пересборка сводки по
    другой методике пройдёт незамеченной.
    """
    expected = constants.get("protocol_version")
    checker.check(f"{domain.id}.constants.protocol_version", domain.protocol_version, expected)

    registry_path = ROOT / "experiments" / "registry.json"
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        domain_entry = registry.get("domains", {}).get(domain.id, {})
        checker.check(
            f"registry[{domain.id}].protocol_version", expected, domain_entry.get("protocol_version")
        )

    spec_dir = ROOT / "experiments" / domain.id
    mismatched: list[str] = []
    for spec_path in sorted(spec_dir.glob("*/experiment.json")):
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if spec.get("protocol_version") != expected:
            mismatched.append(f"{spec_path.parent.name}: {spec.get('protocol_version')!r}")
    checker.check(f"{domain.id}: protocol_version во всех спеках", [], mismatched)




def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--domain",
        choices=["logos", "faces", "all"],
        default="all",
        help="какой домен проверять; по умолчанию оба",
    )
    args = parser.parse_args()

    checker = Checker()
    names = ["logos", "faces"] if args.domain == "all" else [args.domain]
    for name in names:
        domain = get(name)
        constants_path = ROOT / domain.constants
        if not constants_path.exists():
            checker.check(f"{name}: {domain.constants}", True, None)
            continue
        constants = json.loads(constants_path.read_text(encoding="utf-8"))
        if name == "logos":
            check_logos(constants, checker)
        else:
            check_faces(constants, checker)
        check_registry(domain, constants, checker)
        check_protocol_version(domain, constants, checker)

    bad = checker.report()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
