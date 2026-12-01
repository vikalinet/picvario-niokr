"""Заморозка эксперимента: фиксируются хэши всего, что определяет результат.

Заморозка — это момент, после которого правила прогона не меняются: меняется
только содержимое results. В freeze.json попадают хэши протокола, плана
статистики, констант домена, спецификации эксперимента, run.sh и снимка кода.

    python scripts/research/freeze.py --exp experiments/logos/L01_known_vs_new
    python scripts/research/freeze.py --exp experiments/faces/F01_target_tar

Перед заморозкой проверяется, что код совпадает с константами своего домена:
иначе в эксперименте зафиксируются правила, которым код не соответствует.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from common import ROOT, now_iso, read_json, sha256_file, write_json  # noqa: E402

from niokr.domains import from_experiment  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--force", action="store_true", help="перезаморозить (историю не сохранить)")
    args = parser.parse_args()

    exp_dir = (ROOT / args.exp).resolve()
    if not exp_dir.exists():
        print(f"Нет папки эксперимента: {exp_dir}", file=sys.stderr)
        return 2

    freeze_path = exp_dir / "freeze.json"
    if freeze_path.exists() and not args.force:
        print(f"Эксперимент уже заморожен: {freeze_path}")
        return 0

    spec_path = exp_dir / "experiment.json"
    spec = read_json(spec_path) if spec_path.exists() else {}
    domain = from_experiment(exp_dir, spec)

    check = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "research" / "check_constants.py"),
            "--domain",
            domain.id,
        ],
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        print(f"Проверка констант домена {domain.id} не пройдена — заморозка отменена:")
        print(check.stdout)
        return 1

    parts = {
        "PROTOCOL.md": ROOT / "docs" / "PROTOCOL.md",
        "SAP.md": ROOT / "docs" / "SAP.md",
        "constants.json": ROOT / domain.constants,
        "experiment.json": spec_path,
        "run.sh": exp_dir / "run.sh",
    }
    payload = {
        "experiment": exp_dir.name,
        "domain": domain.id,
        "frozen_at": now_iso(),
        "primary_metric": domain.primary_metric,
        "files": {
            name: {"path": str(path.relative_to(ROOT)), "sha256": sha256_file(path)}
            for name, path in parts.items()
            if path.exists()
        },
    }
    write_json(freeze_path, payload)
    print(f"Заморожено: {freeze_path}")
    print(f"  домен: {domain.id}, метрика: {domain.primary_metric}")
    for name, info in payload["files"].items():
        print(f"  {name}: {info['sha256'][:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
