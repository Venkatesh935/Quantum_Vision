"""Run Auto routing on image files and print every decision with its reasons.

Usage (from the project root, venv active):
    python scripts/try_auto.py photos/*.jpg

Uses the same probes and rules as the app's Auto mode. Missing models
(e.g. untrained GTSRB or quantum checkpoints) are reported as skipped.
"""

from __future__ import annotations

import argparse
import functools
import glob
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src import model_registry as reg  # noqa: E402
from src.general_recognition import build_candidates, load_label_packs  # noqa: E402
from src.image_router import run_probes  # noqa: E402
from src.preprocessing import ImageValidationError, load_image  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    packs, _ = load_label_packs()
    labels, _ = build_candidates(packs, config.ALL_PACKS_KEY, [], False)
    loaders = {
        "clip": functools.cache(reg.load_clip),
        "detector": functools.cache(reg.load_detector),
        "ocr": functools.cache(lambda: reg.load_ocr(("en",))),
        "traffic": functools.cache(reg.load_traffic),
        "quantum": functools.cache(reg.load_quantum),
    }
    paths = [p for pattern in args.images for p in (glob.glob(pattern) or [pattern])]
    for path in paths:
        try:
            prepared = load_image(Path(path).read_bytes(), Path(path).name)
        except (OSError, ImageValidationError) as err:
            print(f"\n=== {Path(path).name}: [SKIP] {getattr(err, 'message', err)}")
            continue
        res = run_probes(prepared.working, loaders, labels)
        suggested = [d.mode for d in res.suggested] or ["(none)"]
        print(f"\n=== {Path(path).name}  →  {', '.join(suggested)}   [{res.latency_ms:.0f} ms]")
        for d in res.decisions:
            print(f"  {'✔' if d.suggested else '·'} {d.mode:<10} {' '.join(d.reasons)}")
        for name, why in res.probes.skipped.items():
            print(f"  skipped {name}: {why}")
        for w in res.warnings:
            print(f"  [NOTE] {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
