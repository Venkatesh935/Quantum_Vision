"""Run CLIP recognition on image files from the command line.

Examples (from the project root, venv active):
    python scripts/try_clip.py photos/dog.jpg photos/bus.jpg --pack all
    python scripts/try_clip.py photos/*.jpg --pack food --top-k 3 --tta
    python scripts/try_clip.py cat.jpg --labels "cat, dog, rabbit" --custom-only

Prints the top-k relative match scores, margin, entropy, the confidence band
and why it was chosen. Uses the same code path as the app.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.general_recognition import build_candidates, load_label_packs, parse_custom_labels  # noqa: E402
from src.model_registry import ModelLoadError, load_clip  # noqa: E402
from src.preprocessing import ImageValidationError, load_image  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="image paths (globs allowed)")
    parser.add_argument("--pack", default=config.ALL_PACKS_KEY, help="label pack key, or 'all'")
    parser.add_argument("--labels", default="", help="extra comma-separated labels")
    parser.add_argument("--custom-only", action="store_true", help="use only --labels")
    parser.add_argument("--top-k", type=int, default=config.DEFAULT_TOP_K)
    parser.add_argument("--tta", action="store_true", help="average centre crop, padded full view and flip")
    parser.add_argument("--no-reject", action="store_true", help="drop the 'something else' option")
    args = parser.parse_args()

    packs, errors = load_label_packs()
    for err in errors:
        print(f"[WARN] {err}")
    pack_key = config.ALL_PACKS_KEY if args.pack == "all" else args.pack
    if pack_key != config.ALL_PACKS_KEY and pack_key not in packs:
        print(f"Unknown pack '{args.pack}'. Available: all, {', '.join(packs)}")
        return 2
    custom, notes = parse_custom_labels(args.labels)
    for note in notes:
        print(f"[WARN] {note}")
    labels, source = build_candidates(packs, pack_key, custom, args.custom_only)

    try:
        recognizer = load_clip()
    except ModelLoadError as err:
        print(f"[FAIL] {err.message}\n       Next: {err.hint}")
        return 1

    paths = [p for pattern in args.images for p in (glob.glob(pattern) or [pattern])]
    for path in paths:
        print(f"\n=== {path}")
        try:
            prepared = load_image(Path(path).read_bytes(), Path(path).name)
        except (OSError, ImageValidationError) as err:
            print(f"[SKIP] {getattr(err, 'message', err)}")
            continue
        res = recognizer.recognize(
            prepared.working,
            labels,
            top_k=args.top_k,
            include_reject=not args.no_reject,
            tta=args.tta,
            label_source=source,
        )
        for i, item in enumerate(res.top_k, 1):
            print(f"  {i}. {item.label:<38} score {item.score:6.3f}   cosine {item.cosine:.3f}")
        print(
            f"  band {res.band.value:<10} margin {res.margin:.3f}  entropy {res.entropy:.3f}  "
            f"candidates {res.n_candidates}  {res.latency_ms:.0f} ms"
            f"{'  (text cache hit)' if res.text_cache_hit else ''}"
        )
        for reason in res.band_reasons:
            print(f"     - {reason}")
        for w in prepared.warnings + res.warnings:
            print(f"  [WARN] {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
