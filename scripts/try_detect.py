"""Run COCO object detection on image files from the command line.

Examples (from the project root, venv active):
    python scripts/try_detect.py photos/street.jpg
    python scripts/try_detect.py photos/*.jpg --score 0.3 --iou 0.5 --out outputs/detections

Prints per-class counts and every kept box. With --out, writes annotated PNGs.
Uses the same code path as the app.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.model_registry import ModelLoadError, load_detector  # noqa: E402
from src.object_detection import annotate, filter_detections  # noqa: E402
from src.preprocessing import ImageValidationError, load_image  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="image paths (globs allowed)")
    parser.add_argument("--score", type=float, default=config.DETECTOR_DEFAULT_SCORE, help="minimum score")
    parser.add_argument("--iou", type=float, default=config.DETECTOR_DEFAULT_IOU, help="NMS IoU threshold")
    parser.add_argument("--out", type=Path, help="folder for annotated PNGs")
    args = parser.parse_args()

    try:
        detector = load_detector()
    except ModelLoadError as err:
        print(f"[FAIL] {err.message}\n       Next: {err.hint}")
        return 1
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    paths = [p for pattern in args.images for p in (glob.glob(pattern) or [pattern])]
    for path in paths:
        print(f"\n=== {path}")
        try:
            prepared = load_image(Path(path).read_bytes(), Path(path).name)
        except (OSError, ImageValidationError) as err:
            print(f"[SKIP] {getattr(err, 'message', err)}")
            continue
        raw = detector.detect_raw(prepared.working)
        res = filter_detections(raw, args.score, args.iou)
        counts = ", ".join(f"{k} ×{v}" for k, v in res.counts.items()) or "none"
        print(f"  kept {len(res.detections)} of {res.n_raw} raw boxes  |  {counts}  |  {raw.latency_ms:.0f} ms")
        for d in res.detections:
            x1, y1, x2, y2 = d.box
            print(f"    {d.label:<16} {d.score:5.2f}   [{x1:6.0f} {y1:6.0f} {x2:6.0f} {y2:6.0f}]")
        for w in prepared.warnings + res.warnings:
            print(f"  [WARN] {w}")
        if args.out:
            target = args.out / f"{Path(path).stem}_det.png"
            annotate(prepared.working, res).save(target)
            print(f"  saved {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
