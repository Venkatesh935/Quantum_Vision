"""Run multilingual OCR on image files from the command line.

Examples (from the project root, venv active):
    python scripts/try_ocr.py sign.jpg --langs en
    python scripts/try_ocr.py poster.png --langs hi,en --deskew --upscale
    python scripts/try_ocr.py samples/*.png --langs ta,en --truth samples/truth.json

--truth points to a JSON file {"<file stem>": "expected text"}; when given,
the character error rate (CER, whitespace-normalised edit distance divided by
the expected length) is printed per image. Uses the same code path as the app.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.model_registry import ModelLoadError, load_ocr  # noqa: E402
from src.ocr_engine import OCROptions, filter_ocr, validate_languages  # noqa: E402
from src.preprocessing import ImageValidationError, load_image  # noqa: E402


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(predicted: str, expected: str) -> float:
    p, e = " ".join(predicted.split()), " ".join(expected.split())
    return edit_distance(p, e) / max(1, len(e))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="image paths (globs allowed)")
    parser.add_argument("--langs", default="en", help="comma-separated codes: " + ", ".join(config.OCR_LANGUAGES))
    parser.add_argument("--min-conf", type=float, default=config.OCR_DEFAULT_MIN_CONFIDENCE)
    parser.add_argument("--grayscale", action="store_true")
    parser.add_argument("--threshold", action="store_true")
    parser.add_argument("--upscale", action="store_true")
    parser.add_argument("--deskew", action="store_true")
    parser.add_argument("--truth", type=Path, help="JSON {file stem: expected text} for CER")
    args = parser.parse_args()

    langs = tuple(x.strip() for x in args.langs.split(",") if x.strip())
    _, error = validate_languages(langs)
    if error:
        print(f"[FAIL] {error}")
        return 2
    truth = json.loads(args.truth.read_text(encoding="utf-8")) if args.truth else {}
    opts = OCROptions(args.grayscale, args.threshold, args.upscale, args.deskew)

    try:
        engine = load_ocr(langs)
    except ModelLoadError as err:
        print(f"[FAIL] {err.message}\n       Next: {err.hint}")
        return 1

    paths = [p for pattern in args.images for p in (glob.glob(pattern) or [pattern])]
    for path in paths:
        print(f"\n=== {Path(path).name}  [{', '.join(langs)}]")
        try:
            prepared = load_image(Path(path).read_bytes(), Path(path).name)
        except (OSError, ImageValidationError) as err:
            print(f"[SKIP] {getattr(err, 'message', err)}")
            continue
        raw = engine.read(prepared.working, opts)
        res = filter_ocr(raw, args.min_conf)
        print(f"  preprocessing: {', '.join(raw.preprocessing)}  |  {raw.latency_ms:.0f} ms  |  "
              f"kept {len(res.lines)}/{res.n_raw} lines, mean confidence {res.mean_confidence:.2f}")
        for line in res.lines:
            print(f"    {line.confidence:4.2f}  {line.text}")
        stem = Path(path).stem
        if stem in truth:
            print(f"  CER {cer(res.full_text, truth[stem]):.3f}  (expected: {' / '.join(truth[stem].splitlines())})")
        for w in res.warnings:
            print(f"  [WARN] {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
