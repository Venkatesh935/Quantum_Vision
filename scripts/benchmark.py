"""Time every engine on CPU: one cold load, then the median of N warm runs.

Usage (from the project root, venv active; plug in the charger and close other apps):
    python scripts/benchmark.py
    python scripts/benchmark.py --repeats 20 --only clip detection

Inputs are fixed synthetic images built in this script (sizes are recorded in
the output), so runs are comparable across machines and nothing private is
needed. Latency depends on content for the detector and OCR (more boxes or
lines cost more), so treat these as typical, not worst-case, numbers.
Engines that are missing are reported as skipped. Writes
outputs/benchmarks/latency.json.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import config  # noqa: E402
from src import model_registry as reg  # noqa: E402
from src.general_recognition import build_candidates, load_label_packs  # noqa: E402
from src.image_router import run_probes  # noqa: E402
from src.ocr_engine import OCROptions  # noqa: E402


def scene(size=(640, 480)) -> Image.Image:
    """Shapes plus a line of text: something for every engine to look at."""
    img = Image.new("RGB", size, (120, 160, 200))
    d = ImageDraw.Draw(img)
    d.rectangle((40, 300, 300, 440), fill=(60, 60, 60))
    d.ellipse((380, 60, 560, 240), fill=(200, 30, 30))
    d.text((60, 40), "BUS STOP 42", fill="white", font=font(48))
    return img


def text_page(size=(1000, 300)) -> Image.Image:
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    for i, line in enumerate(("Quarterly report 2026", "Revenue grew by 12 percent", "Contact: front desk")):
        d.text((30, 20 + i * 90), line, fill="black", font=font(56))
    return img


def font(size: int):
    path = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "arial.ttf")
    return ImageFont.truetype(path, size) if os.path.exists(path) else ImageFont.load_default(size)


def timed(fn, repeats: int, warmup: int = 1) -> dict:
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(repeats):
        s = time.perf_counter()
        fn()
        t.append((time.perf_counter() - s) * 1000)
    q1, med, q3 = np.percentile(t, [25, 50, 75])
    return {"median_ms": float(med), "iqr_ms": [float(q1), float(q3)], "min_ms": float(min(t)), "repeats": repeats}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--only", nargs="+", choices=["clip", "detection", "ocr", "traffic", "quantum", "auto"])
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    packs, _ = load_label_packs()
    labels, _ = build_candidates(packs, config.ALL_PACKS_KEY, [], False)
    photo, page, sign = scene(), text_page(), scene((64, 64))
    loaders = {
        "clip": functools.cache(reg.load_clip),
        "detector": functools.cache(reg.load_detector),
        "ocr": functools.cache(lambda: reg.load_ocr(("en",))),
        "traffic": functools.cache(reg.load_traffic),
        "quantum": functools.cache(reg.load_quantum),
    }
    # name -> (loader key, input description, run(engine))
    tasks = {
        "clip": ("clip", f"640×480 scene vs all label packs ({len(labels)} labels)",
                 lambda e: e.recognize(photo, labels, top_k=5, label_source="all label packs")),
        "detection": ("detector", "640×480 scene", lambda e: e.detect_raw(photo)),
        "ocr": ("ocr", "1000×300 page, 3 printed English lines", lambda e: e.read(page, OCROptions())),
        "traffic": ("traffic", "64×64 image", lambda e: e.classify(sign)),
        "quantum": ("quantum", "640×480 scene (ResNet18 + 4-qubit circuit)", lambda e: e.classify(photo)),
    }

    rows = []
    for name, (key, desc, run) in tasks.items():
        if args.only and name not in args.only:
            continue
        t0 = time.perf_counter()
        try:
            engine = loaders[key]()
        except reg.ModelLoadError as err:
            rows.append({"engine": name, "skipped": err.message})
            print(f"{name:<10} skipped: {err.message}")
            continue
        cold = (time.perf_counter() - t0) * 1000
        row = {"engine": name, "input": desc, "cold_load_ms": cold, "warm": timed(lambda: run(engine), args.repeats)}
        rows.append(row)
        print(f"{name:<10} load {cold:8.0f} ms   median {row['warm']['median_ms']:8.1f} ms   "
              f"IQR {row['warm']['iqr_ms'][0]:.1f}–{row['warm']['iqr_ms'][1]:.1f}")

    if not args.only or "auto" in args.only:
        row = {"engine": "auto", "input": "640×480 scene, all five probes (models already loaded)",
               "warm": timed(lambda: run_probes(photo, loaders, labels), max(3, args.repeats // 2))}
        rows.append(row)
        print(f"{'auto':<10} {'':19}   median {row['warm']['median_ms']:8.1f} ms")

    import torch

    out = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version(), "torch": torch.__version__,
                    "torch_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available()},
        "method": "cold load = first load in a fresh process (from disk cache); warm = median and IQR "
                  "of repeated runs after one warm-up; CPU only; synthetic inputs",
        "rows": rows,
    }
    config.BENCHMARK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.BENCHMARK_OUTPUT_DIR / "latency.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
