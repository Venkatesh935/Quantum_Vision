"""Final evaluation: run the engines on real benchmark data and write the report.

Usage (from the project root, venv active; plug in the charger):
    python -m evaluation.coco                      # once: COCO val2017 (~1 GB, official host)
    python evaluate.py                             # every task, then the report (~1 hour on CPU)
    python evaluate.py --tasks ocr quality         # selected tasks
    python evaluate.py --tasks detection --limit 500   # quick check on a seeded subset
    python evaluate.py --report-only               # rebuild report.md from saved results

Writes outputs/evaluation/<task>.json (+ <task>_items.csv where a task keeps
per-image rows) and outputs/evaluation/report.md, which also summarises the
GTSRB, quantum and latency results saved by earlier phases.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone

import config
from evaluation.report import write_report
from evaluation.tasks import TASKS, run_task


def environment() -> dict:
    import importlib.metadata as md

    versions = {}
    for pkg in ("torch", "torchvision", "transformers", "easyocr", "pennylane", "pycocotools", "numpy", "pillow"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    import torch

    return {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
            "torch_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available(), **versions}


def save(name: str, result: dict) -> None:
    out_dir = config.EVALUATION_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    items = result.pop("items", None)
    if items:
        keys = sorted({k for row in items for k in row})
        with open(out_dir / f"{name}_items.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in items:
                w.writerow({k: (";".join(map(str, v)) if isinstance(v, list) else v) for k, v in row.items()})
        result["items_file"] = f"{name}_items.csv"
    result = {"task": name, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "environment": environment(), **result}
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (released automatically when it exits)."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def main() -> int:
    keep_awake()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--limit", type=int, help="COCO images per task (seeded subset); default: all (CLIP: 2000)")
    ap.add_argument("--routing-n", type=int, default=500, help="random COCO photos for the routing task")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    if not args.report_only:
        for name in args.tasks:
            t0 = time.perf_counter()
            print(f"== {name}", flush=True)
            try:
                result = run_task(name, args.limit, args.routing_n, lambda m: print(f"   {m}", flush=True))
            except FileNotFoundError as err:
                print(f"   skipped: {err}")
                continue
            save(name, result)
            print(f"   saved {config.EVALUATION_OUTPUT_DIR / (name + '.json')} ({time.perf_counter() - t0:.0f} s)", flush=True)
    path = write_report()
    print(f"Report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
