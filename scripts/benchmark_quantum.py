"""Measure how the cost of the simulated quantum layer grows with the number of qubits.

Usage (from the project root, venv active; plug in the charger and close other apps):
    python scripts/benchmark_quantum.py
    python scripts/benchmark_quantum.py --qubits 2 4 6 8 10 --repeats 30

For each qubit count it times (a) a training step (forward + backward, batch 64)
and (b) single-image inference, for the hybrid head and its parameter-matched
classical twin. Reports median and interquartile range of short repeated runs,
which stay meaningful even if the machine briefly slows down. Writes
outputs/quantum/benchmark.json, shown on the app's Evaluation tab.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import config  # noqa: E402
from src.classical_model import ClassicalMatchedHead  # noqa: E402
from src.quantum_model import HybridQuantumHead, weight_shape  # noqa: E402


def timed(fn, repeats: int, warmup: int = 3) -> dict:
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(repeats):
        s = time.perf_counter()
        fn()
        t.append((time.perf_counter() - s) * 1000)
    q1, med, q3 = np.percentile(t, [25, 50, 75])
    return {"median_ms": float(med), "iqr_ms": [float(q1), float(q3)], "repeats": repeats}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qubits", nargs="+", type=int, default=[2, 4, 6, 8, 10])
    ap.add_argument("--layers", type=int, default=config.QUANTUM_DEFAULT["n_layers"])
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()

    torch.manual_seed(0)
    batch, y = torch.randn(64, 512), torch.randint(0, 4, (64,))
    single = torch.randn(1, 512)
    rows = []
    for nq in args.qubits:
        target = int(np.prod(weight_shape("strong", nq, args.layers)))
        for kind, model in (("hybrid", HybridQuantumHead(4, nq, args.layers)),
                            ("classical_matched", ClassicalMatchedHead(4, nq, target))):
            def step(m=model):
                m.zero_grad()
                F.cross_entropy(m(batch), y).backward()

            def infer(m=model):
                with torch.no_grad():
                    m(single)

            row = {"kind": kind, "n_qubits": nq, "n_layers": args.layers, "state_vector_size": 2**nq,
                   "train_step_batch64": timed(step, args.repeats), "inference_single": timed(infer, args.repeats)}
            rows.append(row)
            print(f"{kind:<18} q{nq:<3} train step {row['train_step_batch64']['median_ms']:8.2f} ms   "
                  f"inference {row['inference_single']['median_ms']:7.3f} ms")

    out = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "torch_threads": torch.get_num_threads()},
        "method": "median and IQR of short repeated runs after warm-up; CPU only",
        "rows": rows,
    }
    config.QUANTUM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (config.QUANTUM_OUTPUT_DIR / "benchmark.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Saved {config.QUANTUM_OUTPUT_DIR / 'benchmark.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
