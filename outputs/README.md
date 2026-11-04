# outputs/

Every number the app's Evaluation tab shows is read from these files. They are regenerated, never
edited by hand.

| Folder | Made by | Main files |
|---|---|---|
| `gtsrb/` | `training/train_gtsrb.py` | `metrics.json`, `per_class.csv`, `history.csv`, `environment.txt` (pip freeze) |
| `quantum/` | `training/train_quantum.py`, `scripts/benchmark_quantum.py` | `summary.json`, `runs.csv`, `benchmark.json`, `environment.txt` |
| `benchmarks/` | `scripts/benchmark.py` | `latency.json` |
| `evaluation/` | `evaluate.py` | `detection.json`, `clip.json`, `ocr.json`, `routing.json`, `quality.json`, per-image `*_items.csv`, and `report.md` |
