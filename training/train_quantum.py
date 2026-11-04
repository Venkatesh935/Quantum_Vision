"""Hybrid CNN–quantum classifier vs classical baselines, with ablations and multiple seeds.

Every model trains on the same cached ResNet18 features, the same train/val/test
split and the same seeds. Only the head differs.

Usage (from the project root, venv active):
    python training/train_quantum.py --download            # first run: CIFAR-10 + features
    python training/train_quantum.py                       # main comparison + ablations, seeds 0 1 2
    python training/train_quantum.py --experiments main    # just the main comparison
    python training/train_quantum.py --quick               # 2 epochs, 1 seed: smoke test
    python training/train_quantum.py --resume              # continue after an interruption

Each finished run is appended to outputs/quantum/runs_partial.csv straight away,
so a crash, sleep or flat battery loses at most the run in progress. With
--resume, finished runs are reused; the first-seed main runs are always retrained
because the checkpoint and the detailed plots need their models.

Writes:
    models/quantum_hybrid.pt          hybrid checkpoint used by the app (first seed, not cherry-picked)
    outputs/quantum/runs.csv          one row per (model, seed)
    outputs/quantum/summary.json      mean ± std per model, plus details the app's Evaluation tab shows
    outputs/quantum/environment.txt   pip freeze
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

import config  # noqa: E402
from src.calibration import calibration_report, fit_temperature  # noqa: E402
from src.classical_model import ClassicalMatchedHead, LinearProbe, NoMiddleHead, parameter_count  # noqa: E402
from src.quantum_model import (  # noqa: E402
    ENCODINGS,
    ENTANGLERS,
    HybridQuantumHead,
    extract_features,
    load_backbone,
    quantum_parameter_count,
    weight_shape,
)
from training.datasets import cifar4_features, load_cifar_other, synthetic_ood  # noqa: E402
from training.metrics import classification_metrics  # noqa: E402

log = logging.getLogger("train_quantum")
D = config.QUANTUM_DEFAULT


# ====================================================================== experiment specs


def spec(kind: str, group: str, **over) -> dict:
    s = {"kind": kind, "group": group, **D, **over}
    if kind == "hybrid":
        s["name"] = f"hybrid q{s['n_qubits']} L{s['n_layers']} {s['encoding']} {s['entangler']}"
    elif kind == "classical_matched":
        s["name"] = f"classical matched q{s['n_qubits']}"
    elif kind == "no_middle":
        s["name"] = f"no middle layer q{s['n_qubits']}"
    else:
        s["name"] = "linear probe"
    return s


def experiment_specs(groups: list[str]) -> list[dict]:
    out = []
    if "main" in groups:
        out += [spec("hybrid", "main"), spec("classical_matched", "main"), spec("no_middle", "main"),
                spec("linear_probe", "main")]
    if "ablations" in groups:
        for q in (2, 6, 8):
            out += [spec("hybrid", "qubits", n_qubits=q), spec("classical_matched", "qubits", n_qubits=q)]
        out += [spec("hybrid", "layers", n_layers=n) for n in (1, 3)]
        out += [spec("hybrid", "encoding", encoding=e) for e in ENCODINGS if e != D["encoding"]]
        out += [spec("hybrid", "entangler", entangler=e) for e in ENTANGLERS if e != D["entangler"]]
    return out


def build(s: dict, num_classes: int) -> torch.nn.Module:
    if s["kind"] == "hybrid":
        return HybridQuantumHead(num_classes, s["n_qubits"], s["n_layers"], s["encoding"], s["entangler"])
    if s["kind"] == "classical_matched":
        target = int(np.prod(weight_shape(s["entangler"], s["n_qubits"], s["n_layers"])))
        return ClassicalMatchedHead(num_classes, s["n_qubits"], target)
    if s["kind"] == "no_middle":
        return NoMiddleHead(num_classes, s["n_qubits"])
    return LinearProbe(num_classes)


def middle_params(model: torch.nn.Module) -> int:
    if isinstance(model, HybridQuantumHead):
        return quantum_parameter_count(model)
    if isinstance(model, ClassicalMatchedHead):
        return model.middle_parameter_count()
    return 0


# ====================================================================== training


@torch.no_grad()
def logits_of(model, x: torch.Tensor, batch: int = 512) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i : i + batch]) for i in range(0, len(x), batch)])


def train_one(s: dict, seed: int, data: dict, args) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(s, len(config.QUANTUM_CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = DataLoader(
        TensorDataset(data["train_x"], data["train_y"]),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(loader))
    history, best, best_state = [], -1.0, None
    train_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, correct = time.perf_counter(), 0.0, 0
        for x, y in loader:
            opt.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
        epoch_s = time.perf_counter() - t0
        v = logits_of(model, data["val_x"])
        val_acc = (v.argmax(1) == data["val_y"]).float().mean().item()
        n = len(data["train_y"])
        history.append({"epoch": epoch, "train_loss": loss_sum / n, "train_acc": correct / n,
                        "val_loss": F.cross_entropy(v, data["val_y"]).item(), "val_acc": val_acc,
                        "epoch_seconds": epoch_s})
        if val_acc > best:
            best, best_state = val_acc, {k: t.clone() for k, t in model.state_dict().items()}
    train_s = time.perf_counter() - train_start
    model.load_state_dict(best_state)

    v_logits = logits_of(model, data["val_x"])
    temperature = fit_temperature(v_logits, data["val_y"])
    t_logits = logits_of(model, data["test_x"])
    m = classification_metrics(data["test_y"].numpy(), t_logits.argmax(1).numpy(), list(config.QUANTUM_CLASSES))
    cal = calibration_report(t_logits, data["test_y"], temperature)

    model.eval()
    one = data["test_x"][:1]
    with torch.no_grad():
        for _ in range(5):
            model(one)
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            model(one)
            times.append((time.perf_counter() - t0) * 1000)

    row = {
        "group": s["group"], "model": s["name"], "kind": s["kind"], "n_qubits": s["n_qubits"],
        "n_layers": s["n_layers"], "encoding": s["encoding"], "entangler": s["entangler"], "seed": seed,
        "params_total": parameter_count(model), "params_middle": middle_params(model),
        "best_epoch": max(history, key=lambda h: h["val_acc"])["epoch"], "val_acc": best,
        "test_acc": m["accuracy"], "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
        "macro_f1": m["macro_f1"], "ece_uncalibrated": cal["uncalibrated"]["ece"],
        "ece_calibrated": cal["calibrated"]["ece"], "temperature": temperature,
        "epoch_seconds": float(np.mean([h["epoch_seconds"] for h in history])), "train_seconds": train_s,
        "head_ms_per_image": float(np.median(times)),
    }
    log.info("%-40s seed %d | test acc %.4f F1 %.4f | ECE %.4f->%.4f | %.1f s/epoch",
             s["name"], seed, m["accuracy"], m["macro_f1"], row["ece_uncalibrated"], row["ece_calibrated"],
             row["epoch_seconds"])
    return {"row": row, "model": model, "history": history, "confusion": m["confusion_matrix"],
            "per_class": m["per_class"], "calibration": cal, "temperature": temperature}


_INT_FIELDS = {"n_qubits", "n_layers", "seed", "params_total", "params_middle", "best_epoch"}
_STR_FIELDS = {"group", "model", "kind", "encoding", "entangler"}


def append_partial(path: Path, row: dict, epochs: int) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[*row, "epochs"])
        if new:
            w.writeheader()
        w.writerow({**row, "epochs": epochs})


def load_partial(path: Path, epochs: int) -> dict:
    """{(model, seed): row} for runs finished with the same number of epochs."""
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            if int(raw.pop("epochs")) != epochs:
                continue
            row = {k: v if k in _STR_FIELDS else int(v) if k in _INT_FIELDS else float(v) for k, v in raw.items()}
            out[(row["model"], row["seed"])] = row
    return out


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for name in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == name]
        entry = {k: rs[0][k] for k in ("group", "model", "kind", "n_qubits", "n_layers", "encoding", "entangler",
                                       "params_total", "params_middle")}
        entry["seeds"] = [r["seed"] for r in rs]
        for k in ("test_acc", "macro_precision", "macro_recall", "macro_f1", "ece_calibrated", "epoch_seconds",
                  "head_ms_per_image"):
            vals = [r[k] for r in rs]
            entry[k] = {"mean": statistics.mean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else 0.0}
        out.append(entry)
    return out


# ====================================================================== main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--experiments", nargs="+", default=["main", "ablations"], choices=["main", "ablations"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(config.QUANTUM_SEEDS))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 epochs, first seed, main only")
    ap.add_argument("--resume", action="store_true", help="reuse finished runs from runs_partial.csv")
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.seeds, args.experiments = 2, args.seeds[:1], ["main"]

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    out_dir = config.QUANTUM_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    feats = cifar4_features(args.download, log=log.info)
    mean = feats["train_x"].mean(0)
    std = feats["train_x"].std(0).clamp_min(1e-6)
    data = {f"{k}_x": (feats[f"{k}_x"] - mean) / std for k in ("train", "val", "test")}
    data |= {f"{k}_y": feats[f"{k}_y"] for k in ("train", "val", "test")}
    log.info("Features: %d train / %d val / %d test, backbone %.1f ms per image during extraction",
             len(data["train_y"]), len(data["val_y"]), len(data["test_y"]), feats["seconds_per_image"] * 1000)

    specs = experiment_specs(args.experiments)
    partial = out_dir / "runs_partial.csv"
    done = load_partial(partial, args.epochs) if args.resume else {}
    if not args.resume:
        partial.unlink(missing_ok=True)
    rows, details = [], {}
    for s in specs:
        for seed in args.seeds:
            needs_model = seed == args.seeds[0] and s["group"] == "main"
            if (s["name"], seed) in done and not needs_model:
                rows.append(done[(s["name"], seed)])
                log.info("%-40s seed %d | reused from %s", s["name"], seed, partial.name)
                continue
            res = train_one(s, seed, data, args)
            rows.append(res["row"])
            append_partial(partial, res["row"], args.epochs)
            if needs_model:
                details[s["name"]] = res

    # ------------------------------------------------------------ app checkpoint: main hybrid, first seed
    main_name = spec("hybrid", "main")["name"]
    hybrid = details[main_name]
    model, temperature = hybrid["model"], hybrid["temperature"]
    raw_feats = {k: feats[f"{k}_x"] for k in ("train", "val")}
    centroids = torch.stack([raw_feats["train"][feats["train_y"] == c].mean(0) for c in range(len(config.QUANTUM_CLASSES))])

    def score(raw: torch.Tensor):
        probs = F.softmax(logits_of(model, (raw - mean) / std) / temperature, dim=1)
        conf, pred = probs.max(1)
        dist = 1 - (F.normalize(raw, dim=1) * F.normalize(centroids[pred], dim=1)).sum(1)
        return conf, pred, dist

    v_conf, _, v_dist = score(raw_feats["val"])
    conf_thr = float(torch.quantile(v_conf, 1 - config.QUANTUM_TARGET_VAL_ACCEPT))
    dist_thr = float(torch.quantile(v_dist, config.QUANTUM_TARGET_VAL_ACCEPT))
    t_conf, t_pred, t_dist = score(feats["test_x"])
    accepted = (t_conf >= conf_thr) & (t_dist <= dist_thr)
    correct = t_pred == feats["test_y"]

    backbone = load_backbone()
    others, other_names = load_cifar_other(per_class=200)
    o_conf, _, o_dist = score(extract_features(backbone, others))
    s_conf, _, s_dist = score(extract_features(backbone, synthetic_ood(300, 64)))
    rejection = {
        "confidence_threshold": conf_thr, "distance_threshold": dist_thr,
        "target_val_accept_per_signal": config.QUANTUM_TARGET_VAL_ACCEPT,
        "test_coverage": float(accepted.float().mean()),
        "test_accuracy_on_accepted": float(correct[accepted].float().mean()),
        "test_accuracy_all": float(correct.float().mean()),
        "other_cifar_classes": {"classes": other_names, "n": int(len(others)),
                                "accepted_rate": float(((o_conf >= conf_thr) & (o_dist <= dist_thr)).float().mean())},
        "synthetic": {"n": 300, "accepted_rate": float(((s_conf >= conf_thr) & (s_dist <= dist_thr)).float().mean())},
    }
    log.info("Hybrid rejection: coverage %.3f, acc on accepted %.4f | other CIFAR classes accepted %.3f | synthetic %.3f",
             rejection["test_coverage"], rejection["test_accuracy_on_accepted"],
             rejection["other_cifar_classes"]["accepted_rate"], rejection["synthetic"]["accepted_rate"])

    single = torch.as_tensor(others[:1])
    with torch.inference_mode():
        backbone(torch.zeros(1, 3, config.QUANTUM_INPUT_SIZE, config.QUANTUM_INPUT_SIZE))
        bb_times = []
        for _ in range(10):
            t0 = time.perf_counter()
            extract_features(backbone, single)
            bb_times.append((time.perf_counter() - t0) * 1000)

    versions = {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__)}
    try:
        import pennylane as qml

        versions["pennylane"] = str(qml.__version__)
    except ImportError:
        pass
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    checkpoint = {
        "state_dict": model.state_dict(),
        "class_names": list(config.QUANTUM_CLASSES),
        "config": {**{k: spec("hybrid", "main")[k] for k in ("n_qubits", "n_layers", "encoding", "entangler")},
                   "backbone": config.QUANTUM_BACKBONE, "input_size": config.QUANTUM_INPUT_SIZE,
                   "feature_mean": mean, "feature_std": std, "angle_scaling": "tanh(x)·π",
                   "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size},
        "temperature": temperature,
        "centroids": centroids,
        "ood": {"confidence_threshold": conf_thr, "distance_threshold": dist_thr},
        "dataset": {"name": config.QUANTUM_DATASET, "split_seed": config.QUANTUM_SPLIT_SEED,
                    "source_repo": config.CIFAR_SOURCE["repo"], "source_revision": config.CIFAR_SOURCE["revision"],
                    "train_indices": feats["train_idx"], "val_indices": feats["val_idx"],
                    "test_indices": feats["test_idx"]},
        "seed": args.seeds[0],
        "versions": versions,
        "created": created,
        "metrics": {k: hybrid["row"][k] for k in ("test_acc", "macro_f1", "ece_calibrated")},
    }
    torch.save(checkpoint, config.QUANTUM_CHECKPOINT)

    # ------------------------------------------------------------ outputs
    with open(out_dir / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by_seed = {(r["model"], r["seed"]): r for r in rows}
    cm_name = spec("classical_matched", "main")["name"]
    paired = [by_seed[(main_name, s)]["test_acc"] - by_seed[(cm_name, s)]["test_acc"]
              for s in args.seeds if (cm_name, s) in by_seed]
    summary = {
        "task": "hybrid_quantum_cifar4",
        "created": created,
        "dataset": {"name": config.QUANTUM_DATASET, "classes": list(config.QUANTUM_CLASSES),
                    "n_train": len(data["train_y"]), "n_val": len(data["val_y"]), "n_test": len(data["test_y"]),
                    "split_seed": config.QUANTUM_SPLIT_SEED,
                    "source": {k: v for k, v in config.CIFAR_SOURCE.items() if k in ("repo", "revision", "note")}},
        "backbone": {"name": config.QUANTUM_BACKBONE, "input_size": config.QUANTUM_INPUT_SIZE,
                     "ms_per_image_single": float(np.median(bb_times)),
                     "ms_per_image_batched_extraction": feats["seconds_per_image"] * 1000},
        "training": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr, "optimizer": "Adam + cosine",
                     "seeds": args.seeds, "model_selection": "best validation accuracy epoch",
                     "simulator": "PennyLane default.qubit, diff_method=backprop (exact, CPU)"},
        "models": summarise(rows),
        "paired_difference_hybrid_minus_classical": {
            "n_seeds": len(paired), "mean": statistics.mean(paired) if paired else None,
            "std": statistics.stdev(paired) if len(paired) > 1 else None, "per_seed": paired},
        "main_seed_details": {
            name: {"confusion_matrix": d["confusion"], "per_class": d["per_class"],
                   "calibration": {k: d["calibration"][k] for k in ("temperature", "uncalibrated", "calibrated")},
                   "history": d["history"]}
            for name, d in details.items()},
        "hybrid_rejection": rejection,
        "checkpoint": {"path": str(config.QUANTUM_CHECKPOINT.relative_to(config.ROOT_DIR)), "seed": args.seeds[0],
                       "note": "first seed, chosen before seeing results (not the best seed)"},
        "versions": versions,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (out_dir / "environment.txt").write_text(freeze, encoding="utf-8")
    log.info("Saved %s and %s/", config.QUANTUM_CHECKPOINT, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
