"""Train, calibrate and evaluate the GTSRB traffic-sign classifier.

Usage (from the project root, venv active):
    python training/train_gtsrb.py --download                 # fetch data (once) and train
    python training/train_gtsrb.py --epochs 12 --seed 42
    python training/train_gtsrb.py --ood-dir path/to/non_sign_photos

Writes:
    models/gtsrb_cnn.pt            checkpoint (load with torch.load(..., weights_only=True))
    outputs/gtsrb/metrics.json     everything the app's Evaluation tab shows
    outputs/gtsrb/per_class.csv    per-class precision / recall / F1
    outputs/gtsrb/history.csv      per-epoch loss, accuracy and time
    outputs/gtsrb/environment.txt  pip freeze of the training environment
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, WeightedRandomSampler  # noqa: E402

import config  # noqa: E402
from src.calibration import calibration_report, fit_temperature  # noqa: E402
from src.traffic_signs import (  # noqa: E402
    TrafficSignClassifier,
    TrafficSignNet,
    cosine_distance_to_centroid,
    count_parameters,
    load_class_names,
)
from training.datasets import (  # noqa: E402
    ArrayDataset,
    block_split,
    channel_stats,
    consecutive_similarity,
    download_gtsrb,
    folder_ood,
    load_gtsrb,
    synthetic_ood,
)
from training.metrics import classification_metrics, risk_coverage  # noqa: E402

log = logging.getLogger("train_gtsrb")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.inference_mode()
def collect(model: TrafficSignNet, loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(logits, features, labels) without augmentation."""
    model.eval()
    logits, feats, labels = [], [], []
    for x, y in loader:
        f = model.forward_features(x)
        feats.append(f)
        logits.append(model.head(f))
        labels.append(y)
    return torch.cat(logits), torch.cat(feats), torch.cat(labels)


def scores(logits, feats, centroids, temperature):
    probs = F.softmax(logits / temperature, dim=1)
    conf, pred = probs.max(dim=1)
    return conf, pred, cosine_distance_to_centroid(feats, centroids, pred)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true", help="download the dataset if missing")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--ood-dir", type=Path, help="folder of non-sign photos for an extra OOD check")
    ap.add_argument("--max-train", type=int, default=0, help="debug: cap training images")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    set_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    out_dir = config.GTSRB_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ data
    if args.download:
        download_gtsrb()
    t0 = time.perf_counter()
    train_all_x, train_all_y = load_gtsrb("train")
    test_x, test_y = load_gtsrb("test")
    log.info("Loaded GTSRB: %d train, %d test (%.0f s)", len(train_all_y), len(test_y), time.perf_counter() - t0)
    order = consecutive_similarity(train_all_x, train_all_y)
    log.info(
        "File-order check: neighbour diff %.1f vs random same-class %.1f (ratio %.2f; well below 1 = order follows tracks)",
        order["neighbour_mean_abs_diff"], order["random_same_class_mean_abs_diff"], order["ratio"],
    )

    tr_idx, va_idx = block_split(train_all_y, config.GTSRB_VAL_FRACTION, config.GTSRB_VAL_BLOCK, args.seed)
    if args.max_train:
        tr_idx = np.random.default_rng(args.seed).choice(tr_idx, min(args.max_train, len(tr_idx)), replace=False)
    train_x, train_y = train_all_x[tr_idx], train_all_y[tr_idx]
    val_x, val_y = train_all_x[va_idx], train_all_y[va_idx]
    mean, std = channel_stats(train_x)
    log.info("Split: %d train / %d val (blocks of %d), mean %s std %s", len(train_y), len(val_y), config.GTSRB_VAL_BLOCK, mean, std)

    counts = np.bincount(train_y, minlength=43)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(1.0 / counts[train_y], dtype=torch.double),
        num_samples=len(train_y),
        replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_loader = DataLoader(ArrayDataset(train_x, train_y, mean, std, augment=True), args.batch_size, sampler=sampler)
    plain = lambda x, y: DataLoader(ArrayDataset(x, y, mean, std), 512)  # noqa: E731
    train_eval_loader, val_loader, test_loader = plain(train_x, train_y), plain(val_x, val_y), plain(test_x, test_y)

    # ------------------------------------------------------------ train
    class_names = load_class_names()
    model = TrafficSignNet(len(class_names), config.GTSRB_IMAGE_SIZE)
    log.info("Model: TrafficSignNet, %s parameters", f"{count_parameters(model):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_loader))

    history, best_acc, best_state = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, loss_sum, correct, seen = time.perf_counter(), 0.0, 0, 0
        for x, y in train_loader:
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        epoch_s = time.perf_counter() - start
        v_logits, _, v_labels = collect(model, val_loader)
        val_acc = (v_logits.argmax(1) == v_labels).float().mean().item()
        val_loss = F.cross_entropy(v_logits, v_labels).item()
        history.append(
            {"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": correct / seen,
             "val_loss": val_loss, "val_acc": val_acc, "epoch_seconds": epoch_s}
        )
        log.info("epoch %2d/%d  train loss %.4f acc %.4f | val loss %.4f acc %.4f | %.0f s",
                 epoch, args.epochs, loss_sum / seen, correct / seen, val_loss, val_acc, epoch_s)
        if val_acc > best_acc:
            best_acc, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    best_epoch = max(history, key=lambda h: h["val_acc"])["epoch"]
    log.info("Best val acc %.4f at epoch %d", best_acc, best_epoch)

    # ------------------------------------------------------------ calibrate + OOD thresholds (validation only)
    _, tr_feats, tr_labels = collect(model, train_eval_loader)
    centroids = torch.stack([tr_feats[tr_labels == c].mean(0) for c in range(len(class_names))])
    v_logits, v_feats, v_labels = collect(model, val_loader)
    temperature = fit_temperature(v_logits, v_labels)
    v_conf, _, v_dist = scores(v_logits, v_feats, centroids, temperature)
    target = config.GTSRB_TARGET_VAL_ACCEPT
    conf_thr = float(torch.quantile(v_conf, 1 - target))
    dist_thr = float(torch.quantile(v_dist, target))
    log.info("Temperature %.3f | reject if confidence < %.3f or distance > %.4f", temperature, conf_thr, dist_thr)

    # ------------------------------------------------------------ test
    t_logits, t_feats, t_labels = collect(model, test_loader)
    t_conf, t_pred, t_dist = scores(t_logits, t_feats, centroids, temperature)
    y_true, y_pred = t_labels.numpy(), t_pred.numpy()
    cls = classification_metrics(y_true, y_pred, class_names)
    calib = calibration_report(t_logits, t_labels, temperature)
    accepted = ((t_conf >= conf_thr) & (t_dist <= dist_thr)).numpy()
    correct = (y_true == y_pred)
    val_accept = float(((v_conf >= conf_thr) & (v_dist <= dist_thr)).float().mean())
    rejection = {
        "confidence_threshold": conf_thr,
        "distance_threshold": dist_thr,
        "target_val_accept_per_signal": target,
        "val_accept_rate": val_accept,
        "test_coverage": float(accepted.mean()),
        "test_accuracy_on_accepted": float(correct[accepted].mean()),
        "test_accuracy_on_rejected": float(correct[~accepted].mean()) if (~accepted).any() else None,
        "test_accuracy_all": float(correct.mean()),
    }
    log.info("Test acc %.4f | macro F1 %.4f | ECE %.4f -> %.4f | coverage %.3f, acc on accepted %.4f",
             cls["accuracy"], cls["macro_f1"], calib["uncalibrated"]["ece"], calib["calibrated"]["ece"],
             rejection["test_coverage"], rejection["test_accuracy_on_accepted"])

    # ------------------------------------------------------------ out-of-distribution
    def accept_rate(images: np.ndarray) -> float:
        logits, feats, _ = collect(model, plain(images, np.zeros(len(images), dtype=np.int64)))
        conf, _, dist = scores(logits, feats, centroids, temperature)
        return float(((conf >= conf_thr) & (dist <= dist_thr)).float().mean())

    ood = {"synthetic": {"n": 1000, "description": "noise, solid colours, gradients, stripes, checkerboards",
                         "accepted_rate": accept_rate(synthetic_ood(1000, config.GTSRB_IMAGE_SIZE, args.seed))}}
    if args.ood_dir:
        crops = folder_ood(args.ood_dir, config.GTSRB_IMAGE_SIZE, seed=args.seed)
        ood["folder"] = {"n": int(len(crops)), "description": f"random crops from {args.ood_dir.name}/",
                         "accepted_rate": accept_rate(crops)}
    for k, v in ood.items():
        log.info("OOD %-9s n=%d  wrongly accepted %.3f", k, v["n"], v["accepted_rate"])

    # ------------------------------------------------------------ checkpoint
    # Plain strings: torch.__version__ is a TorchVersion object, which weights_only loading refuses.
    versions = {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__)}
    checkpoint = {
        "state_dict": model.state_dict(),
        "class_names": class_names,
        "config": {"image_size": config.GTSRB_IMAGE_SIZE, "mean": mean, "std": std, "dropout": 0.3,
                   "architecture": "TrafficSignNet", "epochs": args.epochs, "best_epoch": best_epoch,
                   "batch_size": args.batch_size, "lr": args.lr},
        "temperature": temperature,
        "centroids": centroids,
        "ood": {"confidence_threshold": conf_thr, "distance_threshold": dist_thr},
        "dataset": {**{k: v for k, v in config.GTSRB_SOURCE.items() if k != "files"},
                    "val_block": config.GTSRB_VAL_BLOCK, "val_fraction": config.GTSRB_VAL_FRACTION,
                    "val_indices": va_idx.tolist()},
        "seed": args.seed,
        "versions": versions,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": {"test_accuracy": cls["accuracy"], "test_macro_f1": cls["macro_f1"],
                    "ece_calibrated": calib["calibrated"]["ece"]},
    }
    torch.save(checkpoint, config.GTSRB_CHECKPOINT)

    # Inference latency through the same class the app uses (median of 50 single images).
    clf = TrafficSignClassifier.from_file(config.GTSRB_CHECKPOINT)
    from PIL import Image

    sample = Image.fromarray(test_x[0])
    clf.classify(sample)
    times = []
    for _ in range(50):
        s = time.perf_counter()
        clf.classify(sample)
        times.append((time.perf_counter() - s) * 1000)

    # ------------------------------------------------------------ outputs
    metrics = {
        "task": "gtsrb_traffic_signs",
        "created": checkpoint["created"],
        "dataset": checkpoint["dataset"] | {"val_indices": f"{len(va_idx)} indices (stored in checkpoint)",
                                             "n_train": int(len(train_y)), "n_val": int(len(val_y)),
                                             "n_test": int(len(test_y)), "file_order_check": order},
        "model": {"architecture": "TrafficSignNet", "parameters": count_parameters(model),
                  "image_size": config.GTSRB_IMAGE_SIZE},
        "training": {"epochs": args.epochs, "best_epoch": best_epoch, "best_val_accuracy": best_acc,
                     "seed": args.seed, "batch_size": args.batch_size, "lr": args.lr,
                     "mean_epoch_seconds": float(np.mean([h["epoch_seconds"] for h in history])),
                     "class_weighted_sampling": True, "augmentation": "affine ±10°, ±10% shift, 0.9-1.1 scale; colour jitter; no flips"},
        "test": {k: v for k, v in cls.items()},
        "calibration_test": calib,
        "rejection": rejection,
        "risk_coverage_test": risk_coverage(t_conf.numpy(), correct),
        "ood": ood,
        "inference_ms_median": float(np.median(times)),
        "versions": versions,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    with open(out_dir / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cls["per_class"][0]))
        w.writeheader()
        w.writerows(cls["per_class"])
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (out_dir / "environment.txt").write_text(freeze, encoding="utf-8")
    log.info("Saved %s and %s/", config.GTSRB_CHECKPOINT, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
