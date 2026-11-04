"""Dataset loading for training scripts.

GTSRB comes from the pinned Hugging Face mirror in config.GTSRB_SOURCE. Images
are decoded once, resized with the same PIL bilinear resize the app uses, and
cached as .npz next to the parquet files.

Validation split: GTSRB's training images come in *tracks* (consecutive frames
of one physical sign). A random split puts near-identical frames in both train
and val and inflates val accuracy. The mirror drops filenames (and so track
IDs), but keeps file order, so we hold out contiguous blocks of images per class.
``consecutive_similarity`` measures how well that order matches tracks.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import config


class DatasetError(RuntimeError):
    pass


# ====================================================================== GTSRB


def gtsrb_parquet(split: str) -> Path:
    return config.GTSRB_DIR / config.GTSRB_SOURCE["files"][split]


def download_gtsrb() -> None:
    from huggingface_hub import hf_hub_download

    for split, rel in config.GTSRB_SOURCE["files"].items():
        if not gtsrb_parquet(split).exists():
            print(f"Downloading GTSRB {split} split from {config.GTSRB_SOURCE['repo']} …")
            hf_hub_download(
                config.GTSRB_SOURCE["repo"],
                rel,
                repo_type="dataset",
                revision=config.GTSRB_SOURCE["revision"],
                local_dir=str(config.GTSRB_DIR),
            )


def load_gtsrb(split: str, size: int = config.GTSRB_IMAGE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Returns (uint8 images N×size×size×3, int64 labels N), in file order."""
    cache = config.GTSRB_DIR / f"cache_{split}_{size}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return z["images"], z["labels"]

    import pandas as pd

    path = gtsrb_parquet(split)
    if not path.exists():
        raise DatasetError(f"{path} not found. Run: python training/train_gtsrb.py --download")
    df = pd.read_parquet(path)
    expected = config.GTSRB_SOURCE["expected_counts"][split]
    if len(df) != expected:
        raise DatasetError(f"GTSRB {split}: expected {expected} images, found {len(df)}.")

    images = np.empty((len(df), size, size, 3), dtype=np.uint8)
    for i, cell in enumerate(df["image"]):
        img = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        images[i] = np.asarray(img.resize((size, size), Image.BILINEAR))
    labels = df["label"].to_numpy(dtype=np.int64)
    if sorted(set(labels.tolist())) != list(range(43)):
        raise DatasetError(f"GTSRB {split}: expected labels 0..42, found {sorted(set(labels.tolist()))[:5]}…")
    np.savez(cache, images=images, labels=labels)
    return images, labels


def block_split(
    labels: np.ndarray, val_fraction: float, block: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per class, shuffle contiguous blocks of indices and hold out ~val_fraction of them."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        blocks = [idx[i : i + block] for i in range(0, len(idx), block)]
        order = rng.permutation(len(blocks))
        n_val = max(1, round(len(blocks) * val_fraction))
        for rank, b in enumerate(order):
            (val_idx if rank < n_val else train_idx).append(blocks[b])
    return np.sort(np.concatenate(train_idx)), np.sort(np.concatenate(val_idx))


def consecutive_similarity(images: np.ndarray, labels: np.ndarray, n: int = 4000) -> dict:
    """Mean absolute pixel difference between neighbouring images vs random same-class pairs.

    If file order follows tracks, neighbours are far more similar than random
    pairs, and the block split above mostly keeps tracks together.
    """
    rng = np.random.default_rng(0)
    small = images[:, ::4, ::4].astype(np.float32)
    i = rng.integers(0, len(images) - 1, n)
    same = labels[i] == labels[i + 1]
    i = i[same]
    neighbour = np.abs(small[i] - small[i + 1]).mean(axis=(1, 2, 3))
    j = np.array([rng.choice(np.flatnonzero(labels == labels[k])) for k in i[:1000]])
    random_pair = np.abs(small[i[:1000]] - small[j]).mean(axis=(1, 2, 3))
    return {
        "neighbour_mean_abs_diff": float(neighbour.mean()),
        "random_same_class_mean_abs_diff": float(random_pair.mean()),
        "ratio": float(neighbour.mean() / random_pair.mean()),
    }


def channel_stats(images: np.ndarray) -> tuple[list[float], list[float]]:
    x = images.reshape(-1, 3).astype(np.float64) / 255.0
    return x.mean(axis=0).round(4).tolist(), x.std(axis=0).round(4).tolist()


class ArrayDataset(Dataset):
    """uint8 HWC arrays -> normalised float CHW tensors, with optional augmentation."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, mean, std, augment: bool = False):
        self.images = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()  # N,3,H,W uint8
        self.labels = torch.from_numpy(labels)
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.augment = None
        if augment:
            from torchvision.transforms import v2

            # No flips: many signs are direction-specific (keep left/right, turn left/right, curves).
            self.augment = v2.Compose(
                [
                    v2.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                    v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
                ]
            )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        x = self.images[i]
        if self.augment is not None:
            x = self.augment(x)
        x = x.float() / 255.0
        return (x - self.mean) / self.std, self.labels[i]


# ====================================================================== CIFAR-10 4-class subset (quantum task)


def load_cifar10(split: str, download: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(uint8 images N×32×32×3, labels) in file order, from the pinned copy in config.CIFAR_SOURCE."""
    src = config.CIFAR_SOURCE
    cache = config.CIFAR_DIR / f"cache_{split}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return z["images"], z["labels"]
    path = config.CIFAR_DIR / src["files"][split]
    if not path.exists():
        if not download:
            raise DatasetError(f"{path} not found. Run with --download.")
        from huggingface_hub import hf_hub_download

        print(f"Downloading CIFAR-10 {split} split from {src['repo']} …")
        hf_hub_download(src["repo"], src["files"][split], repo_type="dataset", revision=src["revision"],
                        local_dir=str(config.CIFAR_DIR))

    import pandas as pd

    df = pd.read_parquet(path)
    if len(df) != src["expected_counts"][split]:
        raise DatasetError(f"CIFAR-10 {split}: expected {src['expected_counts'][split]} images, found {len(df)}.")
    images = np.stack([np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB")) for cell in df["img"]])
    labels = df["label"].to_numpy(dtype=np.int64)
    counts = np.bincount(labels, minlength=10)
    if images.shape[1:] != (32, 32, 3) or len(set(counts.tolist())) != 1:
        raise DatasetError(f"CIFAR-10 {split}: unexpected shape {images.shape} or unbalanced classes {counts.tolist()}.")
    np.savez(cache, images=images, labels=labels)
    return images, labels


def load_cifar4(download: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """{"train"|"val"|"test": (uint8 images N×32×32×3, labels 0..3, row indices in the source split)}.

    Train/val are disjoint, stratified draws from the official training split using
    QUANTUM_SPLIT_SEED; test is every official test image of the chosen classes.
    """
    classes = list(config.CIFAR_SOURCE["classes"])
    out = {}
    for official_train in (True, False):
        data, targets = load_cifar10("train" if official_train else "test", download)
        wanted = [classes.index(c) for c in config.QUANTUM_CLASSES]
        if official_train:
            rng = np.random.default_rng(config.QUANTUM_SPLIT_SEED)
            tr, va = [], []
            for c in wanted:
                idx = rng.permutation(np.flatnonzero(targets == c))
                tr.append(idx[: config.QUANTUM_TRAIN_PER_CLASS])
                va.append(idx[config.QUANTUM_TRAIN_PER_CLASS : config.QUANTUM_TRAIN_PER_CLASS + config.QUANTUM_VAL_PER_CLASS])
            parts = {"train": np.sort(np.concatenate(tr)), "val": np.sort(np.concatenate(va))}
        else:
            parts = {"test": np.flatnonzero(np.isin(targets, wanted))}
        remap = {c: i for i, c in enumerate(wanted)}
        for name, idx in parts.items():
            out[name] = (data[idx], np.array([remap[t] for t in targets[idx]], dtype=np.int64), idx)
    return out


def load_cifar_other(per_class: int, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    """Official test images from the CIFAR-10 classes *not* in the quantum task (near out-of-scope)."""
    data, targets = load_cifar10("test")
    classes = list(config.CIFAR_SOURCE["classes"])
    rng = np.random.default_rng(seed)
    others = [c for c in classes if c not in config.QUANTUM_CLASSES]
    idx = np.concatenate([rng.choice(np.flatnonzero(targets == classes.index(c)), per_class, replace=False) for c in others])
    return data[idx], others


def cifar4_features(download: bool = False, log=print) -> dict:
    """Cached frozen-ResNet18 features for the CIFAR-4 splits.

    Returns {"<split>_x": float (N,512), "<split>_y", "<split>_idx", "seconds_per_image"}.
    The cache key covers the split settings, so changing them re-extracts.
    """
    import time

    import torch

    from src.quantum_model import extract_features, load_backbone

    key = (
        f"cifar4_resnet18_{config.QUANTUM_INPUT_SIZE}_s{config.QUANTUM_SPLIT_SEED}"
        f"_tr{config.QUANTUM_TRAIN_PER_CLASS}_va{config.QUANTUM_VAL_PER_CLASS}"
    )
    path = config.FEATURE_CACHE_DIR / f"{key}.pt"
    if path.exists():
        log(f"Using cached features {path.name}")
        return torch.load(path, map_location="cpu", weights_only=True)

    splits = load_cifar4(download)
    backbone = load_backbone()
    out: dict = {}
    start, total = time.perf_counter(), 0
    for name, (x, y, idx) in splits.items():
        log(f"Extracting ResNet18 features: {name} ({len(y)} images at {config.QUANTUM_INPUT_SIZE}px)…")
        out[f"{name}_x"] = extract_features(backbone, x, size=config.QUANTUM_INPUT_SIZE)
        out[f"{name}_y"] = torch.from_numpy(y)
        out[f"{name}_idx"] = torch.from_numpy(idx)
        total += len(y)
    out["seconds_per_image"] = (time.perf_counter() - start) / total
    config.FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    log(f"Saved {path.name} ({out['seconds_per_image'] * 1000:.1f} ms per image)")
    return out


# ====================================================================== out-of-distribution sets


def synthetic_ood(n: int, size: int, seed: int = 0) -> np.ndarray:
    """Non-sign images: noise, solid colours, gradients, stripes, checkerboards."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, size, size, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size] / size
    for k in range(n):
        kind = k % 5
        if kind == 0:
            img = rng.integers(0, 256, (size, size, 3))
        elif kind == 1:
            img = np.broadcast_to(rng.integers(0, 256, 3), (size, size, 3))
        elif kind == 2:
            a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
            t = (xx * rng.random() + yy * rng.random())[..., None]
            img = a + (b - a) * (t / max(t.max(), 1e-6))
        elif kind == 3:
            period = rng.integers(3, 12)
            img = np.where(((xx * size) // period % 2)[..., None] == 0, rng.integers(0, 256, 3), rng.integers(0, 256, 3))
        else:
            period = rng.integers(4, 12)
            mask = (((xx * size) // period + (yy * size) // period) % 2)[..., None] == 0
            img = np.where(mask, rng.integers(0, 256, 3), rng.integers(0, 256, 3))
        out[k] = np.clip(img, 0, 255).astype(np.uint8)
    return out


def folder_ood(folder: Path, size: int, crops_per_image: int = 20, seed: int = 0) -> np.ndarray:
    """Random square crops (10-60% of the short side) from every image in ``folder``."""
    rng = np.random.default_rng(seed)
    crops = []
    for path in sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")):
        img = Image.open(path).convert("RGB")
        short = min(img.size)
        for _ in range(crops_per_image):
            side = int(short * rng.uniform(0.1, 0.6))
            x = rng.integers(0, img.width - side + 1)
            y = rng.integers(0, img.height - side + 1)
            crop = img.crop((x, y, x + side, y + side)).resize((size, size), Image.BILINEAR)
            crops.append(np.asarray(crop))
    if not crops:
        raise DatasetError(f"No images found in {folder}")
    return np.stack(crops)
