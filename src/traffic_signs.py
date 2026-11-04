"""GTSRB traffic-sign classifier: model, preprocessing and out-of-distribution check.

GTSRB images are tight crops of a single sign. A full street photo is out of
distribution: crop the sign first (the app offers a manual crop).

Rejection ("unsupported") uses two signals, both thresholded on validation data:
1. calibrated max-softmax confidence (temperature-scaled), and
2. cosine distance between the image's penultimate features and the training
   centroid of the predicted class.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import config
from src.results import BaseResult, LabelScore

# ====================================================================== model


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class TrafficSignNet(nn.Module):
    """Three conv blocks (48→24→12→6) and a 256-d embedding. About 1.5 M parameters."""

    FEATURE_DIM = 256

    def __init__(self, num_classes: int = 43, image_size: int = config.GTSRB_IMAGE_SIZE, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(_block(3, 32), _block(32, 64), _block(64, 128))
        flat = 128 * (image_size // 8) ** 2
        self.embed = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(flat, self.FEATURE_DIM), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.FEATURE_DIM, num_classes))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(self.features(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_class_names() -> list[str]:
    return json.loads(config.GTSRB_CLASSES_FILE.read_text(encoding="utf-8"))


# ====================================================================== preprocessing


def to_tensor(images: list[Image.Image] | Image.Image, mean, std, size: int = config.GTSRB_IMAGE_SIZE) -> torch.Tensor:
    """PIL image(s) -> normalised float tensor (N, 3, size, size). Same path as training."""
    if isinstance(images, Image.Image):
        images = [images]
    arr = np.stack([np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR)) for im in images])
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    return (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)


def cosine_distance_to_centroid(features: torch.Tensor, centroids: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
    f = F.normalize(features, dim=1)
    c = F.normalize(centroids[classes], dim=1)
    return 1.0 - (f * c).sum(dim=1)


# ====================================================================== inference


@dataclass
class TrafficSignResult(BaseResult):
    top_k: list[LabelScore] = field(default_factory=list)  # score = calibrated probability; cosine unused (0)
    accepted: bool = False
    reasons: list[str] = field(default_factory=list)
    confidence: float = 0.0  # calibrated max-softmax
    centroid_distance: float = 0.0
    confidence_threshold: float = 0.0
    distance_threshold: float = 0.0
    temperature: float = 1.0

    @property
    def top(self) -> LabelScore | None:
        return self.top_k[0] if self.top_k else None


class TrafficSignClassifier:
    """Loads a checkpoint written by training/train_gtsrb.py (weights_only=True)."""

    def __init__(self, checkpoint: dict):
        cfg = checkpoint["config"]
        self.class_names: list[str] = checkpoint["class_names"]
        self.mean, self.std = cfg["mean"], cfg["std"]
        self.size = cfg["image_size"]
        self.model = TrafficSignNet(len(self.class_names), self.size, cfg.get("dropout", 0.3))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.temperature = float(checkpoint["temperature"])
        self.centroids: torch.Tensor = checkpoint["centroids"]
        self.conf_threshold = float(checkpoint["ood"]["confidence_threshold"])
        self.dist_threshold = float(checkpoint["ood"]["distance_threshold"])
        self.metrics = checkpoint.get("metrics", {})
        self.meta = {k: checkpoint.get(k) for k in ("dataset", "seed", "versions", "created")}

    @classmethod
    def from_file(cls, path=config.GTSRB_CHECKPOINT) -> "TrafficSignClassifier":
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    @torch.inference_mode()
    def predict_batch(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (calibrated probabilities, predicted class, centroid distance)."""
        feats = self.model.forward_features(x)
        probs = F.softmax(self.model.head(feats) / self.temperature, dim=1)
        pred = probs.argmax(dim=1)
        return probs, pred, cosine_distance_to_centroid(feats, self.centroids, pred)

    def classify(self, image: Image.Image, top_k: int = 3) -> TrafficSignResult:
        start = time.perf_counter()
        probs, pred, dist = self.predict_batch(to_tensor(image, self.mean, self.std, self.size))
        p = probs[0]
        values, idx = p.topk(top_k)
        conf, distance = float(values[0]), float(dist[0])

        reasons = []
        if conf < self.conf_threshold:
            reasons.append(
                f"Calibrated confidence {conf:.2f} is below the rejection threshold {self.conf_threshold:.2f}."
            )
        if distance > self.dist_threshold:
            reasons.append(
                f"Features are far from typical '{self.class_names[int(pred[0])]}' training images "
                f"(distance {distance:.3f} > {self.dist_threshold:.3f})."
            )
        accepted = not reasons
        notes = []
        if not accepted:
            notes.append(
                "Treated as unsupported: this does not look like one of the 43 GTSRB sign classes "
                "(or it is not a tight crop of a single sign)."
            )
        return TrafficSignResult(
            model_name="GTSRB CNN",
            task="traffic_sign",
            latency_ms=(time.perf_counter() - start) * 1000,
            warnings=notes,
            top_k=[LabelScore(self.class_names[int(i)], float(v), 0.0) for v, i in zip(values, idx)],
            accepted=accepted,
            reasons=reasons,
            confidence=conf,
            centroid_distance=distance,
            confidence_threshold=self.conf_threshold,
            distance_threshold=self.dist_threshold,
            temperature=self.temperature,
        )
