"""Inference for the trained hybrid quantum classifier (checkpoint from training/train_quantum.py)."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import config
from src.quantum_model import HybridQuantumHead, extract_features, load_backbone
from src.results import LabelScore, QuantumResult


class QuantumClassifier:
    def __init__(self, checkpoint: dict, backbone: torch.nn.Module | None = None):
        cfg = checkpoint["config"]
        self.config = cfg
        self.class_names: list[str] = checkpoint["class_names"]
        self.head = HybridQuantumHead(
            len(self.class_names), cfg["n_qubits"], cfg["n_layers"], cfg["encoding"], cfg["entangler"]
        )
        self.head.load_state_dict(checkpoint["state_dict"])
        self.head.eval()
        self.mean, self.std = cfg["feature_mean"], cfg["feature_std"]
        self.temperature = float(checkpoint["temperature"])
        self.centroids: torch.Tensor = checkpoint["centroids"]
        self.conf_threshold = float(checkpoint["ood"]["confidence_threshold"])
        self.dist_threshold = float(checkpoint["ood"]["distance_threshold"])
        self.metrics = checkpoint.get("metrics", {})
        self.meta = {k: checkpoint.get(k) for k in ("seed", "versions", "created")}
        self.backbone = backbone if backbone is not None else load_backbone()

    @classmethod
    def from_file(cls, path=config.QUANTUM_CHECKPOINT, backbone=None) -> "QuantumClassifier":
        return cls(torch.load(path, map_location="cpu", weights_only=True), backbone)

    def classify(self, image: Image.Image) -> QuantumResult:
        t0 = time.perf_counter()
        arr = torch.from_numpy(np.asarray(image.convert("RGB"))).unsqueeze(0)
        raw = extract_features(self.backbone, arr, size=self.config.get("input_size", config.QUANTUM_INPUT_SIZE))
        t1 = time.perf_counter()
        with torch.no_grad():
            feats = (raw - self.mean) / self.std
            angles = self.head.encode(feats)
            z = self.head.quantum(angles)
            probs = F.softmax(self.head.classifier(z) / self.temperature, dim=1)[0]
        t2 = time.perf_counter()

        conf, pred = probs.max(0)
        conf, pred = float(conf), int(pred)
        dist = float(1 - (F.normalize(raw, dim=1)[0] * F.normalize(self.centroids[pred], dim=0)).sum())
        reasons = []
        if conf < self.conf_threshold:
            reasons.append(f"Calibrated confidence {conf:.2f} is below the rejection threshold {self.conf_threshold:.2f}.")
        if dist > self.dist_threshold:
            reasons.append(
                f"Image features are far from typical '{self.class_names[pred]}' training images "
                f"(distance {dist:.3f} > {self.dist_threshold:.3f})."
            )
        accepted = not reasons
        order = probs.argsort(descending=True)
        return QuantumResult(
            model_name=f"Hybrid ResNet18 + {self.config['n_qubits']}-qubit PennyLane circuit",
            task="hybrid_quantum",
            latency_ms=(t2 - t0) * 1000,
            warnings=[] if accepted else [
                "Out of scope: the model only knows " + ", ".join(self.class_names) + ". "
                "Anything else gets forced into one of these, so it is reported as unsupported."
            ],
            supported_classes=self.class_names,
            top_k=[LabelScore(self.class_names[int(i)], float(probs[i]), 0.0) for i in order],
            accepted=accepted,
            reasons=reasons,
            confidence=conf,
            centroid_distance=dist,
            confidence_threshold=self.conf_threshold,
            distance_threshold=self.dist_threshold,
            temperature=self.temperature,
            measurements=[float(v) for v in z[0]],
            angles=[float(v) for v in angles[0]] if self.config["encoding"] != "amplitude" else [],
            timings_ms={"backbone": (t1 - t0) * 1000, "quantum_head": (t2 - t1) * 1000},
        )
