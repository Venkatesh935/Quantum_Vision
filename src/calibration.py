"""Confidence calibration shared by every trained classifier.

- Temperature scaling (Guo et al., 2017): one scalar T > 0 fitted on held-out
  validation logits by minimising negative log-likelihood. Dividing logits by T
  changes confidence but never the predicted class.
- Expected calibration error (ECE) with equal-width bins, plus per-bin data for
  a reliability diagram.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 200) -> float:
    """Returns the temperature that minimises validation NLL."""
    # clone() turns tensors made under torch.inference_mode() into normal ones autograd can use.
    logits = logits.detach().clone().float()
    labels = labels.detach().clone().long()
    log_t = torch.zeros(1, requires_grad=True)  # optimise log T so T stays positive
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    t = float(log_t.exp().item())
    if not math.isfinite(t) or t <= 0:
        return 1.0
    return t


def nll(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> float:
    return float(F.cross_entropy(logits.float() / temperature, labels.long()).item())


def reliability_bins(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> list[dict]:
    """Equal-width bins over (0, 1]. Empty bins are kept with count 0."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        n = int(mask.sum())
        bins.append(
            {
                "lower": float(lo),
                "upper": float(hi),
                "count": n,
                "confidence": float(confidences[mask].mean()) if n else None,
                "accuracy": float(correct[mask].mean()) if n else None,
            }
        )
    return bins


def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    total = len(confidences)
    if total == 0:
        return 0.0
    return float(
        sum(
            b["count"] / total * abs(b["accuracy"] - b["confidence"])
            for b in reliability_bins(confidences, correct, n_bins)
            if b["count"]
        )
    )


def calibration_report(logits: torch.Tensor, labels: torch.Tensor, temperature: float, n_bins: int = 15) -> dict:
    """ECE / NLL before and after temperature scaling, plus reliability bins."""
    labels_np = labels.numpy()
    out = {"temperature": temperature, "n_bins": n_bins}
    for name, t in (("uncalibrated", 1.0), ("calibrated", temperature)):
        probs = F.softmax(logits.float() / t, dim=1)
        conf, pred = probs.max(dim=1)
        correct = (pred.numpy() == labels_np).astype(float)
        out[name] = {
            "ece": expected_calibration_error(conf.numpy(), correct, n_bins),
            "nll": nll(logits, labels, t),
            "mean_confidence": float(conf.mean()),
            "accuracy": float(correct.mean()),
            "bins": reliability_bins(conf.numpy(), correct, n_bins),
        }
    return out
