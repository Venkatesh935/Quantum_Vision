"""Classification metrics shared by the training scripts. Every value comes from real predictions."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    labels = list(range(len(class_names)))
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "per_class": [
            {
                "class_id": i,
                "class_name": class_names[i],
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in labels
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def risk_coverage(confidence: np.ndarray, correct: np.ndarray, points: int = 21) -> list[dict]:
    """Accuracy on the accepted subset as the confidence threshold rises."""
    rows = []
    for t in np.linspace(0.0, 1.0, points):
        keep = confidence >= t
        rows.append(
            {
                "threshold": float(round(t, 3)),
                "coverage": float(keep.mean()),
                "accuracy_on_accepted": float(correct[keep].mean()) if keep.any() else None,
            }
        )
    return rows
