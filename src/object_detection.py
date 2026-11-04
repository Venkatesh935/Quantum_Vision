"""COCO object detection with a torchvision Faster R-CNN.

The network runs once per image at permissive settings (``RawDetections``).
``filter_detections`` then applies the user's score and IoU thresholds, so the
sliders update instantly. Only the 80 COCO classes can ever be returned.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config
from src.results import Detection, DetectionResult, RawDetections

if TYPE_CHECKING:
    import torch

SKIP_CATEGORIES = {"__background__", "N/A"}
CROWD_NOTE_THRESHOLD = 10

# ====================================================================== filtering


def iou_matrix(boxes: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = boxes.T
    area = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ix1 = np.maximum(x1[:, None], x1[None, :])
    iy1 = np.maximum(y1[:, None], y1[None, :])
    ix2 = np.minimum(x2[:, None], x2[None, :])
    iy2 = np.minimum(y2[:, None], y2[None, :])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    union = area[:, None] + area[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def nms_per_class(dets: list[Detection], iou_threshold: float) -> list[Detection]:
    """Greedy NMS within each class. Input order does not matter."""
    kept: list[Detection] = []
    for label in {d.label for d in dets}:
        group = sorted((d for d in dets if d.label == label), key=lambda d: d.score, reverse=True)
        ious = iou_matrix(np.array([d.box for d in group], dtype=np.float64))
        suppressed = np.zeros(len(group), dtype=bool)
        for i in range(len(group)):
            if suppressed[i]:
                continue
            kept.append(group[i])
            suppressed |= ious[i] > iou_threshold
    return sorted(kept, key=lambda d: d.score, reverse=True)


def filter_detections(raw: RawDetections, score_threshold: float, iou_threshold: float) -> DetectionResult:
    start = time.perf_counter()
    above = [d for d in raw.detections if d.score >= score_threshold]
    kept = nms_per_class(above, iou_threshold)
    counter = Counter(d.label for d in kept)
    counts = dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))

    notes: list[str] = []
    if not kept:
        notes.append(
            "No objects above the threshold. Lower the threshold, or the object may not be "
            "one of the 80 COCO classes this detector knows."
        )
    if counts.get("person", 0) >= CROWD_NOTE_THRESHOLD:
        notes.append(
            "Many people detected. In dense crowds, overlapping people are often missed, "
            "so the person count is likely an undercount."
        )
    return DetectionResult(
        model_name=raw.model_name,
        task="object_detection",
        latency_ms=raw.latency_ms + (time.perf_counter() - start) * 1000,
        warnings=notes,
        detections=kept,
        counts=counts,
        score_threshold=score_threshold,
        iou_threshold=iou_threshold,
        n_raw=len(raw.detections),
        image_size=raw.image_size,
    )


# ====================================================================== drawing


def class_colors(counts: dict[str, int]) -> dict[str, str]:
    palette = config.DETECTOR_BOX_COLORS
    return {
        label: palette[i] if i < len(palette) else config.DETECTOR_OTHER_COLOR
        for i, label in enumerate(counts)
    }


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def readable_text_color(background: str) -> str:
    """Black or white, whichever has the higher WCAG contrast on ``background``."""

    def channel(c: int) -> float:
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in _hex_to_rgb(background))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#000000" if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else "#FFFFFF"


def annotate(image: Image.Image, result: DetectionResult, show_labels: bool = True) -> Image.Image:
    out = image.convert("RGB").copy()
    if not result.detections:
        return out
    draw = ImageDraw.Draw(out)
    longest = max(out.size)
    width = max(2, round(longest / 400))
    font = ImageFont.load_default(size=max(12, round(longest / 55)))
    pad = max(2, width)
    colors = class_colors(result.counts)

    # Lowest score first so the most confident boxes and chips end up on top.
    for det in sorted(result.detections, key=lambda d: d.score):
        color = colors[det.label]
        x1, y1, x2, y2 = det.box
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        if not show_labels:
            continue
        text = f"{det.label} {det.score:.0%}"
        tx1, ty1, tx2, ty2 = draw.textbbox((0, 0), text, font=font)
        chip_w, chip_h = tx2 - tx1 + 2 * pad, ty2 - ty1 + 2 * pad
        cx = min(max(0, x1), out.width - chip_w)
        cy = y1 - chip_h if y1 - chip_h >= 0 else y1  # above the box, else inside
        draw.rectangle((cx, cy, cx + chip_w, cy + chip_h), fill=color)
        draw.text((cx + pad - tx1, cy + pad - ty1), text, fill=readable_text_color(color), font=font)
    return out


# ====================================================================== model


class Detector:
    """Wraps a torchvision detection model. Construct via model_registry."""

    def __init__(self, model, categories: list[str], transforms):
        self.model = model.eval()
        self.categories = categories
        self.transforms = transforms

    @property
    def supported_classes(self) -> list[str]:
        return [c for c in self.categories if c not in SKIP_CATEGORIES]

    def detect_raw(self, image: Image.Image) -> RawDetections:
        import torch

        start = time.perf_counter()
        tensor: "torch.Tensor" = self.transforms(image.convert("RGB"))
        with torch.inference_mode():
            out = self.model([tensor])[0]
        dets = [
            Detection(self.categories[int(lbl)], float(score), tuple(float(v) for v in box))
            for box, score, lbl in zip(out["boxes"], out["scores"], out["labels"])
            if self.categories[int(lbl)] not in SKIP_CATEGORIES
        ]
        return RawDetections(
            model_name=config.DETECTOR_DISPLAY_NAME,
            image_size=image.size,
            detections=dets,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
