"""Object detection: filtering/NMS/drawing always; real model only if weights are cached."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageChops

import config
from src.model_registry import ModelState, detector_status
from src.object_detection import (
    CROWD_NOTE_THRESHOLD,
    annotate,
    class_colors,
    filter_detections,
    iou_matrix,
    nms_per_class,
    readable_text_color,
)
from src.results import Detection, RawDetections


def raw(*dets: Detection, size=(200, 200)) -> RawDetections:
    return RawDetections(config.DETECTOR_DISPLAY_NAME, size, list(dets), latency_ms=1.0)


A = Detection("dog", 0.9, (0, 0, 100, 100))
A_DUP = Detection("dog", 0.6, (5, 5, 105, 105))  # IoU with A ≈ 0.82
A_SIDE = Detection("dog", 0.7, (60, 0, 160, 100))  # IoU with A = 0.25
CAT_SAME_BOX = Detection("cat", 0.8, (0, 0, 100, 100))
WEAK = Detection("bicycle", 0.2, (120, 120, 180, 180))

# ---------------------------------------------------------------- geometry / NMS


def test_iou_matrix_values():
    m = iou_matrix(np.array([A.box, A.box, A_SIDE.box, (300, 300, 310, 310)], dtype=float))
    assert m[0, 1] == pytest.approx(1.0)
    assert m[0, 2] == pytest.approx(0.25)
    assert m[0, 3] == 0.0


def test_nms_merges_duplicates_within_class_only():
    kept = nms_per_class([A_DUP, A, CAT_SAME_BOX], iou_threshold=0.5)
    assert A in kept and CAT_SAME_BOX in kept and A_DUP not in kept


def test_nms_respects_threshold():
    assert len(nms_per_class([A, A_SIDE], iou_threshold=0.5)) == 2
    assert nms_per_class([A, A_SIDE], iou_threshold=0.2) == [A]


# ---------------------------------------------------------------- filtering


def test_filter_threshold_and_counts_order():
    res = filter_detections(raw(A, A_SIDE, CAT_SAME_BOX, WEAK), score_threshold=0.5, iou_threshold=0.5)
    assert [d.score for d in res.detections] == sorted((d.score for d in res.detections), reverse=True)
    assert res.counts == {"dog": 2, "cat": 1}
    assert list(res.counts) == ["dog", "cat"]  # most frequent first
    assert res.n_raw == 4 and res.warnings == []


def test_filter_empty_explains_why():
    res = filter_detections(raw(WEAK), score_threshold=0.5, iou_threshold=0.5)
    assert res.detections == [] and res.counts == {}
    assert any("COCO" in w for w in res.warnings)


def test_crowd_note_for_many_people():
    people = [Detection("person", 0.9, (i * 20, 0, i * 20 + 15, 50)) for i in range(CROWD_NOTE_THRESHOLD)]
    res = filter_detections(raw(*people, size=(400, 100)), 0.5, 0.5)
    assert res.persons == CROWD_NOTE_THRESHOLD
    assert any("undercount" in w for w in res.warnings)


# ---------------------------------------------------------------- drawing


def contrast(fg: str, bg: str) -> float:
    def lum(h: str) -> float:
        c = [int(h.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    hi, lo = sorted((lum(fg), lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("color", config.DETECTOR_BOX_COLORS + (config.DETECTOR_OTHER_COLOR,))
def test_label_chip_text_meets_wcag_aa(color):
    assert contrast(readable_text_color(color), color) >= 4.5


def test_readable_text_color_extremes():
    assert readable_text_color("#000000") == "#FFFFFF"
    assert readable_text_color("#FFFFFF") == "#000000"


def test_class_colors_fall_back_to_gray():
    counts = {f"c{i}": 1 for i in range(len(config.DETECTOR_BOX_COLORS) + 2)}
    colors = class_colors(counts)
    assert colors["c0"] == config.DETECTOR_BOX_COLORS[0]
    assert colors[f"c{len(config.DETECTOR_BOX_COLORS)}"] == config.DETECTOR_OTHER_COLOR


def test_annotate_draws_without_mutating_input():
    img = Image.new("RGB", (200, 200), "white")
    res = filter_detections(raw(A, CAT_SAME_BOX), 0.5, 0.5)
    out = annotate(img, res)
    assert out.size == img.size
    assert img.getpixel((0, 0)) == (255, 255, 255)  # original untouched
    assert ImageChops.difference(out, img).getbbox() is not None
    boxes_only = annotate(img, res, show_labels=False)
    assert ImageChops.difference(out, boxes_only).getbbox() is not None  # chips add pixels


def test_annotate_no_detections_is_a_copy():
    img = Image.new("RGB", (50, 50), "white")
    out = annotate(img, filter_detections(raw(size=(50, 50)), 0.5, 0.5))
    assert ImageChops.difference(out, img).getbbox() is None and out is not img


# ---------------------------------------------------------------- real model (skipped if not cached)

needs_detector = pytest.mark.skipif(
    detector_status().state not in (ModelState.DOWNLOADED, ModelState.LOADED),
    reason="detector weights not in the torch hub cache (run the app or scripts/try_detect.py once)",
)


@pytest.fixture(scope="module")
def detector():
    from src.model_registry import load_detector

    return load_detector()


@needs_detector
def test_detector_knows_exactly_80_coco_classes(detector):
    assert len(detector.supported_classes) == 80
    assert "person" in detector.supported_classes and "N/A" not in detector.supported_classes


@needs_detector
def test_plain_gray_image_has_no_confident_boxes(detector):
    out = detector.detect_raw(Image.new("RGB", (320, 240), (128, 128, 128)))
    res = filter_detections(out, config.DETECTOR_DEFAULT_SCORE, config.DETECTOR_DEFAULT_IOU)
    assert res.detections == []
    assert out.image_size == (320, 240)
    assert all(d.label in detector.supported_classes for d in out.detections)
