"""Evaluation helpers: metrics, synthetic data, damage conditions and the report builder."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

import config
from evaluation import report, synthetic
from evaluation.tasks import _band_table, _iou, cer
from evaluation.text_render import CONDITIONS, SENTENCES, _crop_ink, degrade
from src.preprocessing import assess_quality


def test_cer_counts_edits_and_ignores_extra_whitespace():
    assert cer("hello  world", "hello world") == 0
    assert cer("helo world", "hello world") == pytest.approx(1 / 11)
    assert cer("", "abc") == 1
    assert cer("भारत", "भारत") == 0


def test_iou():
    assert _iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert _iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert _iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0


@pytest.mark.parametrize("condition", CONDITIONS)
def test_every_condition_returns_rgb(condition):
    img = Image.new("RGB", (400, 100), "white")
    out = degrade(img, condition)
    assert out.mode == "RGB" and out.width > 0
    if condition == "small":
        assert out.width == 120
    if condition == "rotated":
        assert out.size != img.size


def test_six_sentences_per_language():
    assert set(SENTENCES) == {"en", "hi", "mr", "te", "kn"}
    assert all(len(v) == 6 and len(set(v)) == 6 for v in SENTENCES.values())


def test_crop_ink_trims_margins():
    img = Image.new("RGB", (500, 140), "white")
    img.paste((0, 0, 0), (100, 50, 200, 90))
    assert _crop_ink(img, pad=10).size == (120, 60)


def test_ood_set_is_deterministic_and_sized():
    a, b = synthetic.ood_set(2), synthetic.ood_set(2)
    assert len(a) == 2 * len(synthetic.OOD_KINDS)
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for (_, x), (_, y) in zip(a, b))
    assert {im.size for _, im in a} == {(320, 320)}


@pytest.mark.parametrize("kind", ["flat", "near_flat"])
def test_blank_variants_are_flagged_by_the_app_rule(kind):
    photo = synthetic.ood_image("polygons", 1)
    assert assess_quality(synthetic.blank_variant(photo, kind)).is_blank


def test_band_table_shares_and_accuracy():
    from src.results import ConfidenceBand

    stats = [{"band": ConfidenceBand.HIGH}, {"band": ConfidenceBand.HIGH}, {"band": ConfidenceBand.LOW}]
    t = _band_table(stats, [True, False, True])
    assert t["high"] == {"n": 2, "share": pytest.approx(2 / 3), "accuracy": 0.5}
    assert t["unreliable"]["n"] == 0 and "accuracy" not in t["unreliable"]


def test_report_with_no_results_has_header_only(monkeypatch, tmp_path):
    for attr in ("EVALUATION_OUTPUT_DIR", "GTSRB_OUTPUT_DIR", "QUANTUM_OUTPUT_DIR", "BENCHMARK_OUTPUT_DIR"):
        monkeypatch.setattr(config, attr, tmp_path / attr)
    text = report.write_report().read_text(encoding="utf-8")
    assert text.startswith("# QVision AI: evaluation report") and "##" not in text


def test_report_explains_a_malformed_result_file(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EVALUATION_OUTPUT_DIR", tmp_path)
    (tmp_path / "quality.json").write_text(json.dumps({"created": "2026-01-01", "wall_clock_s": 1}), encoding="utf-8")
    text = report.write_report().read_text(encoding="utf-8")
    assert "Could not format quality.json" in text
