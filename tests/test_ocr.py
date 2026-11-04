"""OCR: language rules (checked against EasyOCR itself), preprocessing, ordering, filtering."""

from __future__ import annotations

import itertools
import os

import numpy as np
import pytest
from PIL import Image, ImageChops, ImageDraw, ImageFont

import config
from src.model_registry import ModelLoadError, ModelState, load_ocr, ocr_model_specs, ocr_status
from src.ocr_engine import (
    OCROptions,
    annotate_ocr,
    estimate_skew,
    filter_ocr,
    preprocess_for_ocr,
    reading_order,
    validate_languages,
)
from src.results import OCRLine, RawOCR

# ---------------------------------------------------------------- language rules


@pytest.mark.parametrize(
    "langs",
    [("en",), ("hi",), ("hi", "en"), ("mr", "en"), ("hi", "mr"), ("hi", "mr", "en"), ("kn", "en"), ("te",), ("ta", "en")],
)
def test_valid_language_sets(langs):
    script, error = validate_languages(langs)
    assert error is None and script


@pytest.mark.parametrize("langs", [("hi", "ta"), ("kn", "te"), ("te", "ta", "en"), ("mr", "kn")])
def test_cross_script_sets_rejected(langs):
    script, error = validate_languages(langs)
    assert script is None and "cannot be read together" in error


def test_empty_and_unknown_rejected():
    assert validate_languages(())[1] == "Choose at least one language."
    assert "Unsupported" in validate_languages(("en", "fr"))[1]


ALL_SETS = [c for n in (1, 2) for c in itertools.combinations(config.OCR_LANGUAGES, n)]


@pytest.mark.parametrize("langs", ALL_SETS, ids=["+".join(c) for c in ALL_SETS])
def test_rules_match_easyocr_itself(langs, tmp_path):
    """With the detector skipped, EasyOCR checks languages first: bad combos raise
    ValueError; valid ones pass and then fail on the (deliberately empty) model dir."""
    easyocr = pytest.importorskip("easyocr")
    _, ours = validate_languages(langs)
    with pytest.raises((ValueError, FileNotFoundError)) as info:
        easyocr.Reader(
            list(langs),
            gpu=False,
            detector=False,  # otherwise the missing detector file is reported first
            download_enabled=False,
            verbose=False,
            model_storage_directory=str(tmp_path),
        )
    assert (info.type is ValueError) == (ours is not None)


# ---------------------------------------------------------------- preprocessing


def bars(angle: float = 0.0) -> Image.Image:
    """White page with five dark 'text lines', optionally rotated (counter-clockwise)."""
    img = Image.new("L", (800, 500), 255)
    d = ImageDraw.Draw(img)
    for i in range(5):
        y = 80 + i * 70
        for x in range(100, 700, 40):  # dashed, like words
            d.rectangle((x, y, x + 30, y + 18), fill=20)
    return img.rotate(angle, expand=True, fillcolor=255).convert("RGB")


def test_deskew_recovers_known_angle():
    angle = estimate_skew(np.asarray(bars(6).convert("L")))
    assert angle is not None and abs(abs(angle) - 6) <= 0.5


def test_deskew_leaves_level_and_blank_pages_alone():
    assert estimate_skew(np.asarray(bars(0).convert("L"))) is None
    assert estimate_skew(np.full((300, 300), 255, np.uint8)) is None


def test_preprocess_steps():
    small = Image.new("RGB", (300, 200), "white")
    arr, steps = preprocess_for_ocr(small, OCROptions(upscale=True))
    assert arr.shape[:2] == (400, 600) and steps == ["upscaled ×2"]
    big = Image.new("RGB", (1200, 1100), "white")
    arr, steps = preprocess_for_ocr(big, OCROptions(upscale=True))
    assert arr.shape[:2] == (1100, 1200) and steps == ["none"]
    arr, steps = preprocess_for_ocr(bars(), OCROptions(threshold=True))
    assert arr.ndim == 2 and set(np.unique(arr)) <= {0, 255}
    assert steps == ["grayscale", "adaptive threshold"]


def test_deskew_step_reports_angle():
    _, steps = preprocess_for_ocr(bars(5), OCROptions(deskew=True))
    assert any(s.startswith("deskewed") for s in steps)


# ---------------------------------------------------------------- ordering / filtering


def line(text, x, y, conf=0.9, w=80, h=20) -> OCRLine:
    return OCRLine(text, conf, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


def raw_of(*lines) -> RawOCR:
    return RawOCR("EasyOCR · English", ("en",), list(lines), ["none"], (400, 200), 5.0)


def test_reading_order_rows_then_columns():
    shuffled = [line("world", 120, 12), line("second", 10, 60), line("hello", 10, 10), line("row", 120, 58)]
    rows = reading_order(shuffled)
    assert [[x.text for x in r] for r in rows] == [["hello", "world"], ["second", "row"]]
    res = filter_ocr(raw_of(*shuffled), 0.3)
    assert res.full_text == "hello world\nsecond row"


def test_filter_hides_low_confidence_and_explains():
    res = filter_ocr(raw_of(line("ok", 0, 0, 0.9), line("junk", 0, 40, 0.1)), 0.3)
    assert [x.text for x in res.lines] == ["ok"] and res.n_raw == 2 and res.reliable
    empty = filter_ocr(raw_of(line("junk", 0, 0, 0.1)), 0.3)
    assert not empty.lines and not empty.reliable
    assert "No reliable text" in empty.warnings[0] and "1 low-confidence" in empty.warnings[0]


def test_low_mean_confidence_triggers_caveat():
    res = filter_ocr(raw_of(line("maybe", 0, 0, 0.35), line("words", 0, 40, 0.4)), 0.3)
    assert res.lines and not res.reliable
    assert "handwriting" in res.warnings[0]


def test_annotate_ocr_numbers_without_mutating():
    img = Image.new("RGB", (400, 200), "white")
    res = filter_ocr(raw_of(line("a", 50, 50)), 0.3)
    out = annotate_ocr(img, res)
    assert ImageChops.difference(out, img).getbbox() is not None
    assert img.getpixel((60, 60)) == (255, 255, 255)


# ---------------------------------------------------------------- registry


def test_model_specs_per_script():
    pytest.importorskip("easyocr")
    files = {s: [x["filename"] for x in ocr_model_specs(s)] for s in config.OCR_SCRIPTS}
    assert all(f[0] == "craft_mlt_25k.pth" for f in files.values())
    assert files["latin"][1] == "english_g2.pth" and files["devanagari"][1] == "devanagari.pth"


def test_broken_script_is_refused_with_reason():
    assert ocr_status("tamil").state == ModelState.UNAVAILABLE
    with pytest.raises(ModelLoadError, match="Tamil"):
        load_ocr(("ta", "en"))


def test_invalid_combo_refused_before_loading():
    with pytest.raises(ModelLoadError, match="cannot be read together"):
        load_ocr(("hi", "kn"))


# ---------------------------------------------------------------- real model (skipped if not downloaded)

needs_en = pytest.mark.skipif(
    ocr_status("latin").state not in (ModelState.DOWNLOADED, ModelState.LOADED),
    reason="English OCR models not downloaded (run the app or scripts/try_ocr.py once)",
)


@needs_en
def test_reads_printed_english():
    img = Image.new("RGB", (700, 160), "white")
    font = ImageFont.truetype(os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "arial.ttf"), 64)
    ImageDraw.Draw(img).text((30, 40), "HELLO 2026", fill="black", font=font)
    engine = load_ocr(("en",))
    res = filter_ocr(engine.read(img, OCROptions()), config.OCR_DEFAULT_MIN_CONFIDENCE)
    assert "HELLO" in res.full_text.upper() and "2026" in res.full_text
    assert res.reliable
