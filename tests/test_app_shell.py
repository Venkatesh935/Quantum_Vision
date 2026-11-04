"""Headless smoke tests of the app shell (no browser, no models)."""

from __future__ import annotations

import json

import pytest
from streamlit.testing.v1 import AppTest

import config
from src.model_registry import ModelState, clip_status, detector_status, ocr_status

APP = str(config.ROOT_DIR / "app.py")


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    return at.run()


def test_renders_without_errors():
    at = run_app()
    assert not at.exception
    assert len(at.tabs) == 4
    assert at.sidebar.selectbox[0].value == config.DEFAULT_MODE


def test_every_mode_selectable_and_honest_about_status():
    at = run_app()
    for mode in config.MODES:
        at.sidebar.selectbox[0].select(mode.key).run()
        assert not at.exception
        captions = " ".join(c.value for c in at.sidebar.caption)
        assert mode.summary in captions


def test_reset_restores_default_mode():
    at = run_app()
    at.sidebar.selectbox[0].select("ocr").run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert at.sidebar.selectbox[0].value == config.DEFAULT_MODE


def test_no_placeholder_numbers_without_upload():
    at = run_app()
    assert len(at.metric) == 0  # no metrics until a real image is processed


# ---------------------------------------------------------------- uploads


def png_bytes() -> bytes:
    import io

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (224, 224), "white")
    ImageDraw.Draw(img).ellipse((40, 40, 184, 184), fill=(220, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_valid_upload_shows_metadata():
    at = run_app()
    at.file_uploader[0].set_value(("circle.png", png_bytes(), "image/png")).run()
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Size"] == "224×224" and labels["Format"] == "PNG"
    assert not at.error


def test_corrupt_upload_shows_error_card_with_next_step():
    at = run_app()
    at.file_uploader[0].set_value(("broken.png", b"definitely not a png" * 50, "image/png")).run()
    assert not at.exception
    assert any("What to do next" in e.value for e in at.error)
    assert len(at.metric) == 0


needs_clip = pytest.mark.skipif(
    clip_status().state not in (ModelState.DOWNLOADED, ModelState.LOADED),
    reason="CLIP weights not cached",
)


@needs_clip
def test_analyze_general_end_to_end_and_stale_result():
    at = run_app()
    at.sidebar.selectbox[0].select("general").run()
    at.file_uploader[0].set_value(("circle.png", png_bytes(), "image/png")).run()
    at.sidebar.text_area[0].input("red circle, blue square, green triangle").run()
    at.sidebar.toggle[0].set_value(True).run()  # custom labels only
    at.button(key="qv_primary_analyze").click().run(timeout=180)
    assert not at.exception
    assert any(m.value == "### red circle" for m in at.markdown)
    assert any("-badge[" in m.value and "Confidence:" in m.value for m in at.markdown)  # st.badge renders as markdown
    # Changing a setting must hide the old result instead of showing it as current.
    at.sidebar.slider[0].set_value(2).run()
    assert not any(m.value == "### red circle" for m in at.markdown)
    assert any("Click Analyze to update" in c.value for c in at.caption)


def text_png() -> bytes:
    import io
    import os

    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (700, 160), "white")
    font = ImageFont.truetype(os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "arial.ttf"), 64)
    ImageDraw.Draw(img).text((30, 40), "HELLO 2026", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


needs_ocr_en = pytest.mark.skipif(
    ocr_status("latin").state not in (ModelState.DOWNLOADED, ModelState.LOADED),
    reason="English OCR models not downloaded",
)


@needs_ocr_en
def test_ocr_end_to_end_and_confidence_slider():
    at = run_app()
    at.sidebar.selectbox[0].select("ocr").run()
    at.file_uploader[0].set_value(("sign.png", text_png(), "image/png")).run()
    at.button(key="qv_primary_analyze").click().run(timeout=180)
    assert not at.exception
    assert any("HELLO" in c.value.upper() for c in at.code)
    # The slider filters cached lines: at 1.0 nothing passes, and the result says so.
    at.sidebar.slider[0].set_value(1.0).run()
    assert not at.exception
    assert any("No reliable text" in e.value for e in at.error)
    assert not any("Click Analyze to update" in c.value for c in at.caption)


@needs_ocr_en
def test_auto_routes_text_to_ocr_and_override_switches_mode():
    at = run_app()
    assert at.sidebar.selectbox[0].value == "auto"
    at.file_uploader[0].set_value(("sign.png", text_png(), "image/png")).run()
    at.button(key="qv_primary_analyze").click().run(timeout=300)
    assert not at.exception
    assert any("readable text" in m.value for m in at.markdown)  # the reason is shown
    assert any("HELLO" in c.value.upper() for c in at.code)  # the OCR result is shown
    at.button(key="open_ocr").click().run()
    assert at.sidebar.selectbox[0].value == "ocr"


def test_broken_ocr_script_is_explained_not_run():
    at = run_app()
    at.sidebar.selectbox[0].select("ocr").run()
    at.sidebar.selectbox[1].select("tamil").run()
    assert not at.exception
    assert any("Tamil" in c.value and "143" in c.value for c in at.sidebar.caption)
    at.file_uploader[0].set_value(("sign.png", text_png(), "image/png")).run()
    at.button(key="qv_primary_analyze").click().run()
    assert any("What to do next" in e.value for e in at.error)


needs_gtsrb = pytest.mark.skipif(not config.GTSRB_CHECKPOINT.exists(), reason="GTSRB model not trained")


def noise_png() -> bytes:
    import io

    import numpy as np
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@needs_gtsrb
def test_traffic_sign_noise_is_unsupported():
    at = run_app()
    at.sidebar.selectbox[0].select("traffic").run()
    at.file_uploader[0].set_value(("noise.png", noise_png(), "image/png")).run()
    at.button(key="qv_primary_analyze").click().run(timeout=60)
    assert not at.exception
    assert any("-badge[" in m.value and "Unsupported" in m.value for m in at.markdown)
    assert any(e.proto.body and "Not reliable" in str(e.proto) for e in at.error)


def project_files() -> set[str]:
    skip = {"cache", "__pycache__", ".pytest_cache", ".venv", ".git"}
    return {
        str(p.relative_to(config.ROOT_DIR))
        for p in config.ROOT_DIR.rglob("*")
        if p.is_file() and not skip & set(p.relative_to(config.ROOT_DIR).parts)
    }


@needs_gtsrb
def test_uploads_are_processed_in_memory_not_saved(tmp_path):
    before = project_files()
    at = run_app()
    at.sidebar.selectbox[0].select("traffic").run()
    at.file_uploader[0].set_value(("private_photo.png", noise_png(), "image/png")).run()
    at.button(key="qv_primary_analyze").click().run(timeout=60)
    assert not at.exception
    assert project_files() == before
    assert not any("private_photo" in p.name for p in config.ROOT_DIR.rglob("*"))


def test_missing_model_shows_error_card_not_traceback(monkeypatch, tmp_path):
    import streamlit as st

    monkeypatch.setattr(config, "GTSRB_CHECKPOINT", tmp_path / "missing.pt")
    st.cache_resource.clear()  # an earlier test may hold a loaded model
    at = run_app()
    at.sidebar.selectbox[0].select("traffic").run()
    at.file_uploader[0].set_value(("noise.png", noise_png(), "image/png")).run()
    at.button(key="qv_primary_analyze").click().run(timeout=60)
    assert not at.exception
    assert any("train_gtsrb.py" in e.value and "What to do next" in e.value for e in at.error)


def test_quantum_mode_end_to_end_or_explains_missing_model():
    at = run_app()
    at.sidebar.selectbox[0].select("quantum").run()
    assert any("Supported classes" in c.value for c in at.sidebar.caption)
    at.file_uploader[0].set_value(("noise.png", noise_png(), "image/png")).run()
    at.button(key="qv_primary_analyze").click().run(timeout=120)
    assert not at.exception
    if config.QUANTUM_CHECKPOINT.exists():
        assert any("-badge[" in m.value and "scope" in m.value for m in at.markdown)
        assert any("Supported classes" in c.value for c in at.caption)
    else:
        assert any("train_quantum.py" in e.value and "What to do next" in e.value for e in at.error)


@pytest.mark.skipif(not (config.QUANTUM_OUTPUT_DIR / "summary.json").exists(), reason="no quantum results yet")
def test_evaluation_tab_renders_quantum_results():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["main_tabs"] = ":material/analytics: Evaluation"
    at.run()
    assert not at.exception
    assert any("Paired difference" in m.value for m in at.markdown)
    assert "Other CIFAR classes accepted" in {m.label for m in at.metric}


@pytest.mark.skipif(not (config.EVALUATION_OUTPUT_DIR / "detection.json").exists(), reason="no engine evaluation yet")
def test_evaluation_tab_renders_engine_results():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["main_tabs"] = ":material/analytics: Evaluation"
    at.run()
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Detector mAP (COCO)", "CLIP CIFAR-10 zero-shot"} <= labels
    assert any("Mean character error rate" in df.value.columns for df in at.dataframe)


def test_quantum_sidebar_states_real_photo_behaviour_when_evaluated():
    at = run_app()
    at.sidebar.selectbox[0].select("quantum").run()
    path = config.EVALUATION_OUTPUT_DIR / "routing.json"
    if path.exists() and "photos_showing_its_classes" in json.loads(path.read_text(encoding="utf-8"))["quantum"]:
        assert any("real COCO photos" in c.value for c in at.sidebar.caption)


@pytest.mark.skipif(not (config.BENCHMARK_OUTPUT_DIR / "latency.json").exists(), reason="no benchmark yet")
def test_evaluation_tab_renders_latency_table():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["main_tabs"] = ":material/analytics: Evaluation"
    at.run()
    assert not at.exception
    assert any("scripts/benchmark.py" in c.value for c in at.caption)
    table = next(df for df in at.dataframe if "Median per image (ms)" in df.value.columns)
    assert "clip" in list(table.value["Engine"])


@pytest.mark.skipif(not (config.GTSRB_OUTPUT_DIR / "metrics.json").exists(), reason="no GTSRB results yet")
def test_evaluation_tab_renders_saved_results():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["main_tabs"] = ":material/analytics: Evaluation"
    at.run()
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Test accuracy", "Macro F1", "ECE", "Coverage"} <= labels


needs_detector = pytest.mark.skipif(
    detector_status().state not in (ModelState.DOWNLOADED, ModelState.LOADED),
    reason="detector weights not cached",
)


@needs_detector
def test_detection_end_to_end_sliders_refilter_without_rerun():
    at = run_app()
    at.sidebar.selectbox[0].select("detection").run()
    at.file_uploader[0].set_value(("circle.png", png_bytes(), "image/png")).run()
    at.button(key="qv_primary_analyze").click().run(timeout=180)
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert "Objects" in metrics and "Persons (est.)" in metrics
    # Moving the threshold re-filters the cached boxes; the result stays visible.
    at.sidebar.slider[0].set_value(0.1).run()
    assert not at.exception
    assert "Objects" in {m.label for m in at.metric}
    assert not any("Click Analyze to update" in c.value for c in at.caption)
