"""QVision AI - Streamlit entry point.

Run:  streamlit run app.py
"""

from __future__ import annotations

import importlib.util
import io
import json
import time
from datetime import datetime

import streamlit as st

import config
from src import camera
from src.general_recognition import build_candidates, load_label_packs, parse_custom_labels
from src.image_router import AutoResult, run_probes
from src.model_registry import (
    ModelLoadError,
    ModelState,
    clip_status,
    detector_status,
    load_clip,
    load_detector,
    load_ocr,
    load_quantum,
    load_traffic,
    ocr_status,
    quantum_status,
    traffic_status,
)
from src.object_detection import annotate, filter_detections, nms_per_class
from src.ocr_engine import OCROptions, annotate_ocr, filter_ocr, language_label, validate_languages
from src.preprocessing import ImageValidationError, PreparedImage, load_image
from src.results import ConfidenceBand, QuantumResult, RawDetections, RawOCR, RecognitionResult
from src.traffic_signs import TrafficSignResult
from src.ui import charts
from src.ui import components as ui
from src.ui.styles import inject_css

st.set_page_config(
    page_title=config.APP_NAME,
    page_icon=":material/blur_on:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

# ---------------------------------------------------------------- state
st.session_state.setdefault("uploader_nonce", 0)
st.session_state.setdefault("mode", config.DEFAULT_MODE)
st.session_state.setdefault("just_reset", False)
st.session_state.setdefault("result", None)  # (analysis signature, result)
st.session_state.setdefault("source", "upload")  # upload | photo | live
st.session_state.setdefault("live_on", False)
st.session_state.setdefault("live_started", 0.0)
st.session_state.setdefault("captured", None)  # JPEG bytes of a frame captured from the live camera
# The open camera (st.session_state["_camera"]) and the FPS timer are per-session, in memory only.


def stop_camera() -> None:
    cam = st.session_state.pop("_camera", None)
    if cam is not None:
        cam.release()
    st.session_state.live_on = False


def start_camera() -> None:
    st.session_state.captured = None
    st.session_state.pop("_last_frame", None)  # never capture a frame from an earlier session
    st.session_state.live_on = True
    st.session_state.live_started = time.monotonic()
    st.session_state["_fps"] = camera.FrameTimer()


def reset_app() -> None:
    stop_camera()
    st.session_state.uploader_nonce += 1
    st.session_state.mode = config.DEFAULT_MODE
    st.session_state.source = "upload"
    st.session_state.captured = None
    st.session_state.result = None
    st.session_state.just_reset = True


@st.cache_data(max_entries=8, show_spinner=False)
def prepare(data: bytes, filename: str) -> PreparedImage:
    return load_image(data, filename)


@st.cache_data(ttl=300, show_spinner=False)
def library_status() -> dict[str, bool]:
    return {name: importlib.util.find_spec(mod) is not None for name, mod in config.ENGINE_LIBRARIES}


@st.cache_data(ttl=60, show_spinner=False)
def label_packs():
    return load_label_packs()


@st.cache_resource(show_spinner=False)
def get_clip():
    return load_clip()


@st.cache_resource(show_spinner=False)
def get_detector():
    return load_detector()


@st.cache_resource(show_spinner=False, max_entries=config.OCR_READER_CACHE_SIZE)
def get_ocr(languages: tuple[str, ...]):
    return load_ocr(languages)  # one Reader per language tuple, never per request


@st.cache_resource(show_spinner=False)
def get_traffic():
    return load_traffic()


@st.cache_resource(show_spinner=False)
def get_quantum():
    return load_quantum()


@st.cache_data(show_spinner=False)
def circuit_figure_png(n_qubits: int, n_layers: int, encoding: str, entangler: str) -> bytes:
    import matplotlib.pyplot as plt

    from src.quantum_model import draw_circuit_figure

    fig = draw_circuit_figure(n_qubits, n_layers, encoding, entangler)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def read_eval(name: str, filename: str, mtime: float) -> tuple[dict | None, list[dict]]:
    """outputs/<name>/<filename> + history.csv if present. mtime busts the cache after retraining."""
    import csv

    folder = config.OUTPUTS_DIR / name
    metrics = json.loads((folder / filename).read_text(encoding="utf-8"))
    history = []
    if (folder / "history.csv").exists():
        with open(folder / "history.csv", encoding="utf-8") as f:
            history = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    return metrics, history


def quantum_real_photo_note() -> str | None:
    """How the hybrid model treats real photos, from the saved routing evaluation (None if not run)."""
    path = config.EVALUATION_OUTPUT_DIR / "routing.json"
    if not path.exists():
        return None
    try:
        r, _ = read_eval("evaluation", path.name, path.stat().st_mtime)
        per_class = r["quantum"]["photos_showing_its_classes"]
    except (KeyError, ValueError, OSError):
        return None
    n = sum(v["n"] for v in per_class.values())
    accepted = sum(v["accepted"] for v in per_class.values())
    return (
        f"Trained on 32×32 CIFAR-10 images. In the evaluation it accepted {accepted} of {n} real COCO photos "
        "showing these classes, so expect most real photos to be reported as out of scope."
    )


def crop_box(image, crop):
    """crop = (x1%, y1%, x2%, y2%) or None."""
    if not crop:
        return image
    x1, y1, x2, y2 = crop
    w, h = image.size
    return image.crop((round(w * x1 / 100), round(h * y1 / 100), round(w * x2 / 100), round(h * y2 / 100)))


@st.cache_data(show_spinner=False)
def coco_classes() -> list[str]:
    try:
        from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights as W
    except ImportError:
        return []
    return [c for c in W.DEFAULT.meta["categories"] if c not in ("__background__", "N/A")]


BAND_STYLE = {
    ConfidenceBand.HIGH: ("green", "verified"),
    ConfidenceBand.MEDIUM: ("blue", "check"),
    ConfidenceBand.LOW: ("orange", "help"),
    ConfidenceBand.UNRELIABLE: ("red", "report"),
}
STATE_STYLE = {
    ModelState.LOADED: ("green", "check_circle"),
    ModelState.DOWNLOADED: ("blue", "download_done"),
    ModelState.NOT_DOWNLOADED: ("orange", "cloud_download"),
    ModelState.UNAVAILABLE: ("red", "cloud_off"),
}

if st.session_state.just_reset:
    st.session_state.just_reset = False
    st.toast("Cleared. Upload a new image to start again.", icon=":material/restart_alt:")

# ---------------------------------------------------------------- sidebar
packs, pack_errors = label_packs()
settings: dict = {}  # changing these requires re-running the model
view: dict = {}  # changing these only re-filters / re-draws a cached result

with st.sidebar:
    st.subheader("Analysis", icon=":material/tune:")
    mode_key = st.selectbox(
        "Mode",
        options=[m.key for m in config.MODES],
        format_func=lambda k: config.MODES_BY_KEY[k].label,
        key="mode",
    )
    mode = config.MODES_BY_KEY[mode_key]
    st.caption(mode.summary)
    if not mode.implemented:
        st.badge(f"Arrives in phase {mode.phase}", icon=":material/schedule:", color="orange")
        st.caption("Settings for this mode appear once it is implemented.")

    if mode.key == "general":
        pack_options = [config.ALL_PACKS_KEY, *packs]
        settings["pack"] = st.selectbox(
            "Label pack",
            pack_options,
            format_func=lambda k: (
                f"All packs ({sum(len(p.labels) for p in packs.values())} labels)"
                if k == config.ALL_PACKS_KEY
                else f"{packs[k].name} ({len(packs[k].labels)})"
            ),
            help="Packs are editable JSON files in data/labels/.",
        )
        custom_text = st.text_area(
            "Custom labels",
            placeholder="e.g. red apple, green apple, tomato",
            help=f"Comma- or newline-separated. Up to {config.MAX_CUSTOM_LABELS}.",
            height=80,
        )
        custom, custom_notes = parse_custom_labels(custom_text)
        settings["custom"] = tuple(custom)
        settings["custom_only"] = st.toggle(
            "Use only custom labels", disabled=not custom, help="Ignore the label pack."
        ) and bool(custom)
        settings["top_k"] = st.slider("Top-k results", 1, 10, config.DEFAULT_TOP_K)
        settings["tta"] = st.toggle(
            "Test-time augmentation",
            help="Average the centre crop, a padded full view and a mirrored view. About 3× slower.",
        )
        settings["reject"] = st.toggle(
            "Include 'something else' option",
            value=True,
            help="Adds a catch-all candidate so unrelated images can be rejected instead of forced into a label.",
        )
        for note in custom_notes + pack_errors:
            st.caption(f":orange[:material/warning:] {note}")

    if mode.key == "detection":
        view["score"] = st.slider(
            "Score threshold",
            0.05,
            0.95,
            config.DETECTOR_DEFAULT_SCORE,
            0.05,
            help="Hide boxes the detector is less sure about. Higher = fewer false boxes, more missed objects.",
        )
        view["iou"] = st.slider(
            "Overlap (NMS IoU) threshold",
            0.10,
            0.90,
            config.DETECTOR_DEFAULT_IOU,
            0.05,
            help="Boxes of the same class overlapping more than this are merged. Lower = fewer duplicates.",
        )
        view["labels"] = st.toggle("Show labels on boxes", value=True, help="Turn off for crowded images.")
        st.caption("Sliders update instantly; the model is not re-run.")
        classes = coco_classes()
        with st.expander(f"Supported classes ({len(classes)})", icon=":material/list:"):
            st.caption(", ".join(classes) if classes else "torchvision is not installed.")

    ocr_script = "latin"
    if mode.key == "ocr":
        ocr_script = st.selectbox(
            "Script",
            list(config.OCR_SCRIPTS),
            format_func=lambda k: config.OCR_SCRIPTS[k][0]
            + (" (unavailable)" if k in config.OCR_BROKEN_SCRIPTS else ""),
            help="EasyOCR reads English plus one Indian script at a time. Hindi and Marathi share one model.",
        )
        script_langs = list(config.OCR_SCRIPTS[ocr_script][1])
        if ocr_script == "devanagari":
            script_langs = st.pills(
                "Languages",
                script_langs,
                selection_mode="multi",
                default=["hi"],
                required=True,
                format_func=lambda c: config.OCR_LANGUAGES[c],
            )
        if ocr_script == "latin":
            languages = ("en",)
        else:
            also_en = st.toggle("Also read English", value=True, help="For signs and documents that mix scripts.")
            languages = tuple(script_langs) + (("en",) if also_en else ())
        _, lang_error = validate_languages(languages)
        if ocr_script in config.OCR_BROKEN_SCRIPTS:
            lang_error = config.OCR_BROKEN_SCRIPTS[ocr_script]
        if lang_error:
            st.caption(f":red[:material/block:] {lang_error}")
        else:
            st.caption(f"Reading: **{language_label(languages)}**")
        settings["languages"] = languages
        settings["lang_error"] = lang_error
        with st.expander("Preprocessing", icon=":material/auto_fix_high:"):
            settings["grayscale"] = st.toggle("Grayscale")
            settings["threshold"] = st.toggle(
                "Adaptive threshold", help="Black-and-white conversion; helps with uneven lighting and faint print."
            )
            settings["upscale"] = st.toggle(
                "Upscale small text",
                help=f"Doubles images whose shorter side is under {config.OCR_UPSCALE_MIN_SIDE}px.",
            )
            settings["deskew"] = st.toggle(
                "Deskew", help=f"Levels tilted text (up to ±{config.OCR_MAX_DESKEW_DEG:.0f}°)."
            )
        view["min_conf"] = st.slider(
            "Minimum line confidence",
            0.0,
            1.0,
            config.OCR_DEFAULT_MIN_CONFIDENCE,
            0.05,
            help="Hide lines EasyOCR is unsure about. Updates instantly.",
        )
        view["handwritten"] = st.toggle(
            "This is handwriting", help="Always show the handwriting caveat. EasyOCR is trained on printed text."
        )

    if mode.key == "traffic":
        settings["crop"] = None
        if st.toggle("Crop to the sign", help="The model expects a tight crop of one sign, like its training images."):
            xs = st.slider("Horizontal crop (%)", 0, 100, (20, 80))
            ys = st.slider("Vertical crop (%)", 0, 100, (20, 80))
            if xs[1] - xs[0] < 2 or ys[1] - ys[0] < 2:
                st.caption(":red[:material/block:] The crop is too small.")
            else:
                settings["crop"] = (xs[0], ys[0], xs[1], ys[1])
        st.caption("Trained on single, tightly cropped German traffic signs. Crop street photos to one sign first.")

    if mode.key == "auto":
        # Auto shows each engine with fixed, documented settings; open a mode to change them.
        view.update(
            score=config.ROUTER_DETECTION_SCORE,
            iou=config.DETECTOR_DEFAULT_IOU,
            labels=True,
            min_conf=config.ROUTER_OCR_MIN_CONFIDENCE,
            handwritten=False,
        )

    if mode.key == "quantum":
        st.caption(
            f"**Supported classes:** {', '.join(config.QUANTUM_CLASSES)}. "
            "Anything else is reported as out of scope, never forced into a class."
        )
        if note := quantum_real_photo_note():
            st.caption(note)

    st.subheader("Models", icon=":material/memory:")
    for status in (clip_status(), detector_status(), ocr_status(ocr_script), traffic_status(), quantum_status()):
        color, icon = STATE_STYLE[status.state]
        st.markdown(f":{color}[:material/{icon}:] **{status.name}** · :gray[{status.state.value}]")
        st.caption(status.detail)
    with st.expander("Libraries", icon=":material/inventory_2:"):
        for name, installed in library_status().items():
            mark = ":green[:material/check_circle:]" if installed else ":gray[:material/radio_button_unchecked:]"
            st.markdown(f"{mark} {name}{'' if installed else ' · :gray[not installed]'}")

    st.button(
        "Reset",
        icon=":material/restart_alt:",
        on_click=reset_app,
        width="stretch",
        help="Clear the uploaded image, results and settings.",
    )
    st.caption(":material/lock: Uploads and camera frames are processed in memory and never saved to disk.")

# ---------------------------------------------------------------- live camera

SOURCES = {"upload": ":material/upload: Upload", "photo": ":material/photo_camera: Camera photo",
           "live": ":material/videocam: Live camera"}


@st.fragment(run_every=config.LIVE_REFRESH_SECONDS)
def live_view(score: float, show_labels: bool) -> None:
    """One frame per run: read the webcam, detect, draw. Only this fragment reruns, not the page."""
    if not st.session_state.live_on:
        return
    with st.container(horizontal=True):
        capture = st.button("Capture this frame", icon=":material/camera:", key="live_capture",
                            help="Freeze the frame shown below so any mode can analyze it.")
        stop = st.button("Stop camera", icon=":material/videocam_off:", key="live_stop")
    if capture and "_last_frame" in st.session_state:
        st.session_state.captured = camera.to_jpeg(st.session_state.pop("_last_frame"))
        stop_camera()
        st.rerun(scope="app")
    if stop:
        stop_camera()
        st.rerun(scope="app")
    if time.monotonic() - st.session_state.live_started > config.LIVE_MAX_SECONDS:
        stop_camera()
        st.session_state.live_timed_out = True
        st.rerun(scope="app")

    cam = st.session_state.get("_camera")
    try:
        if cam is None:
            cam = st.session_state["_camera"] = camera.LocalCamera()
        detector = get_detector()
        frame = cam.read()
    except camera.CameraError as err:
        stop_camera()
        ui.error_card("Camera unavailable", err.message, err.hint)
        return
    except ModelLoadError as err:
        stop_camera()
        ui.error_card("Detector unavailable", err.message, err.hint)
        return

    res = filter_detections(detector.detect_raw(frame), score, config.DETECTOR_DEFAULT_IOU)
    st.session_state["_last_frame"] = frame
    timer = st.session_state.setdefault("_fps", camera.FrameTimer())
    timer.tick()
    st.image(annotate(frame, res, show_labels), width="stretch", alt="Live camera with detected objects")
    with st.container(horizontal=True):
        ui.metric_card("Objects", str(len(res.detections)))
        ui.metric_card("Persons (est.)", str(res.counts.get("person", 0)),
                       help="Estimated detected persons; may undercount groups and crowds.")
        ui.metric_card("Speed", f"{timer.fps:.1f} fps" if timer.fps else "–",
                       help="Frames analyzed per second on this CPU, including detection.")
    summary = ", ".join(f"{k} ×{v}" for k, v in res.counts.items())
    st.caption(summary or f"No COCO objects with score ≥ {score:.2f}.")


def render_live_source() -> PreparedImage | None:
    """Live webcam with detection; after Capture, the frozen frame becomes the image to analyze."""
    if st.session_state.pop("live_timed_out", False):
        st.info(f"The camera switched itself off after {config.LIVE_MAX_SECONDS // 60} minutes.",
                icon=":material/timer_off:")
    if st.session_state.captured is not None:
        with st.container(horizontal=True):
            st.button("Back to live camera", icon=":material/videocam:", on_click=start_camera, key="live_back")
            st.button("Discard frame", icon=":material/delete:", key="live_discard",
                      on_click=lambda: st.session_state.update(captured=None))
        try:
            return prepare(st.session_state.captured, "camera_capture.jpg")
        except ImageValidationError as err:
            ui.error_card("Captured frame rejected", err.message, err.hint)
            return None

    with st.container(horizontal=True, vertical_alignment="bottom"):
        score = st.slider("Score threshold", 0.30, 0.95, config.LIVE_DEFAULT_SCORE, 0.05, key="live_score",
                          help="Hide boxes the detector is less sure about.")
        show_labels = st.toggle("Labels", value=True, key="live_labels")
    if st.session_state.live_on:
        live_view(score, show_labels)
    else:
        st.button("Start camera", icon=":material/videocam:", on_click=start_camera, key="live_start",
                  width="stretch")
        st.caption(
            "Uses the webcam of the computer running this app, with real-time object detection "
            f"(about 2 frames per second on a laptop CPU). It switches off after {config.LIVE_MAX_SECONDS // 60} "
            "minutes. Frames stay in memory, nothing is recorded, and people are detected, never identified."
        )
    return None


# ---------------------------------------------------------------- main
ui.hero()
st.space("small")

left, right = st.columns([5, 7], gap="large")

prepared: PreparedImage | None = None
with left:
    with ui.card("upload", "Image", "image"):
        source = st.segmented_control(
            "Image source", list(SOURCES), format_func=SOURCES.get, key="source", required=True,
            label_visibility="collapsed",
        )
        if source != "live" and "_camera" in st.session_state:
            stop_camera()  # leaving the live view always switches the webcam off

        if source == "upload":
            uploaded = st.file_uploader(
                "Upload an image",
                type=list(config.ALLOWED_EXTENSIONS),
                key=f"uploader_{st.session_state.uploader_nonce}",
                help=f"PNG, JPG or WebP, up to {config.MAX_UPLOAD_MB} MB.",
            )
            if uploaded is None:
                st.caption(
                    f"PNG, JPG or WebP · up to {config.MAX_UPLOAD_MB} MB · "
                    f"up to {config.MAX_PIXELS / 1e6:.0f} MP"
                )
            else:
                try:
                    prepared = prepare(uploaded.getvalue(), uploaded.name)
                except ImageValidationError as err:
                    ui.error_card("Upload rejected", err.message, err.hint)
        elif source == "photo":
            shot = st.camera_input(
                "Take a photo",
                key=f"camera_{st.session_state.uploader_nonce}",
                help="Uses this browser's camera; your browser asks for permission the first time.",
            )
            if shot is not None:
                try:
                    prepared = prepare(shot.getvalue(), "camera_photo.jpg")
                except ImageValidationError as err:
                    ui.error_card("Photo rejected", err.message, err.hint)
        else:
            prepared = render_live_source()

        if prepared is not None:
            meta = prepared.meta
            if source != "photo":  # the camera widget already shows its own photo
                st.image(prepared.display, width="stretch", alt=f"Image {meta.filename}")
            with st.container(horizontal=True):
                ui.metric_card("Size", f"{meta.width}×{meta.height}")
                ui.metric_card("Format", meta.format)
                ui.metric_card("File", ui.human_bytes(meta.file_size_bytes))
            st.caption(
                f"{meta.aspect.capitalize()} · {meta.megapixels:.2f} MP · "
                f"orientation {'corrected from EXIF' if meta.orientation_corrected else 'unchanged'} · "
                "metadata stripped"
            )
            for note in prepared.warnings:
                ui.warning_banner("Image check", note)

# A stored result is shown only if it matches the current image, mode and model settings.
signature = (
    (mode.key, prepared.meta.sha256, json.dumps(settings, sort_keys=True)) if prepared else None
)
stored = st.session_state.result
result = stored[1] if stored and stored[0] == signature else None


def load_model_step(loader, name: str, status_fn, size: str, status_box):
    first = status_fn().state == ModelState.NOT_DOWNLOADED
    st.write(f":material/hourglass_top: Loading {name}" + (f" (first run downloads {size})" if first else ""))
    try:
        return loader()
    except ModelLoadError as err:
        status_box.update(label="Model could not be loaded", state="error")
        ui.error_card("Model unavailable", err.message, err.hint)
        return None


# ---------------------------------------------------------------- general recognition


def run_general() -> None:
    labels, source = build_candidates(packs, settings["pack"], list(settings["custom"]), settings["custom_only"])
    if len(labels) < 2 and not settings["reject"]:
        ui.error_card(
            "Not enough labels",
            "CLIP needs at least two candidates to compare.",
            "Add more custom labels, or turn on the 'something else' option.",
        )
        return
    with st.status("Analyzing…", expanded=True) as status_box:
        st.write(":material/check: Image validated")
        recognizer = load_model_step(
            get_clip, config.CLIP_DISPLAY_NAME, clip_status, config.CLIP_DOWNLOAD_SIZE, status_box
        )
        if recognizer is None:
            return
        st.write(
            f":material/hourglass_top: Scoring {len(labels)} labels × {len(config.CLIP_TEMPLATES)} prompts "
            "(new label sets are encoded once, then cached)"
        )
        res = recognizer.recognize(
            prepared.working,
            labels,
            top_k=settings["top_k"],
            include_reject=settings["reject"],
            tta=settings["tta"],
            label_source=source,
        )
        status_box.update(label=f"Done in {res.latency_ms:.0f} ms", state="complete", expanded=False)
    st.session_state.result = (signature, res)


def render_recognition(res: RecognitionResult) -> None:
    color, icon = BAND_STYLE[res.band]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(f"Confidence: {res.band.value}", icon=f":material/{icon}:", color=color)
        ui.model_badge(res.model_name)
        st.caption(f"{res.latency_ms:.0f} ms")

    top = res.top
    if res.band == ConfidenceBand.UNRELIABLE:
        ui.unreliable_banner(" ".join(res.band_reasons))
        if res.rejected:
            st.markdown("### Not in the candidate list")
            st.caption("Try a different label pack or add custom labels that describe this image.")
        else:
            st.markdown(f"### :gray[Best guess: {top.label}]")
            st.caption("Shown for transparency only. Do not rely on it.")
    else:
        st.markdown(f"### {top.label}")
        st.caption(" ".join(res.band_reasons))

    st.plotly_chart(
        charts.top_k_bars(res.top_k),
        theme=None,  # keep our own styling
        config={"displayModeBar": False},
        alt=f"Top {len(res.top_k)} labels by relative match score",
    )
    has_reject = any(s.label == config.CLIP_REJECT_LABEL for s in res.all_scores)
    st.caption(
        f"Scores are relative to the {res.n_candidates} candidates from {res.label_source}"
        f"{' plus the catch-all option' if has_reject else ''}. They are not probabilities."
    )
    with st.container(horizontal=True):
        ui.metric_card("Top score", f"{top.score:.1%}", help="Softmax over the candidate list.")
        ui.metric_card("Margin", f"{res.margin:.2f}", help="Top-1 score minus top-2 score.")
        ui.metric_card("Entropy", f"{res.entropy:.2f}", help="0 = all weight on one label, 1 = spread evenly.")
    for note in res.warnings:
        ui.warning_banner("Note", note)

    st.download_button(
        "Download results (JSON)",
        data=json.dumps(
            {"image": prepared.meta.filename, "sha256": prepared.meta.sha256, **res.to_dict()},
            indent=2,
            ensure_ascii=False,
        ),
        file_name=f"qvision_{prepared.meta.sha256[:8]}.json",
        mime="application/json",
        icon=":material/download:",
        on_click="ignore",
    )


# ---------------------------------------------------------------- object detection


def run_detection() -> None:
    with st.status("Detecting objects…", expanded=True) as status_box:
        st.write(":material/check: Image validated")
        detector = load_model_step(
            get_detector, config.DETECTOR_DISPLAY_NAME, detector_status, config.DETECTOR_DOWNLOAD_SIZE, status_box
        )
        if detector is None:
            return
        st.write(":material/hourglass_top: Running the detector")
        raw = detector.detect_raw(prepared.working)
        status_box.update(label=f"Done in {raw.latency_ms:.0f} ms", state="complete", expanded=False)
    st.session_state.result = (signature, raw)


def render_detection(raw: RawDetections) -> None:
    res = filter_detections(raw, view["score"], view["iou"])
    with st.container(horizontal=True, vertical_alignment="center"):
        ui.model_badge(res.model_name)
        st.caption(f"{raw.latency_ms:.0f} ms")

    annotated = annotate(prepared.working, res, show_labels=view["labels"])
    st.image(annotated, width="stretch", alt=f"Image with {len(res.detections)} detected objects outlined")

    with st.container(horizontal=True):
        ui.metric_card("Objects", str(len(res.detections)), help=f"Boxes with score ≥ {res.score_threshold:.2f}.")
        ui.metric_card("Classes", str(len(res.counts)))
        ui.metric_card(
            "Persons (est.)",
            str(res.persons),
            help="Estimated detected persons. Object detection is not crowd counting: "
            "it may undercount in dense crowds.",
        )
    for note in res.warnings:
        ui.warning_banner("Note", note)

    if res.counts:
        best = {label: max(d.score for d in res.detections if d.label == label) for label in res.counts}
        st.dataframe(
            {
                "Class": list(res.counts),
                "Count": list(res.counts.values()),
                "Highest score": [best[label] for label in res.counts],
            },
            column_config={
                "Highest score": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0),
            },
            hide_index=True,
            alt="Detected objects counted by class",
        )

    st.caption(
        "Only the 80 COCO classes can be detected. In testing, abstract graphics produced false "
        "boxes scoring 0.57–0.71, so treat detections on non-photographic images with care."
    )

    png = io.BytesIO()
    annotated.save(png, format="PNG")
    with st.container(horizontal=True):
        st.download_button(
            "Annotated image (PNG)",
            data=png.getvalue(),
            file_name=f"qvision_{prepared.meta.sha256[:8]}_detections.png",
            mime="image/png",
            icon=":material/image:",
            on_click="ignore",
        )
        st.download_button(
            "Results (JSON)",
            data=json.dumps(
                {"image": prepared.meta.filename, "sha256": prepared.meta.sha256, **res.to_dict()}, indent=2
            ),
            file_name=f"qvision_{prepared.meta.sha256[:8]}_detections.json",
            mime="application/json",
            icon=":material/download:",
            on_click="ignore",
        )


def render_detection_details(raw: RawDetections) -> None:
    above = [d for d in raw.detections if d.score >= view["score"]]
    kept = {id(d) for d in nms_per_class(above, view["iou"])}
    rows = sorted(raw.detections, key=lambda d: d.score, reverse=True)

    def state(d) -> str:
        if d.score < view["score"]:
            return "below threshold"
        return "kept" if id(d) in kept else "merged (overlap)"

    with ui.card("raw_boxes", f"All raw boxes ({len(rows)})", "format_list_numbered"):
        st.dataframe(
            {
                "Class": [d.label for d in rows],
                "Score": [d.score for d in rows],
                "Status": [state(d) for d in rows],
                "Box (x1, y1, x2, y2)": [", ".join(f"{v:.0f}" for v in d.box) for d in rows],
            },
            column_config={"Score": st.column_config.NumberColumn(format="%.3f")},
            hide_index=True,
            height=280,
            alt="Every box the detector returned, with filter status",
        )
        st.caption(
            f"The model returns up to {config.DETECTOR_MAX_DETECTIONS} boxes with score ≥ "
            f"{config.DETECTOR_RAW_SCORE_THRESH}; the sliders filter this list. "
            f"Coordinates are in the {raw.image_size[0]}×{raw.image_size[1]} model input copy."
        )


# ---------------------------------------------------------------- OCR


def run_ocr() -> None:
    if settings["lang_error"]:
        ui.error_card("Invalid languages", settings["lang_error"], "Pick a different script in the sidebar.")
        return
    languages = settings["languages"]
    script, _ = validate_languages(languages)
    with st.status("Reading text…", expanded=True) as status_box:
        st.write(":material/check: Image validated")
        status = ocr_status(script)
        engine = load_model_step(
            lambda: get_ocr(languages),
            f"EasyOCR ({language_label(languages)})",
            lambda: status,
            status.detail.removeprefix("downloads on first use "),
            status_box,
        )
        if engine is None:
            return
        st.write(":material/hourglass_top: Detecting and recognising text")
        opts = OCROptions(settings["grayscale"], settings["threshold"], settings["upscale"], settings["deskew"])
        raw = engine.read(prepared.working, opts)
        status_box.update(label=f"Done in {raw.latency_ms:.0f} ms", state="complete", expanded=False)
    st.session_state.result = (signature, raw)


def render_ocr(raw: RawOCR) -> None:
    res = filter_ocr(raw, view["min_conf"])
    with st.container(horizontal=True, vertical_alignment="center"):
        if res.reliable:
            st.badge("Readable", icon=":material/verified:", color="green")
        elif res.lines:
            st.badge("Low confidence", icon=":material/help:", color="orange")
        else:
            st.badge("No reliable text", icon=":material/report:", color="red")
        ui.model_badge(res.model_name)
        st.caption(f"{raw.latency_ms:.0f} ms")

    if view["handwritten"]:
        ui.warning_banner(
            "Handwriting",
            "EasyOCR is trained on printed text. Handwriting, especially in Indian scripts, is often "
            "misread even when confidence looks high. Check every word.",
        )
    if not res.lines:
        ui.unreliable_banner(res.warnings[0])
    else:
        for note in res.warnings:
            ui.warning_banner("Check the text", note)

    annotated = annotate_ocr(raw.processed_image, res)
    st.image(annotated, width="stretch", alt=f"Image with {len(res.lines)} text lines outlined and numbered")
    st.caption(
        f"The image EasyOCR read (preprocessing: {', '.join(raw.preprocessing)}). Numbers match the table below."
    )

    if res.lines:
        st.code(res.full_text, language=None, wrap_lines=True)
        st.caption("Copy with the icon at the top right of the box.")
        with st.container(horizontal=True):
            ui.metric_card("Lines", str(len(res.lines)), help=f"Lines with confidence ≥ {res.min_confidence:.2f}.")
            ui.metric_card(
                "Mean confidence",
                f"{res.mean_confidence:.2f}",
                help="EasyOCR's own recognition confidence, averaged. Not a calibrated probability.",
            )
            ui.metric_card("Characters", str(len(res.full_text.replace("\n", ""))))
        st.dataframe(
            {
                "#": list(range(1, len(res.lines) + 1)),
                "Text": [x.text for x in res.lines],
                "Confidence": [x.confidence for x in res.lines],
            },
            column_config={
                "Confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0.0, max_value=1.0)
            },
            hide_index=True,
            alt="Recognised text lines with confidence",
        )

    png = io.BytesIO()
    annotated.save(png, format="PNG")
    stem = f"qvision_{prepared.meta.sha256[:8]}"
    with st.container(horizontal=True):
        st.download_button(
            "Text (.txt)",
            data=res.full_text.encode("utf-8"),
            file_name=f"{stem}_text.txt",
            mime="text/plain",
            icon=":material/description:",
            disabled=not res.lines,
            on_click=lambda: st.toast("Text file downloaded.", icon=":material/check:"),
        )
        st.download_button(
            "Results (JSON)",
            data=json.dumps(
                {"image": prepared.meta.filename, "sha256": prepared.meta.sha256, **res.to_dict()},
                indent=2,
                ensure_ascii=False,
            ),
            file_name=f"{stem}_ocr.json",
            mime="application/json",
            icon=":material/download:",
            on_click="ignore",
        )
        st.download_button(
            "Annotated image (PNG)",
            data=png.getvalue(),
            file_name=f"{stem}_ocr.png",
            mime="image/png",
            icon=":material/image:",
            on_click="ignore",
        )


def render_ocr_details(raw: RawOCR) -> None:
    rows = sorted(raw.lines, key=lambda x: x.confidence, reverse=True)
    with ui.card("raw_lines", f"All recognised fragments ({len(rows)})", "format_list_numbered"):
        st.dataframe(
            {
                "Text": [x.text for x in rows],
                "Confidence": [x.confidence for x in rows],
                "Status": ["kept" if x.confidence >= view["min_conf"] else "hidden (low confidence)" for x in rows],
            },
            column_config={"Confidence": st.column_config.NumberColumn(format="%.3f")},
            hide_index=True,
            height=240,
            alt="Every text fragment EasyOCR returned, with filter status",
        )
        st.caption(
            f"Languages: {language_label(raw.languages)} · preprocessing: {', '.join(raw.preprocessing)} · "
            f"processed image {raw.processed_size[0]}×{raw.processed_size[1]}"
        )


# ---------------------------------------------------------------- traffic signs


def run_traffic() -> None:
    with st.status("Classifying sign…", expanded=True) as status_box:
        st.write(":material/check: Image validated")
        clf = load_model_step(get_traffic, "GTSRB CNN", traffic_status, "", status_box)
        if clf is None:
            return
        res = clf.classify(crop_box(prepared.working, settings["crop"]))
        status_box.update(label=f"Done in {res.latency_ms:.0f} ms", state="complete", expanded=False)
    st.session_state.result = (signature, res)


def render_traffic(res: TrafficSignResult, crop) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        if res.accepted:
            st.badge("Supported sign", icon=":material/verified:", color="green")
        else:
            st.badge("Unsupported", icon=":material/report:", color="red")
        ui.model_badge("GTSRB CNN (trained in this project)")
        st.caption(f"{res.latency_ms:.0f} ms")

    preview, headline = st.columns([1, 3], vertical_alignment="center")
    with preview:
        st.image(crop.resize((160, 160)), alt="The crop given to the model")
        st.caption("Model input (resized to 48×48)")
    with headline:
        if res.accepted:
            st.markdown(f"### {res.top.label}")
            st.caption(f"Calibrated confidence {res.confidence:.1%} (temperature {res.temperature:.2f}).")
        else:
            st.markdown(f"### :gray[Best guess: {res.top.label}]")
            st.caption("Shown for transparency only. Do not rely on it.")
    if not res.accepted:
        ui.unreliable_banner(" ".join(res.reasons))

    st.plotly_chart(
        charts.top_k_bars(res.top_k, x_title="Calibrated probability (temperature-scaled)"),
        theme=None,
        config={"displayModeBar": False},
        alt=f"Top {len(res.top_k)} sign classes by calibrated probability",
    )
    with st.container(horizontal=True):
        ui.metric_card(
            "Confidence",
            f"{res.confidence:.1%}",
            help=f"Calibrated max probability. Rejected below {res.confidence_threshold:.1%}.",
        )
        ui.metric_card(
            "Distance to class",
            f"{res.centroid_distance:.3f}",
            help=f"Cosine distance to the average training image of this class. Rejected above {res.distance_threshold:.3f}.",
        )
    for note in res.warnings:
        ui.warning_banner("Out of scope", note)
    st.download_button(
        "Results (JSON)",
        data=json.dumps({"image": prepared.meta.filename, "crop_percent": settings.get("crop"), **res.to_dict()}, indent=2),
        file_name=f"qvision_{prepared.meta.sha256[:8]}_sign.json",
        mime="application/json",
        icon=":material/download:",
        on_click="ignore",
    )


def render_gtsrb_evaluation() -> None:
    path = config.GTSRB_OUTPUT_DIR / "metrics.json"
    m, history = read_eval("gtsrb", path.name, path.stat().st_mtime)
    test, cal, rej = m["test"], m["calibration_test"], m["rejection"]
    st.subheader("Traffic signs (GTSRB)", icon=":material/traffic:")
    st.caption(
        f"Trained {m['created'][:10]} · seed {m['training']['seed']} · {m['dataset']['n_train']:,} train / "
        f"{m['dataset']['n_val']:,} val / {m['dataset']['n_test']:,} test images · data: {m['dataset']['repo']} "
        f"(unofficial mirror, commit {m['dataset']['revision'][:8]})"
    )
    with st.container(horizontal=True):
        ui.metric_card("Test accuracy", f"{test['accuracy']:.2%}", help=f"All {test['n']:,} test images, no rejection.")
        ui.metric_card("Macro F1", f"{test['macro_f1']:.3f}", help="F1 averaged over the 43 classes equally.")
        ui.metric_card(
            "ECE",
            f"{cal['calibrated']['ece']:.4f}",
            help=f"Expected calibration error after temperature scaling (before: {cal['uncalibrated']['ece']:.4f}).",
        )
    with st.container(horizontal=True):
        ui.metric_card("Coverage", f"{rej['test_coverage']:.1%}", help="Share of test images the rejection rule accepts.")
        ui.metric_card("Accuracy when accepted", f"{rej['test_accuracy_on_accepted']:.2%}")
        ood = m["ood"].get("folder") or m["ood"]["synthetic"]
        ui.metric_card(
            "Non-signs accepted",
            f"{ood['accepted_rate']:.1%}",
            help=f"{ood['n']} {ood['description']}. Lower is better.",
        )

    st.markdown("**Calibration** · reliability diagram on the test set")
    st.plotly_chart(
        charts.reliability_diagram(cal["uncalibrated"]["bins"], cal["calibrated"]["bins"]),
        theme=None, config={"displayModeBar": False}, alt="Reliability diagram before and after temperature scaling",
    )
    st.caption(f"Temperature T = {cal['temperature']:.3f}, fitted on validation data. Points on the dotted line are perfectly calibrated.")

    st.markdown("**Rejection trade-off** · accuracy vs coverage")
    st.plotly_chart(
        charts.risk_coverage_chart(m["risk_coverage_test"], rej["test_coverage"], rej["test_accuracy_on_accepted"]),
        theme=None, config={"displayModeBar": False}, alt="Accuracy on accepted images as coverage falls",
    )
    st.caption(
        f"The app rejects when confidence < {rej['confidence_threshold']:.3f} or centroid distance > "
        f"{rej['distance_threshold']:.4f}; each threshold keeps {rej['target_val_accept_per_signal']:.0%} of validation images."
    )

    if history:
        st.markdown("**Training curves**")
        loss_col, acc_col = st.columns(2)
        loss_col.plotly_chart(charts.history_chart(history, "loss"), theme=None, config={"displayModeBar": False},
                              alt="Training and validation loss per epoch")
        acc_col.plotly_chart(charts.history_chart(history, "acc"), theme=None, config={"displayModeBar": False},
                             alt="Training and validation accuracy per epoch")
        ratio = m["dataset"]["file_order_check"]["ratio"]
        st.caption(
            "Validation images are held out in contiguous blocks to keep near-duplicate frames together "
            f"(neighbour/random similarity ratio {ratio:.2f}). Validation may still be slightly optimistic; "
            "the official test set is independent."
        )

    st.markdown("**Per-class results** (test set)")
    st.dataframe(
        {
            "Id": [r["class_id"] for r in test["per_class"]],
            "Class": [r["class_name"] for r in test["per_class"]],
            "Precision": [r["precision"] for r in test["per_class"]],
            "Recall": [r["recall"] for r in test["per_class"]],
            "F1": [r["f1"] for r in test["per_class"]],
            "Support": [r["support"] for r in test["per_class"]],
        },
        column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ("Precision", "Recall", "F1")},
        hide_index=True,
        height=320,
        alt="Per-class precision, recall and F1 on the test set",
    )
    with st.expander("Confusion matrix (row-normalised)", icon=":material/grid_on:"):
        st.plotly_chart(
            charts.confusion_heatmap(test["confusion_matrix"], [r["class_name"] for r in test["per_class"]]),
            theme=None, config={"displayModeBar": False}, alt="Confusion matrix of true vs predicted sign classes",
        )
    st.caption(
        f"Mean epoch time {m['training']['mean_epoch_seconds']:.0f} s on CPU · median inference "
        f"{m['inference_ms_median']:.1f} ms per image · {m['model']['parameters']:,} parameters"
    )


# ---------------------------------------------------------------- hybrid quantum


def run_quantum() -> None:
    with st.status("Running hybrid model…", expanded=True) as status_box:
        st.write(":material/check: Image validated")
        clf = load_model_step(get_quantum, "ResNet18 + quantum head", quantum_status, "", status_box)
        if clf is None:
            return
        st.write(":material/hourglass_top: ResNet18 features → quantum circuit → classifier")
        res = clf.classify(prepared.working)
        status_box.update(label=f"Done in {res.latency_ms:.0f} ms", state="complete", expanded=False)
    st.session_state.result = (signature, res)


def render_quantum(res: QuantumResult) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        if res.accepted:
            st.badge("In scope", icon=":material/verified:", color="green")
        else:
            st.badge("Out of scope", icon=":material/report:", color="red")
        ui.model_badge(res.model_name)
        st.caption(f"{res.latency_ms:.0f} ms")
    st.caption(f"**Supported classes:** {', '.join(res.supported_classes)}")

    if res.accepted:
        st.markdown(f"### {res.top.label}")
        st.caption(f"Calibrated confidence {res.confidence:.1%} (temperature {res.temperature:.2f}).")
    else:
        ui.unreliable_banner(" ".join(res.reasons))
        st.markdown(f"### :gray[Best guess: {res.top.label}]")
        for note in res.warnings:
            st.caption(note)

    st.plotly_chart(
        charts.top_k_bars(res.top_k, x_title="Calibrated probability (temperature-scaled)"),
        theme=None, config={"displayModeBar": False}, alt="Probability of each supported class",
    )
    st.markdown("**Quantum measurements** · one expectation value per qubit, fed to the final classifier")
    st.plotly_chart(
        charts.measurement_bars(res.measurements), theme=None, config={"displayModeBar": False},
        alt="Expectation value of Pauli-Z on each qubit",
    )
    with st.container(horizontal=True):
        ui.metric_card("Confidence", f"{res.confidence:.1%}", help=f"Rejected below {res.confidence_threshold:.1%}.")
        ui.metric_card(
            "Distance to class",
            f"{res.centroid_distance:.3f}",
            help=f"Cosine distance of the ResNet18 features to the class average. Rejected above {res.distance_threshold:.3f}.",
        )
        ui.metric_card(
            "Quantum head",
            f"{res.timings_ms['quantum_head']:.1f} ms",
            help=f"Simulated circuit + classifier. The ResNet18 backbone took {res.timings_ms['backbone']:.0f} ms.",
        )
    st.caption("The circuit is simulated exactly on this CPU. That is slower than an equivalent classical layer and gives no quantum speed-up.")
    st.download_button(
        "Results (JSON)",
        data=json.dumps({"image": prepared.meta.filename, **res.to_dict()}, indent=2),
        file_name=f"qvision_{prepared.meta.sha256[:8]}_quantum.json",
        mime="application/json",
        icon=":material/download:",
        on_click="ignore",
    )


def render_quantum_details(res: QuantumResult) -> None:
    clf = get_quantum()
    c = clf.config
    with ui.card("circuit", "Circuit", "account_tree"):
        st.image(
            circuit_figure_png(c["n_qubits"], c["n_layers"], c["encoding"], c["entangler"]),
            width="stretch",
            alt=f"{c['n_qubits']}-qubit circuit diagram",
        )
        st.caption(
            f"{c['n_qubits']} qubits · {c['n_layers']} variational layers · encoding `{c['encoding']}` · "
            f"entangler `{c['entangler']}` · {clf.head.quantum.weights.numel()} trainable circuit parameters. "
            "Templates are expanded into the gates the simulator runs."
        )
        st.dataframe(
            {
                "Qubit": [f"q{i}" for i in range(len(res.measurements))],
                "Encoded angle (rad)": res.angles or [None] * len(res.measurements),
                "⟨Z⟩": res.measurements,
            },
            column_config={
                "Encoded angle (rad)": st.column_config.NumberColumn(format="%.4f"),
                "⟨Z⟩": st.column_config.NumberColumn(format="%+.4f"),
            },
            hide_index=True,
            alt="Encoded angle and measured expectation value per qubit",
        )


def render_quantum_evaluation() -> None:
    path = config.QUANTUM_OUTPUT_DIR / "summary.json"
    s, _ = read_eval("quantum", path.name, path.stat().st_mtime)
    models = s["models"]
    st.subheader("Hybrid quantum vs classical (CIFAR-10, 4 classes)", icon=":material/science:")
    st.caption(
        f"Run {s['created'][:10]} · seeds {', '.join(map(str, s['training']['seeds']))} · "
        f"{s['dataset']['n_train']:,} train / {s['dataset']['n_val']:,} val / {s['dataset']['n_test']:,} test · "
        f"identical cached ResNet18 features, splits and seeds for every model"
    )

    def fmt(m, k, pct=True):
        v = m[k]
        return f"{v['mean']:.2%} ± {v['std']:.2%}" if pct else f"{v['mean']:.4f} ± {v['std']:.4f}"

    main = [m for m in models if m["group"] == "main"]
    st.dataframe(
        {
            "Model": [m["model"] for m in main],
            "Test accuracy": [fmt(m, "test_acc") for m in main],
            "Macro F1": [fmt(m, "macro_f1", False) for m in main],
            "ECE (calibrated)": [fmt(m, "ece_calibrated", False) for m in main],
            "Middle-layer params": [m["params_middle"] for m in main],
            "Total params": [m["params_total"] for m in main],
            "Head ms / image": [f"{m['head_ms_per_image']['mean']:.2f}" for m in main],
        },
        hide_index=True,
        alt="Main comparison: mean and standard deviation over seeds",
    )
    pdiff = s["paired_difference_hybrid_minus_classical"]
    if pdiff["mean"] is not None:
        verdict = (
            "The hybrid model did **not** beat its parameter-matched classical twin."
            if pdiff["mean"] <= 0
            else "The hybrid model scored higher than its parameter-matched classical twin on average."
        )
        spread = f" ± {pdiff['std']:.2%}" if pdiff["std"] is not None else ""
        st.markdown(
            f"{verdict} Paired difference (hybrid − classical, same seed): **{pdiff['mean']:+.2%}{spread}** "
            f"over {pdiff['n_seeds']} seeds. With this few seeds, a difference smaller than the spread is not evidence either way."
        )

    rej = s["hybrid_rejection"]
    with st.container(horizontal=True):
        ui.metric_card("Coverage", f"{rej['test_coverage']:.1%}", help="Test images the app accepts as in scope.")
        ui.metric_card("Accuracy when accepted", f"{rej['test_accuracy_on_accepted']:.2%}")
        ui.metric_card(
            "Other CIFAR classes accepted",
            f"{rej['other_cifar_classes']['accepted_rate']:.1%}",
            help=f"{rej['other_cifar_classes']['n']} images of {', '.join(rej['other_cifar_classes']['classes'])}. Lower is better.",
        )
    st.caption(
        f"The out-of-scope check rejects obvious non-photos ({rej['synthetic']['accepted_rate']:.0%} of synthetic "
        "patterns accepted) but **not** look-alike photos: many trucks, ships, birds and other animals are still "
        "accepted as one of the four classes. Treat in-scope verdicts on similar-looking photos with caution."
    )

    st.markdown("**Ablations** (hybrid unless stated; mean ± std over seeds)")
    qubits = [m for m in models if m["group"] in ("main", "qubits") and m["kind"] in ("hybrid", "classical_matched")
              and m["n_layers"] == config.QUANTUM_DEFAULT["n_layers"] and m["encoding"] == config.QUANTUM_DEFAULT["encoding"]
              and m["entangler"] == config.QUANTUM_DEFAULT["entangler"]]
    if len(qubits) > 2:
        st.plotly_chart(charts.ablation_chart(qubits, "n_qubits", "Qubits"), theme=None,
                        config={"displayModeBar": False}, alt="Accuracy by number of qubits, hybrid vs classical")
    abl = [m for m in models if m["group"] in ("layers", "encoding", "entangler", "qubits") and m["kind"] == "hybrid"]
    default_hybrid = next((m for m in main if m["kind"] == "hybrid"), None)
    if abl and default_hybrid:
        rows = [default_hybrid] + abl
        st.dataframe(
            {
                "Varied": ["(default)"] + [m["group"] for m in abl],
                "Qubits": [m["n_qubits"] for m in rows],
                "Layers": [m["n_layers"] for m in rows],
                "Encoding": [m["encoding"] for m in rows],
                "Entangler": [m["entangler"] for m in rows],
                "Test accuracy": [fmt(m, "test_acc") for m in rows],
                "Circuit params": [m["params_middle"] for m in rows],
                "Total params": [m["params_total"] for m in rows],
            },
            hide_index=True,
            alt="Ablation results for the hybrid model",
        )
        st.caption(
            "Read with care: **amplitude** encoding feeds 2ⁿ projected features into the circuit (16 for 4 qubits) and "
            "so has about 4× the total parameters of the angle-encoded models; its result is not a like-for-like "
            "comparison. At **2 qubits** the classical twin fell into a 2-class local minimum on 2 of 3 seeds, so the "
            "hybrid's lead there reflects a fragile baseline, not a quantum advantage. Hybrid results vary strongly "
            "between seeds (see the ± values)."
        )

    bench_path = config.QUANTUM_OUTPUT_DIR / "benchmark.json"
    if bench_path.exists():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        st.markdown("**Cost of simulation** · from `scripts/benchmark_quantum.py`")
        st.plotly_chart(charts.cost_chart(bench["rows"]), theme=None, config={"displayModeBar": False},
                        alt="Training-step time by number of qubits, hybrid vs classical")
        st.caption(
            f"Median of {bench['rows'][0]['train_step_batch64']['repeats']} timed steps (error bars: interquartile range), "
            f"measured {bench['created'][:10]}. The simulated state vector doubles with every qubit. At these small "
            "sizes fixed per-gate overhead still dominates, so measured time grows more slowly at first and then "
            "speeds up; the classical twin stays under a millisecond. Training wall-clock times are not shown, "
            "because this laptop entered standby during training."
        )
    else:
        st.caption("Run `python scripts/benchmark_quantum.py` to measure how simulation cost grows with qubits.")

    hybrid_name = default_hybrid["model"] if default_hybrid else None
    details = s["main_seed_details"].get(hybrid_name)
    if details:
        cal = details["calibration"]
        st.markdown(f"**Hybrid model, seed {s['checkpoint']['seed']}** (the checkpoint the app uses)")
        left, right_col = st.columns(2)
        left.plotly_chart(
            charts.reliability_diagram(cal["uncalibrated"]["bins"], cal["calibrated"]["bins"]),
            theme=None, config={"displayModeBar": False}, alt="Reliability diagram of the hybrid model",
        )
        right_col.plotly_chart(
            charts.confusion_heatmap(details["confusion_matrix"], s["dataset"]["classes"]).update_layout(height=360),
            theme=None, config={"displayModeBar": False}, alt="Confusion matrix of the hybrid model",
        )
        st.caption(
            f"ECE {cal['uncalibrated']['ece']:.4f} → {cal['calibrated']['ece']:.4f} after temperature scaling "
            f"(T = {cal['temperature']:.3f}). Confusion classes: "
            + ", ".join(f"{i} = {c}" for i, c in enumerate(s["dataset"]["classes"]))
        )
    st.caption(
        f"Backbone: {s['backbone']['ms_per_image_single']:.0f} ms per image (single), "
        f"{s['backbone']['ms_per_image_batched_extraction']:.1f} ms batched. Simulator: {s['training']['simulator']}."
    )


# ---------------------------------------------------------------- auto routing


def open_mode(key: str) -> None:
    st.session_state.mode = key


def run_auto() -> None:
    labels, _ = build_candidates(packs, config.ALL_PACKS_KEY, [], False)
    loaders = {
        "clip": get_clip,
        "detector": get_detector,
        "ocr": lambda: get_ocr(("en",)),
        "traffic": get_traffic,
        "quantum": get_quantum,
    }
    with st.status("Checking the image with every engine…", expanded=True) as status_box:
        st.write(":material/check: Image validated")
        res = run_probes(prepared.working, loaders, labels, progress=lambda m: st.write(f":material/hourglass_top: {m}"))
        n = len(res.suggested)
        status_box.update(
            label=f"{n} analys{'is' if n == 1 else 'es'} suggested · {res.latency_ms:.0f} ms",
            state="complete",
            expanded=False,
        )
    st.session_state.result = (signature, res)


def best_sign(p):
    accepted = [(box, r) for box, r in p.traffic_crops if r.accepted]
    if accepted:
        box, r = max(accepted, key=lambda br: br[1].confidence)
        return r, prepared.working.crop(box)
    return p.traffic_full, prepared.working


def render_auto(res: AutoResult) -> None:
    p = res.probes
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(f"{len(res.suggested)} suggested", icon=":material/auto_awesome:", color="violet")
        ui.model_badge("Auto router (rules in config.py)")
        st.caption(f"{res.latency_ms:.0f} ms")
    for note in res.warnings:
        st.info(note, icon=":material/info:")

    for d in res.suggested:
        m = config.MODES_BY_KEY[d.mode]
        with st.container(border=True, key=f"qv_card_route_{d.mode}"):
            text, action = st.columns([4, 1], vertical_alignment="center")
            text.markdown(f":material/{m.icon}: **{m.label}**  \n" + " ".join(d.reasons))
            action.button("Open", key=f"open_{d.mode}", icon=":material/open_in_new:", on_click=open_mode,
                          args=(d.mode,), help=f"Switch to {m.label} mode to change its settings.", width="stretch")

    renderers = {
        "ocr": lambda: render_ocr(p.ocr),
        "detection": lambda: render_detection(p.detections),
        "general": lambda: render_recognition(p.clip),
        "traffic": lambda: render_traffic(*best_sign(p)),
        "quantum": lambda: render_quantum(p.quantum),
    }
    for i, d in enumerate(res.suggested):
        m = config.MODES_BY_KEY[d.mode]
        with st.expander(f"{m.label} result", icon=f":material/{m.icon}:", expanded=i == 0):
            renderers[d.mode]()

    others = [d for d in res.decisions if not d.suggested]
    if others:
        with st.expander(f"Not suggested ({len(others)})", icon=":material/do_not_disturb_on:"):
            for d in others:
                st.markdown(f"**{config.MODES_BY_KEY[d.mode].label}:** " + " ".join(d.reasons))
    st.caption("Open any mode to run it with your own settings, even if Auto did not suggest it.")


def render_auto_details(res: AutoResult) -> None:
    p = res.probes
    with ui.card("probes", "Checks run", "checklist"):
        names = {"general": "Scene (CLIP)", "detection": "Objects (detector)", "ocr": "Text (English OCR)",
                 "traffic": "Traffic sign", "quantum": "Hybrid quantum"}
        st.dataframe(
            {
                "Check": [names[k] for k in names],
                "Status": ["skipped: " + p.skipped[k] if k in p.skipped else "ran" for k in names],
                "Time (ms)": [round(p.timings_ms.get(k, 0)) for k in names],
            },
            hide_index=True,
            alt="Each probe, whether it ran, and how long it took",
        )
        st.caption("The first run also loads every model, so it is much slower than later runs.")


def render_engine_evaluation() -> None:
    """Phase 9 results for the pretrained engines, from outputs/evaluation/*.json."""
    folder = config.EVALUATION_OUTPUT_DIR

    def load(name: str):
        path = folder / f"{name}.json"
        return read_eval("evaluation", path.name, path.stat().st_mtime)[0] if path.exists() else None

    det, clip_r, ocr_r, route = load("detection"), load("clip"), load("ocr"), load("routing")
    if not any((det, clip_r, ocr_r, route)):
        return
    st.subheader("Pretrained engines on benchmark data", icon=":material/fact_check:")
    cols = st.columns(4)
    if det:
        cols[0].metric("Detector mAP (COCO)", f"{det['coco_metrics']['AP']:.3f}",
                       help=f"{det['data']}. torchvision publishes {det['published_reference']['AP']:.3f} for these weights.")
    if clip_r:
        cols[1].metric("CLIP CIFAR-10 zero-shot", f"{clip_r['cifar10_zero_shot']['top1_accuracy']:.1%}",
                       help=f"Published: {clip_r['cifar10_zero_shot']['published_reference']['top1_accuracy']:.1%} "
                            f"({clip_r['cifar10_zero_shot']['published_reference']['source']}).")
        cols[2].metric("CLIP on COCO photos (hit rate)", f"{clip_r['coco80']['hit_rate']:.1%}", help=clip_r["coco80"]["metric"])
    if route:
        cols[3].metric("Stop-sign photos routed to Traffic", f"{route['traffic']['coco_stop_sign_photos']['suggested_rate']:.0%}",
                       help=route["traffic"]["note"])
    if ocr_r:
        st.dataframe(
            {
                "Language": [r["lang"] + (" (handwriting-style font)" if r["style"] != "print" else "") for r in ocr_r["by_language"]],
                "Mean character error rate": [round(r["mean_cer"], 3) for r in ocr_r["by_language"]],
                "Lines read exactly": [f"{r['exact_rate']:.0%}" for r in ocr_r["by_language"]],
            },
            hide_index=True,
            width="stretch",
        )
    st.caption(
        "From `python evaluate.py` (COCO val2017 from the official host; CIFAR-10 test; OCR on rendered text, "
        "6 conditions and 3 preprocessing settings pooled). The full tables, threshold checks and caveats are in "
        "`outputs/evaluation/report.md` and `LIMITATIONS.md`."
    )


def render_latency_evaluation() -> None:
    b, _ = read_eval("benchmarks", "latency.json", (config.BENCHMARK_OUTPUT_DIR / "latency.json").stat().st_mtime)
    st.subheader("Speed on this computer (CPU)", icon=":material/speed:")
    timed = [r for r in b["rows"] if "warm" in r]
    st.dataframe(
        {
            "Engine": [r["engine"] for r in timed],
            "Input": [r["input"] for r in timed],
            "First load (ms)": [round(r["cold_load_ms"]) if "cold_load_ms" in r else None for r in timed],
            "Median per image (ms)": [round(r["warm"]["median_ms"], 1) for r in timed],
            "IQR (ms)": [f"{r['warm']['iqr_ms'][0]:.1f}–{r['warm']['iqr_ms'][1]:.1f}" for r in timed],
            "Runs": [r["warm"]["repeats"] for r in timed],
        },
        hide_index=True,
        width="stretch",
    )
    skipped = [f"{r['engine']} ({r['skipped']})" for r in b["rows"] if "skipped" in r]
    m = b["machine"]
    st.caption(
        f"From `scripts/benchmark.py`, measured {b['created'][:10]} on {m['processor'] or m['platform']} with "
        f"{m['torch_threads']} PyTorch threads. Synthetic inputs: detector and OCR time grows with the number of "
        "objects or text lines, so real photos can be slower. First load reads weights from the disk cache "
        "(downloads are not included)." + (f" Skipped: {'; '.join(skipped)}." if skipped else "")
    )


def render_evaluation() -> None:
    files = sorted(
        [p for p in config.OUTPUTS_DIR.glob("**/*") if p.suffix in (".json", ".csv")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ) if config.OUTPUTS_DIR.exists() else []
    if not files:
        ui.empty_state(
            "eval",
            "analytics",
            "No evaluation results yet",
            "Run the training and evaluation scripts (phases 6, 7 and 9). "
            "They write JSON/CSV to outputs/, and this tab reads only those files.",
        )
        return
    if (config.QUANTUM_OUTPUT_DIR / "summary.json").exists():
        try:
            render_quantum_evaluation()
        except (KeyError, ValueError, TypeError, OSError) as err:
            ui.error_card(
                "Could not read quantum results",
                f"outputs/quantum/summary.json is incomplete or from an older version ({type(err).__name__}: {err}).",
                "Re-run: python training/train_quantum.py",
            )
    if (config.GTSRB_OUTPUT_DIR / "metrics.json").exists():
        try:
            render_gtsrb_evaluation()
        except (KeyError, ValueError, TypeError, OSError) as err:
            ui.error_card(
                "Could not read GTSRB results",
                f"outputs/gtsrb/metrics.json is incomplete or from an older version ({type(err).__name__}: {err}).",
                "Re-run: python training/train_gtsrb.py",
            )
    try:
        render_engine_evaluation()
    except (KeyError, ValueError, TypeError, OSError) as err:
        ui.error_card(
            "Could not read engine evaluation results",
            f"A file in outputs/evaluation/ is incomplete or from an older version ({type(err).__name__}: {err}).",
            "Re-run: python evaluate.py",
        )
    if (config.BENCHMARK_OUTPUT_DIR / "latency.json").exists():
        try:
            render_latency_evaluation()
        except (KeyError, ValueError, TypeError, OSError) as err:
            ui.error_card(
                "Could not read latency results",
                f"outputs/benchmarks/latency.json is incomplete or from an older version ({type(err).__name__}: {err}).",
                "Re-run: python scripts/benchmark.py",
            )
    st.markdown("**Result files**")
    st.dataframe(
        {
            "File": [str(p.relative_to(config.OUTPUTS_DIR)) for p in files],
            "Modified": [datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M") for p in files],
        },
        hide_index=True,
        alt="Evaluation files found in outputs",
    )


# ---------------------------------------------------------------- layout: right column
RUNNERS = {
    "auto": run_auto,
    "general": run_general,
    "detection": run_detection,
    "ocr": run_ocr,
    "traffic": run_traffic,
    "quantum": run_quantum,
}

with right:
    tab_results, tab_details, tab_model, tab_eval = st.tabs(
        [
            ":material/insights: Results",
            ":material/list_alt: Details",
            ":material/memory: Model info",
            ":material/analytics: Evaluation",
        ],
        key="main_tabs",
        on_change="rerun",  # lets the Evaluation tab render only while it is open
    )

    with tab_results:
        if prepared is None:
            ui.empty_state(
                "results",
                "upload_file",
                "No image yet",
                "Upload an image, take a photo, or capture a frame from the live camera on the left.",
            )
        else:
            clicked = st.button(
                f"Analyze with {mode.label}",
                key="qv_primary_analyze",
                icon=":material/play_arrow:",
                type="primary",
                disabled=not mode.implemented,
                width="stretch",
            )
            if not mode.implemented:
                ui.empty_state(
                    "mode_pending",
                    mode.icon,
                    f"{mode.label} is not built yet",
                    f"It will be implemented in phase {mode.phase} ({mode.engine}). "
                    "No results are shown until a real model produces them.",
                )
            else:
                if clicked and mode.key in RUNNERS:
                    RUNNERS[mode.key]()
                    stored = st.session_state.result
                    result = stored[1] if stored and stored[0] == signature else None
                if isinstance(result, RecognitionResult):
                    render_recognition(result)
                elif isinstance(result, RawDetections):
                    render_detection(result)
                elif isinstance(result, RawOCR):
                    render_ocr(result)
                elif isinstance(result, TrafficSignResult):
                    render_traffic(result, crop_box(prepared.working, settings["crop"]))
                elif isinstance(result, QuantumResult):
                    render_quantum(result)
                elif isinstance(result, AutoResult):
                    render_auto(result)
                elif stored is not None:
                    st.caption(":material/sync: The image, mode or settings changed. Click Analyze to update the result.")

    with tab_details:
        if prepared is None:
            ui.empty_state(
                "details", "list_alt", "Nothing to inspect", "Image checks appear after an upload."
            )
        else:
            if isinstance(result, RecognitionResult):
                with ui.card("candidates", "All candidates", "format_list_numbered"):
                    st.dataframe(
                        {
                            "Label": [s.label for s in result.all_scores],
                            "Relative match score": [s.score for s in result.all_scores],
                            "Cosine similarity": [s.cosine for s in result.all_scores],
                        },
                        column_config={
                            "Relative match score": st.column_config.ProgressColumn(
                                format="percent", min_value=0.0, max_value=1.0
                            ),
                            "Cosine similarity": st.column_config.NumberColumn(format="%.3f"),
                        },
                        hide_index=True,
                        height=280,
                        alt="Every candidate label with its score",
                    )
                    t = result.timings_ms
                    st.caption(
                        f"Text embeddings {t['text_embeddings']:.0f} ms"
                        f"{' (cache hit)' if result.text_cache_hit else ' (computed and cached)'} · "
                        f"image {t['image_embedding']:.0f} ms · scoring {t['scoring']:.1f} ms  \n"
                        f"Views averaged: {', '.join(result.tta_views)}  \n"
                        f"Prompt templates ({len(result.templates)}): "
                        + " · ".join(f"`{tpl}`" for tpl in result.templates)
                    )
            elif isinstance(result, RawDetections):
                render_detection_details(result)
            elif isinstance(result, RawOCR):
                render_ocr_details(result)
            elif isinstance(result, QuantumResult):
                render_quantum_details(result)
            elif isinstance(result, AutoResult):
                render_auto_details(result)
            q, meta = prepared.quality, prepared.meta
            with ui.card("quality", "Image checks", "fact_check"):
                with st.container(horizontal=True):
                    ui.metric_card(
                        "Contrast (std)",
                        f"{q.contrast_std:.1f}",
                        help=f"Grayscale std-dev. Below {config.BLANK_STD_THRESHOLD} is treated as blank.",
                    )
                    ui.metric_card(
                        "Sharpness",
                        f"{q.sharpness:.0f}",
                        help=(
                            "Variance of the Laplacian on a "
                            f"{config.QUALITY_ANALYSIS_SIZE}px copy. Below "
                            f"{config.BLUR_LAPLACIAN_THRESHOLD:.0f} is treated as blurry."
                        ),
                    )
                    ui.metric_card("Checked in", f"{prepared.latency_ms:.0f} ms")
                st.table(
                    {
                        "Check": ["Blank / uniform", "Blurry", "Very small", "Transparency", "Frames"],
                        "Result": [
                            "yes" if q.is_blank else "no",
                            "yes" if q.is_blurry else "no",
                            "yes" if q.is_tiny else "no",
                            "flattened onto white" if meta.had_alpha else "none",
                            str(meta.frames),
                        ],
                    },
                    alt="Image quality checks",
                )
                st.caption(
                    f"Model input copy: {meta.working_size[0]}×{meta.working_size[1]} · "
                    f"original mode {meta.original_mode} · SHA-256 {meta.sha256[:12]}…  \n"
                    "Thresholds are heuristics and have not been tuned on a benchmark yet."
                )

    with tab_model:
        with ui.card("mode_info", mode.label, mode.icon):
            st.markdown(f"**Engine:** {mode.engine}")
            st.markdown(mode.summary)
            if mode.key == "general":
                st.markdown(
                    f"""
**Model:** [`{config.CLIP_MODEL_ID}`](https://huggingface.co/{config.CLIP_MODEL_ID}), pinned to commit `{config.CLIP_REVISION[:8]}` (Hugging Face's automated safetensors conversion of OpenAI's weights, PR #66). Code licence MIT; see the model card for intended use.

**How it works:** the image and each candidate label are embedded into the same space. Each label's text embedding is the average over {len(config.CLIP_TEMPLATES)} prompt templates (prompt ensembling). Scores are a softmax over cosine similarities, so they only rank the candidates you gave it.

**Confidence rules** (from `config.py`):
- **Unreliable**: top match is the catch-all, *or* top cosine < {config.CLIP_UNRELIABLE_MAX_COSINE}, *or* top score < {config.CLIP_UNRELIABLE_TOP_SCORE:.0%}, *or* entropy > {config.CLIP_UNRELIABLE_ENTROPY}
- **High**: top score ≥ {config.CLIP_HIGH_TOP_SCORE:.0%} and margin ≥ {config.CLIP_HIGH_MARGIN}
- **Medium**: top score ≥ {config.CLIP_MEDIUM_TOP_SCORE:.0%} and margin ≥ {config.CLIP_MEDIUM_MARGIN}
- **Low**: everything else

These are heuristics, not calibrated probabilities.

**Limitations:** it can only choose among the candidates. It is weak at counting, reading text, and fine-grained species. It reflects biases in its web-scale training data. Never use it to identify people.
"""
                )
            elif mode.key == "detection":
                st.markdown(
                    f"""
**Model:** torchvision `fasterrcnn_mobilenet_v3_large_fpn` with `COCO_V1` weights from download.pytorch.org (torchvision code: BSD-3-Clause; trained on COCO 2017, annotations CC BY 4.0).
Published COCO val2017 box mAP: **{config.DETECTOR_PUBLISHED_MAP}** (torchvision's figure, not measured by this project). Chosen for CPU speed over accuracy.

**How it works:** a MobileNetV3 backbone with a feature pyramid proposes regions; each region gets a class from the 80 COCO categories plus a box and a score. Overlapping boxes of the same class are merged with non-maximum suppression (NMS).

**Scores** are the detector's per-box class scores. They are not calibrated probabilities.

**Limitations:** only the 80 COCO classes can ever be returned. Anything else is either missed or mislabelled as the nearest COCO class (in testing, abstract art came back as "scissors" and "cup"). It is not a crowd counter, since overlapping people are often missed. Small, distant objects are often missed. It detects *person* only and never identifies anyone.
"""
                )
            elif mode.key == "ocr":
                broken = "".join(
                    f"\n- **{config.OCR_SCRIPTS[k][0]}: unavailable.** {why}" for k, why in config.OCR_BROKEN_SCRIPTS.items()
                )
                st.markdown(
                    f"""
**Engine:** [EasyOCR](https://github.com/JaidedAI/EasyOCR) (Apache-2.0). A CRAFT text detector finds text regions, then a script-specific recognizer reads each line. Models download from EasyOCR's GitHub releases into `~/.EasyOCR/model` and then work offline.

**Language rules** (checked against the installed EasyOCR source):
- English alone, or English plus **one** Indian script.
- Hindi and Marathi share the Devanagari model and can be read together.
- Kannada, Telugu and Tamil each have their own model and cannot be mixed with each other.{broken}

**Safety:** EasyOCR loads its weights with `torch.load(weights_only=False)`. Before EasyOCR touches a file, this app checks it against EasyOCR's published MD5 and proves it loads with `weights_only=True`, which refuses embedded code.

**Confidence** is EasyOCR's own recognition score. It is not calibrated: wrong words can still score high, especially in handwriting.

**Limitations:** made for printed text. Handwriting (especially Indian scripts), stylised fonts, curved text, very small text and low-contrast photos are unreliable. Reading order is rebuilt from box positions and can be wrong for multi-column layouts.
"""
                )
            elif mode.key == "traffic":
                src = config.GTSRB_SOURCE
                st.markdown(
                    f"""
**Model:** `TrafficSignNet`, a small CNN trained from scratch in this project (3 convolution blocks, 48×48 input, about 1.5 M parameters). Training script: `training/train_gtsrb.py`.

**Data:** GTSRB, the German Traffic Sign Recognition Benchmark (43 classes; Stallkamp et al., 2012). The official server was unreachable, so the data comes from the Hugging Face mirror [`{src['repo']}`](https://huggingface.co/datasets/{src['repo']}), pinned to commit `{src['revision'][:8]}`. Its split sizes match torchvision's GTSRB exactly. The mirror is unofficial.

**Confidence** is temperature-scaled on held-out validation data. **Rejection** marks an image *unsupported* if the calibrated confidence is too low, *or* if its features are far from the training average of the predicted class. Both thresholds come from validation data.

**Limitations:** classifies a single, tightly cropped sign only. It cannot find signs in a street scene. Trained on German signs, so Indian signs may look similar but differ. Augmentation never flips images, because flipping changes meaning (keep left/right). Results on the Evaluation tab come from the saved test run.
"""
                )
            elif mode.key == "auto":
                agree = "; ".join(f"{k} ← {', '.join(v)}" for k, v in config.ROUTER_QUANTUM_CLIP_AGREEMENT.items())
                st.markdown(
                    f"""
**How Auto decides** (heuristic rules; thresholds in `config.py`). Every check reuses a real engine, so its output *is* the result shown.

- **OCR**: English OCR on a copy at most {config.ROUTER_OCR_MAX_SIDE}px finds ≥ {config.ROUTER_OCR_MIN_CHARS} characters with confidence ≥ {config.ROUTER_OCR_MIN_CONFIDENCE}; *or* detected text regions (at least {config.ROUTER_TEXT_REGION_MIN_FRAGMENTS}) cover ≥ {config.ROUTER_TEXT_REGION_MIN_AREA:.0%} of the image (likely another script or handwriting).
- **Object detection**: at score ≥ {config.ROUTER_DETECTION_SCORE}, any person, vehicle or animal, or ≥ {config.ROUTER_DETECTION_MIN_OTHER_OBJECTS} other objects.
- **General recognition**: CLIP over all label packs is not *Unreliable*.
- **Traffic sign**: a detected stop sign, cropped with {config.ROUTER_SIGN_CROP_MARGIN:.0%} margin, is accepted by the GTSRB model; or the whole image is.
- **Hybrid quantum**: the hybrid model accepts the image *and* CLIP's top label agrees ({agree}). The hybrid model alone accepts too many look-alike photos.

Unsupported results are never shown as answers. Rejected or unreliable checks appear under *Not suggested* with the reason. The thresholds for text regions and CLIP similarity came from small samples and are re-checked in phase 9.
"""
                )
            elif mode.key == "quantum":
                d = config.QUANTUM_DEFAULT
                st.markdown(
                    f"""
**Pipeline:** image → ResNet18 (ImageNet weights, frozen) → 512 features → standardise → Linear → tanh·π → AngleEmbedding on {d['n_qubits']} qubits → {d['n_layers']} × StronglyEntanglingLayers → ⟨Z⟩ per qubit → Linear → 4 logits → temperature-scaled probabilities.

**Task:** {config.QUANTUM_DATASET}: {', '.join(config.QUANTUM_CLASSES)}. The official server was too slow, so the data comes from the Hugging Face copy [`{config.CIFAR_SOURCE['repo']}`](https://huggingface.co/datasets/{config.CIFAR_SOURCE['repo']}), pinned to commit `{config.CIFAR_SOURCE['revision'][:8]}`, with the official 50,000 / 10,000 split.

**Simulator:** PennyLane `default.qubit` with exact backprop gradients on the CPU. **There is no quantum speed-up**: simulating n qubits costs about 2ⁿ memory and time, so the quantum layer is slower than a classical layer of the same size. It is here as a research and learning component.

**Fair comparison:** the same cached features, splits and seeds train (1) a classical head whose middle layer has about the same parameter count as the circuit, (2) the same head with no middle layer, and (3) a linear probe on all 512 features. If the quantum model does not win, the Evaluation tab says so.

**Confidence** is temperature-scaled on validation data. Images far from all four classes, or with low confidence, are reported as **out of scope** instead of being forced into a class.

**Code reuse:** the `legacy` entangler in the ablations is the circuit from your original `Quantum Vision/model.py` (RX, RZ per qubit + CNOT ring).
"""
                )
            else:
                st.caption(f"Status: planned for phase {mode.phase}.")

    with tab_eval:
        if tab_eval.open:  # charts are built only while this tab is showing
            render_evaluation()
