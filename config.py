"""Central configuration for QVision AI.

Every tunable number lives here so the UI, tests and docs read the same values.
Thresholds marked "heuristic" are starting points, not tuned results.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent

# Optional local settings (see .env.example). Real environment variables win over the file.
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT_DIR / ".env", override=False)
except ImportError:
    pass
DATA_DIR = ROOT_DIR / "data"
LABELS_DIR = DATA_DIR / "labels"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

# ---------------------------------------------------------------- branding
APP_NAME = "QVision AI"
APP_TAGLINE = (
    "Hybrid quantum image intelligence: open-vocabulary recognition, "
    "multilingual OCR and a CNN–quantum classifier, with honest confidence."
)
ENGINE_BADGES = ("CLIP", "EasyOCR", "PennyLane")

# ---------------------------------------------------------------- uploads
ALLOWED_EXTENSIONS = ("png", "jpg", "jpeg", "webp")
# Pillow format name -> canonical format. MPO is the multi-picture JPEG many phones write.
ALLOWED_PIL_FORMATS = {"PNG": "PNG", "JPEG": "JPEG", "MPO": "JPEG", "WEBP": "WEBP"}
EXTENSION_TO_FORMAT = {"png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP"}

MAX_UPLOAD_MB = 10  # keep in sync with .streamlit/config.toml server.maxUploadSize
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_PIXELS = 36_000_000  # checked from the header, before decoding (decompression-bomb guard)
MAX_WORKING_DIMENSION = 2048  # models receive a copy capped at this longest side
MIN_DIMENSION = 32  # below this, results are flagged as unreliable

# ---------------------------------------------------------------- image quality (heuristic)
QUALITY_ANALYSIS_SIZE = 512  # longest side of the grayscale copy used for quality checks
BLANK_STD_THRESHOLD = 4.0  # grayscale std-dev (0-255) below this = near-uniform image
BLUR_LAPLACIAN_THRESHOLD = 60.0  # variance of Laplacian below this = likely blurry

# ---------------------------------------------------------------- runtime
# None = PyTorch default (all physical cores). Set QVISION_TORCH_THREADS to leave cores free.
TORCH_NUM_THREADS: int | None = int(os.environ["QVISION_TORCH_THREADS"]) if os.environ.get("QVISION_TORCH_THREADS") else None

# ---------------------------------------------------------------- CLIP (general recognition)
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
# The repo's main branch has only pickle weights (pytorch_model.bin). This pinned
# commit is Hugging Face's automated safetensors conversion (PR #66 by SFconvertbot),
# which is main plus model.safetensors. Pinning keeps loads reproducible and offline-safe.
CLIP_REVISION = "c237dc49a33fc61debc9276459120b7eac67e7ef"
CLIP_DISPLAY_NAME = "CLIP ViT-B/32"
CLIP_DOWNLOAD_SIZE = "~600 MB"
CACHE_DIR = ROOT_DIR / "cache"  # precomputed text embeddings (safe to delete)

# Prompt ensembling: each label's text embedding is the mean over these templates.
CLIP_TEMPLATES = (
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "a blurry photo of a {}.",
    "a photo of the {}.",
    "a bright photo of a {}.",
    "a cropped photo of a {}.",
    "an illustration of a {}.",
    "a low resolution photo of a {}.",
)
# Catch-all rejection option. Its prompts are averaged into one candidate.
CLIP_REJECT_LABEL = "something else (not in the list)"
CLIP_REJECT_PROMPTS = (
    "a photo of something else.",
    "a photo of an unrelated object.",
    "a photo of an unknown thing.",
)
ALL_PACKS_KEY = "__all__"
MAX_CUSTOM_LABELS = 100
DEFAULT_TOP_K = 5

# Uncertainty rules (heuristic, NOT calibrated probabilities).
# score   = softmax over the candidate list ("relative match score")
# margin  = top-1 score minus top-2 score
# entropy = Shannon entropy / log(K), 0 = all mass on one label, 1 = uniform
# cosine  = raw image-text cosine similarity of the top label
# Below this, no candidate matches the image well. Phase 3 picked it from ~20 manual runs.
# Phase 9 check (outputs/evaluation/clip.json): 300 animal photos vs the Vehicles pack (no right
# answer) fall below it 94% of the time, 300 vehicle photos only 9.3%; COCO photos below it were
# right 58.9% of the time vs 88.5% above. Kept. It does not catch synthetic patterns (0%).
CLIP_UNRELIABLE_MAX_COSINE = 0.24
CLIP_UNRELIABLE_TOP_SCORE = 0.20
CLIP_UNRELIABLE_ENTROPY = 0.85
CLIP_HIGH_TOP_SCORE = 0.70
CLIP_HIGH_MARGIN = 0.40
CLIP_MEDIUM_TOP_SCORE = 0.45
CLIP_MEDIUM_MARGIN = 0.15

# ---------------------------------------------------------------- object detection
DETECTOR_DISPLAY_NAME = "Faster R-CNN MobileNetV3-Large FPN"
DETECTOR_DOWNLOAD_SIZE = "~74 MB"
DETECTOR_PUBLISHED_MAP = 32.8  # torchvision's published COCO val2017 box mAP for these weights
# The model runs once with permissive settings; the sliders then filter the
# cached raw boxes instantly, without re-running the network.
DETECTOR_RAW_SCORE_THRESH = 0.05
DETECTOR_RAW_NMS_IOU = 0.9
DETECTOR_MAX_DETECTIONS = 100
DETECTOR_DEFAULT_SCORE = 0.50
DETECTOR_DEFAULT_IOU = 0.50
# Box colours: assigned to classes in order of count within an image; any
# class beyond the palette is drawn in neutral gray (its label chip still names it).
DETECTOR_BOX_COLORS = (
    "#7C5CFF", "#22D3EE", "#34D399", "#FBBF24", "#F87171",
    "#F472B6", "#A3E635", "#60A5FA", "#FB923C", "#C084FC",
)
DETECTOR_OTHER_COLOR = "#94A3B8"

# ---------------------------------------------------------------- OCR (EasyOCR)
OCR_DISPLAY_NAME = "EasyOCR"
OCR_LANGUAGES = {"en": "English", "hi": "Hindi", "mr": "Marathi", "kn": "Kannada", "te": "Telugu", "ta": "Tamil"}
# Script groups, verified against the EasyOCR 1.7.2 source (Reader.__init__):
# each Indian script has its own recognizer and can be combined with English only;
# Hindi and Marathi share the Devanagari recognizer. Values: (label, languages, (generation, model key)).
OCR_SCRIPTS = {
    "latin": ("English", ("en",), ("gen2", "english_g2")),
    "devanagari": ("Devanagari: Hindi, Marathi", ("hi", "mr"), ("gen1", "devanagari_g1")),
    "kannada": ("Kannada", ("kn",), ("gen2", "kannada_g2")),
    "telugu": ("Telugu", ("te",), ("gen2", "telugu_g2")),
    "tamil": ("Tamil", ("ta",), ("gen1", "tamil_g1")),
}
# Scripts that fail with the installed EasyOCR. Verified 2026-10-28 on 1.7.2 (latest on PyPI):
# the bundled Tamil character list has 126 characters (127 classes) but tamil.pth has
# 143 output classes, so Reader() raises a size-mismatch error. Patching the list would
# mean guessing the character order, which could silently produce wrong text.
OCR_BROKEN_SCRIPTS = {
    "tamil": "EasyOCR 1.7.2's Tamil model does not match its own character list (143 vs 127 "
    "classes), so it cannot load. Disabled until EasyOCR fixes it.",
}
OCR_DETECTOR_KEY = "craft"
# Download sizes measured on 2026-10-28 (MB on disk after unzip).
OCR_MODEL_SIZES_MB = {
    "craft_mlt_25k.pth": 79,
    "english_g2.pth": 14,
    "devanagari.pth": 205,
    "kannada.pth": 15,
    "telugu.pth": 15,
    "tamil.pth": 205,
}
OCR_READER_CACHE_SIZE = 3  # readers kept in memory, keyed by language tuple
OCR_DEFAULT_MIN_CONFIDENCE = 0.30
OCR_LOW_CONFIDENCE_MEAN = 0.50  # below this mean confidence, show the handwriting/quality caveat
OCR_UPSCALE_MIN_SIDE = 1000  # "upscale small text" doubles images whose shorter side is below this
OCR_UPSCALE_FACTOR = 2.0
OCR_MAX_DESKEW_DEG = 15.0  # larger estimated angles are ignored as unreliable
OCR_MIN_DESKEW_DEG = 0.5  # smaller angles are not worth rotating for

# ---------------------------------------------------------------- traffic signs (GTSRB)
GTSRB_DIR = DATA_DIR / "gtsrb"
GTSRB_CLASSES_FILE = DATA_DIR / "gtsrb_classes.json"
# The official server (sid.erda.dk) was unreachable on 2026-10-28, so the user chose
# this unofficial Hugging Face mirror. Its split sizes match torchvision's GTSRB
# exactly (26,640 train / 12,630 test). Pinned to a commit so the data cannot change.
GTSRB_SOURCE = {
    "repo": "tanganke/gtsrb",
    "revision": "ea889fff70dda7b09e94a4b207dded438deca549",
    "files": {"train": "data/train-00000-of-00001.parquet", "test": "data/test-00000-of-00001.parquet"},
    "expected_counts": {"train": 26640, "test": 12630},
    "note": "Unofficial mirror of the GTSRB benchmark (Stallkamp et al., 2012); official host unreachable.",
}
GTSRB_IMAGE_SIZE = 48
GTSRB_VAL_FRACTION = 0.15
GTSRB_VAL_BLOCK = 30  # hold out contiguous blocks of this many images (see training/datasets.py)
GTSRB_CHECKPOINT = MODELS_DIR / "gtsrb_cnn.pt"
GTSRB_OUTPUT_DIR = OUTPUTS_DIR / "gtsrb"
BENCHMARK_OUTPUT_DIR = OUTPUTS_DIR / "benchmarks"
EVALUATION_OUTPUT_DIR = OUTPUTS_DIR / "evaluation"

# Large evaluation-only data (COCO val2017, ~1 GB) lives outside the project so it is
# not synced by OneDrive. Override with the QVISION_EVAL_DATA environment variable.
EVAL_DATA_DIR = Path(os.environ.get("QVISION_EVAL_DATA", Path.home() / ".cache" / "qvision"))
COCO_SOURCE = {
    "images": ("http://images.cocodataset.org/zips/val2017.zip", "val2017.zip"),
    "annotations": ("http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                    "annotations_trainval2017.zip"),
    "annotations_member": "annotations/instances_val2017.json",
    "license": "Annotations CC BY 4.0; images from Flickr under their own licences (cocodataset.org/#termsofuse)",
}
GTSRB_TARGET_VAL_ACCEPT = 0.95  # rejection thresholds keep this fraction of in-distribution validation images

# ---------------------------------------------------------------- hybrid quantum (CIFAR-10 subset)
QUANTUM_DATASET = "CIFAR-10 (4-class subset)"
QUANTUM_CLASSES = ("airplane", "automobile", "cat", "dog")
CIFAR_DIR = DATA_DIR / "cifar10"
# The official server (cs.toronto.edu) ran at ~15 KB/s on 2026-10-28, so the user chose
# the standard Hugging Face copy (organisation "University of Toronto Computer Science",
# not verified). Official 50,000 / 10,000 split and class order. Pinned to a commit.
CIFAR_SOURCE = {
    "repo": "uoft-cs/cifar10",
    "revision": "0b2714987fa478483af9968de7c934580d0bb9a2",
    "files": {"train": "plain_text/train-00000-of-00001.parquet", "test": "plain_text/test-00000-of-00001.parquet"},
    "expected_counts": {"train": 50000, "test": 10000},
    "classes": ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"),
    "note": "Hugging Face copy of CIFAR-10 (Krizhevsky, 2009); official host too slow at the time.",
}
QUANTUM_TRAIN_PER_CLASS = 2000  # drawn from the official training set
QUANTUM_VAL_PER_CLASS = 500  # also from the official training set, disjoint from train
# test = every official test image of the 4 classes (1,000 each)
QUANTUM_SPLIT_SEED = 1234  # fixed: every model and seed sees identical splits
QUANTUM_INPUT_SIZE = 224  # CIFAR's 32×32 images are upscaled for the ImageNet backbone
QUANTUM_BACKBONE = "torchvision resnet18, IMAGENET1K_V1 weights, frozen"
QUANTUM_FEATURE_DIM = 512
FEATURE_CACHE_DIR = CACHE_DIR / "features"
QUANTUM_DEFAULT = {"n_qubits": 4, "n_layers": 2, "encoding": "angle_y", "entangler": "strong"}
QUANTUM_SEEDS = (0, 1, 2)
QUANTUM_CHECKPOINT = MODELS_DIR / "quantum_hybrid.pt"
QUANTUM_OUTPUT_DIR = OUTPUTS_DIR / "quantum"
QUANTUM_TARGET_VAL_ACCEPT = 0.95  # same rejection recipe as the traffic-sign model

# ---------------------------------------------------------------- camera
# "Camera photo" uses the browser's camera (st.camera_input). "Live camera" reads the webcam of
# the computer running the app through OpenCV. Frames stay in memory and are never saved.
CAMERA_INDEX = int(os.environ.get("QVISION_CAMERA_INDEX", "0"))
CAMERA_FRAME_SIZE = (640, 480)  # requested from the webcam; detection time grows with frame size
# How often the live view asks for a new frame. Keep it above one detection (~0.3 s measured on this
# laptop's webcam at 640×480, 3.1 fps) so a refresh never interrupts a frame still being analyzed.
LIVE_REFRESH_SECONDS = 0.5
LIVE_MAX_SECONDS = 300  # the camera switches itself off after 5 minutes, so it is never left on by accident
LIVE_DEFAULT_SCORE = 0.6  # same threshold as Auto routing: a live view should show only confident boxes

# ---------------------------------------------------------------- auto routing (heuristic)
ROUTER_OCR_MAX_SIDE = 1280  # the text probe reads a downscaled copy for speed
ROUTER_OCR_MIN_CONFIDENCE = 0.5
ROUTER_OCR_MIN_CHARS = 4  # fewer confident characters than this = no meaningful text
# Text the English probe cannot read (other scripts, handwriting) still shows up as detected
# regions. Phase 8 picked 2 fragments / 8% from ~45 images. Phase 9 (outputs/evaluation/routing.json,
# 60 rendered Hindi/Marathi/Telugu/Kannada images, 493 COCO photos) showed one line is often one
# fragment: 2 / 8% found 38% of that text, 1 / 10% finds 87% with no extra firing on the photos.
# Chosen on that same data (no held-out set), so treat it as calibrated, not proven.
ROUTER_TEXT_REGION_MIN_FRAGMENTS = 1
ROUTER_TEXT_REGION_MIN_AREA = 0.10
ROUTER_DETECTION_SCORE = 0.6  # a little stricter than detection mode's 0.5
# Suggest detection for any key-class hit, or for this many other objects. Phase 4's abstract
# wallpapers produced 1-2 false non-key boxes (cup, scissors), which this rule ignores.
ROUTER_DETECTION_MIN_OTHER_OBJECTS = 3
ROUTER_DETECTION_KEY_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
)
ROUTER_SIGN_CROP_MARGIN = 0.10  # padding around a detected stop sign before GTSRB classifies it
# The hybrid model accepts many look-alike photos (Phase 7: 66% of other CIFAR classes),
# so Auto only suggests it when CLIP's top label independently agrees.
ROUTER_QUANTUM_CLIP_AGREEMENT = {
    "airplane": ("airplane",),
    "automobile": ("car", "sports car", "suv", "taxi", "police car"),
    "cat": ("cat", "kitten"),
    "dog": ("dog", "puppy"),
}

# ---------------------------------------------------------------- modes


@dataclass(frozen=True)
class Mode:
    key: str
    label: str
    icon: str  # Material Symbols name
    summary: str
    engine: str
    phase: int  # build phase that implements it
    implemented: bool = False


MODES: tuple[Mode, ...] = (
    Mode(
        "auto",
        "Auto",
        "auto_awesome",
        "Runs quick probes (text present? COCO objects? scene type?) and suggests modes. "
        "You can always override the suggestion.",
        "Router: OCR probe + detector + CLIP probe",
        8,
        implemented=True,
    ),
    Mode(
        "general",
        "General recognition",
        "category",
        "Open-vocabulary recognition over editable label packs. Scores are relative "
        "match scores over the candidate list, not probabilities.",
        "CLIP ViT-B/32",
        3,
        implemented=True,
    ),
    Mode(
        "detection",
        "Object detection",
        "center_focus_strong",
        "Boxes, labels and per-class counts for the 80 COCO classes only. "
        "Not a crowd counter.",
        "Faster R-CNN MobileNetV3-Large FPN",
        4,
        implemented=True,
    ),
    Mode(
        "ocr",
        "Multilingual OCR",
        "translate",
        "Printed text in English, Hindi, Marathi, Kannada, Telugu and Tamil. "
        "Handwriting is unreliable and is flagged.",
        "EasyOCR",
        5,
        implemented=True,
    ),
    Mode(
        "traffic",
        "Traffic sign",
        "traffic",
        "Classifies a cropped sign into one of 43 GTSRB classes. "
        "Full street scenes need cropping first.",
        "Small CNN trained on GTSRB",
        6,
        implemented=True,
    ),
    Mode(
        "quantum",
        "Hybrid quantum",
        "science",
        "ResNet18 features -> PennyLane circuit -> classifier on a small closed set, "
        "evaluated against a classical baseline.",
        "ResNet18 + PennyLane",
        7,
        implemented=True,
    ),
)
MODES_BY_KEY = {m.key: m for m in MODES}
DEFAULT_MODE = "auto"

# (display name, import name) - used for the sidebar library status.
ENGINE_LIBRARIES = (
    ("PyTorch", "torch"),
    ("torchvision", "torchvision"),
    ("CLIP via transformers", "transformers"),
    ("EasyOCR", "easyocr"),
    ("PennyLane", "pennylane"),
)
