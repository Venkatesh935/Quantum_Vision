"""Lazy model loading, status reporting and actionable load errors.

Loaders here are plain functions so tests and scripts can use them; app.py
wraps them in ``st.cache_resource`` so each model loads once per process.
"""

from __future__ import annotations

import os
import pickle
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum

import config

_LOADED: set[str] = set()  # process-wide; models are shared across sessions


class ModelState(str, Enum):
    LOADED = "loaded"
    DOWNLOADED = "downloaded"
    NOT_DOWNLOADED = "not downloaded"
    UNAVAILABLE = "unavailable"


@dataclass
class ModelStatus:
    name: str
    state: ModelState
    detail: str


class ModelLoadError(RuntimeError):
    def __init__(self, message: str, hint: str):
        super().__init__(message)
        self.message = message
        self.hint = hint


def offline_mode() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0").strip().lower() in ("1", "true", "yes")


def _hf_cached(repo_id: str, revision: str | None = None) -> bool:
    """True only if the weights *and* config are cached for this revision."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return all(
        isinstance(try_to_load_from_cache(repo_id, f, revision=revision), str)
        for f in ("config.json", "model.safetensors")
    )


def clip_status() -> ModelStatus:
    name = config.CLIP_DISPLAY_NAME
    try:
        import transformers  # noqa: F401
    except ImportError:
        return ModelStatus(name, ModelState.UNAVAILABLE, "transformers is not installed")
    if config.CLIP_MODEL_ID in _LOADED:
        return ModelStatus(name, ModelState.LOADED, "in memory")
    if _hf_cached(config.CLIP_MODEL_ID, config.CLIP_REVISION):
        return ModelStatus(name, ModelState.DOWNLOADED, "in the Hugging Face cache")
    if offline_mode():
        return ModelStatus(name, ModelState.UNAVAILABLE, "offline and not in the cache")
    return ModelStatus(
        name, ModelState.NOT_DOWNLOADED, f"downloads on first use ({config.CLIP_DOWNLOAD_SIZE})"
    )


def configure_torch() -> None:
    import torch

    if config.TORCH_NUM_THREADS:
        torch.set_num_threads(config.TORCH_NUM_THREADS)


def load_clip(model_id: str = config.CLIP_MODEL_ID, revision: str | None = config.CLIP_REVISION):
    """Returns a ready ``ClipRecognizer``. Raises ModelLoadError with a next step."""
    try:
        import torch  # noqa: F401
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise ModelLoadError(
            f"A required library is missing ({exc.name}).",
            "Activate the .venv and run: pip install -r requirements.txt",
        ) from exc

    from src.general_recognition import ClipRecognizer

    configure_torch()

    def _load(local_only: bool):
        kwargs = {"revision": revision, "local_files_only": local_only}
        model = CLIPModel.from_pretrained(model_id, use_safetensors=True, **kwargs)
        processor = CLIPProcessor.from_pretrained(model_id, **kwargs)
        return model, processor

    # A pinned commit hash never changes, so a cached copy is always current: load it
    # without touching the network (no-internet start in seconds, not after retries).
    cached = revision is not None and _hf_cached(model_id, revision)
    try:
        try:
            model, processor = _load(local_only=offline_mode() or cached)
        except OSError:
            # Cache incomplete (e.g. processor files missing): fetch the rest if allowed.
            if offline_mode() or not cached:
                raise
            model, processor = _load(local_only=False)
    except OSError as exc:
        if offline_mode():
            raise ModelLoadError(
                f"{model_id} is not in the local cache and offline mode is on (HF_HUB_OFFLINE=1).",
                "Unset HF_HUB_OFFLINE once while online so the model can download, then go offline again.",
            ) from exc
        raise ModelLoadError(
            f"Could not download or open {model_id}.",
            "Check your internet connection (first run downloads "
            f"{config.CLIP_DOWNLOAD_SIZE}) and free disk space, then retry.",
        ) from exc
    except MemoryError as exc:
        raise ModelLoadError(
            "Not enough memory to load CLIP.",
            "Close other heavy applications (or browser tabs) and retry.",
        ) from exc

    _LOADED.add(model_id)
    return ClipRecognizer(model, processor, model_id)


# ---------------------------------------------------------------- detector

_DETECTOR_KEY = "torchvision-frcnn-mbv3"


def _detector_weights():
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights

    return FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT


def detector_status() -> ModelStatus:
    name = config.DETECTOR_DISPLAY_NAME
    try:
        import torch
        weights = _detector_weights()
    except ImportError:
        return ModelStatus(name, ModelState.UNAVAILABLE, "torch / torchvision are not installed")
    if _DETECTOR_KEY in _LOADED:
        return ModelStatus(name, ModelState.LOADED, "in memory")
    cached = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(weights.url))
    if os.path.exists(cached):
        return ModelStatus(name, ModelState.DOWNLOADED, "in the torch hub cache")
    return ModelStatus(
        name, ModelState.NOT_DOWNLOADED, f"downloads on first use ({config.DETECTOR_DOWNLOAD_SIZE})"
    )


def load_detector():
    """Returns a ready ``Detector``. Raises ModelLoadError with a next step."""
    try:
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    except ImportError as exc:
        raise ModelLoadError(
            f"A required library is missing ({exc.name}).",
            "Activate the .venv and run: pip install -r requirements.txt",
        ) from exc

    from src.object_detection import Detector

    configure_torch()
    weights = _detector_weights()
    try:
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=weights,
            box_score_thresh=config.DETECTOR_RAW_SCORE_THRESH,
            box_nms_thresh=config.DETECTOR_RAW_NMS_IOU,
            box_detections_per_img=config.DETECTOR_MAX_DETECTIONS,
        )
    except OSError as exc:  # includes URLError (no internet)
        raise ModelLoadError(
            "Could not download the detector weights from download.pytorch.org.",
            f"Check your internet connection (first run downloads {config.DETECTOR_DOWNLOAD_SIZE}), then retry.",
        ) from exc
    except (RuntimeError, pickle.UnpicklingError, EOFError) as exc:  # hash mismatch / corrupt partial download
        import torch

        cached = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(weights.url))
        raise ModelLoadError(
            f"The cached detector weights look corrupt ({type(exc).__name__}).",
            f"Delete {cached} and retry; a clean copy downloads automatically.",
        ) from exc
    except MemoryError as exc:
        raise ModelLoadError(
            "Not enough memory to load the detector.",
            "Close other heavy applications and retry.",
        ) from exc

    _LOADED.add(_DETECTOR_KEY)
    return Detector(model, list(weights.meta["categories"]), weights.transforms())


# ---------------------------------------------------------------- traffic signs (trained in this project)


def traffic_status() -> ModelStatus:
    name = "GTSRB CNN"
    if "gtsrb" in _LOADED:
        return ModelStatus(name, ModelState.LOADED, "in memory")
    if config.GTSRB_CHECKPOINT.exists():
        return ModelStatus(name, ModelState.DOWNLOADED, f"trained checkpoint in {config.GTSRB_CHECKPOINT.parent.name}/")
    return ModelStatus(name, ModelState.UNAVAILABLE, "not trained yet: python training/train_gtsrb.py --download")


def load_traffic():
    from src.traffic_signs import TrafficSignClassifier

    if not config.GTSRB_CHECKPOINT.exists():
        raise ModelLoadError(
            "The traffic-sign model has not been trained yet.",
            "Run: python training/train_gtsrb.py --download (downloads ~333 MB, trains for ~20 min on CPU).",
        )
    try:
        clf = TrafficSignClassifier.from_file(config.GTSRB_CHECKPOINT)
    except Exception as exc:  # noqa: BLE001 - corrupt / incompatible checkpoint
        raise ModelLoadError(
            f"The traffic-sign checkpoint could not be loaded ({type(exc).__name__}).",
            "Retrain it with: python training/train_gtsrb.py",
        ) from exc
    _LOADED.add("gtsrb")
    return clf


# ---------------------------------------------------------------- hybrid quantum (trained in this project)


def quantum_status() -> ModelStatus:
    name = "Hybrid quantum classifier"
    try:
        import pennylane  # noqa: F401
    except ImportError:
        return ModelStatus(name, ModelState.UNAVAILABLE, "pennylane is not installed")
    if "quantum" in _LOADED:
        return ModelStatus(name, ModelState.LOADED, "in memory")
    if config.QUANTUM_CHECKPOINT.exists():
        return ModelStatus(name, ModelState.DOWNLOADED, f"trained checkpoint in {config.QUANTUM_CHECKPOINT.parent.name}/")
    return ModelStatus(name, ModelState.UNAVAILABLE, "not trained yet: python training/train_quantum.py --download")


def load_quantum():
    if not config.QUANTUM_CHECKPOINT.exists():
        raise ModelLoadError(
            "The hybrid quantum model has not been trained yet.",
            "Run: python training/train_quantum.py --download (CIFAR-10 ~170 MB, then feature extraction and training).",
        )
    try:
        from src.quantum_inference import QuantumClassifier

        configure_torch()
        clf = QuantumClassifier.from_file(config.QUANTUM_CHECKPOINT)
    except ImportError as exc:
        raise ModelLoadError(f"A required library is missing ({exc.name}).", "pip install -r requirements.txt") from exc
    except OSError as exc:  # ResNet18 weights download
        raise ModelLoadError(
            "Could not download the ResNet18 backbone weights (~45 MB) from download.pytorch.org.",
            "Check your internet connection, then retry. They are cached afterwards.",
        ) from exc
    except Exception as exc:  # noqa: BLE001 - corrupt / incompatible checkpoint
        raise ModelLoadError(
            f"The quantum checkpoint could not be loaded ({type(exc).__name__}: {exc}).",
            "Retrain it with: python training/train_quantum.py",
        ) from exc
    _LOADED.add("quantum")
    return clf


# ---------------------------------------------------------------- OCR (EasyOCR)
#
# EasyOCR 1.7.2 loads its .pth files with torch.load(weights_only=False). We
# download them ourselves first, check EasyOCR's own MD5, and prove each file
# loads under torch.load(weights_only=True) (which refuses arbitrary code).
# Only then is the Reader created, with downloads disabled.

_VERIFIED_FILES: set[str] = set()


@contextmanager
def quiet_torch_warnings():
    """Hide two harmless PyTorch warnings EasyOCR triggers on CPU (quantized LSTM, pin_memory)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*")
        warnings.filterwarnings("ignore", message=".*pin_memory.*")
        warnings.filterwarnings("ignore", message=".*torch.ao.quantization is deprecated.*")
        yield


def ocr_model_dir() -> str:
    from easyocr.config import MODULE_PATH

    return os.path.join(MODULE_PATH, "model")


def ocr_model_specs(script: str) -> list[dict]:
    """[{name, filename, url, md5sum}] for the detector + this script's recognizer."""
    from easyocr.config import detection_models, recognition_models

    generation, key = config.OCR_SCRIPTS[script][2]
    det = detection_models[config.OCR_DETECTOR_KEY]
    rec = recognition_models[generation][key]
    return [
        {"name": "CRAFT text detector", **{k: det[k] for k in ("filename", "url", "md5sum")}},
        {"name": f"{key} recognizer", **{k: rec[k] for k in ("filename", "url", "md5sum")}},
    ]


def ocr_status(script: str) -> ModelStatus:
    name = f"{config.OCR_DISPLAY_NAME} ({config.OCR_SCRIPTS[script][0]})"
    try:
        specs = ocr_model_specs(script)
    except ImportError:
        return ModelStatus(name, ModelState.UNAVAILABLE, "easyocr is not installed")
    if f"ocr:{script}" in _LOADED:
        return ModelStatus(name, ModelState.LOADED, "in memory")
    if script in config.OCR_BROKEN_SCRIPTS:
        return ModelStatus(name, ModelState.UNAVAILABLE, "known EasyOCR 1.7.2 issue")
    missing = [s for s in specs if not os.path.exists(os.path.join(ocr_model_dir(), s["filename"]))]
    if not missing:
        return ModelStatus(name, ModelState.DOWNLOADED, "in ~/.EasyOCR/model")
    size = sum(config.OCR_MODEL_SIZES_MB.get(s["filename"], 0) for s in missing)
    return ModelStatus(
        name,
        ModelState.NOT_DOWNLOADED,
        f"downloads on first use (~{size} MB): {', '.join(s['name'] for s in missing)}",
    )


def _verify_weights_file(path: str, md5sum: str) -> None:
    import torch
    from easyocr.utils import calculate_md5

    if path in _VERIFIED_FILES:
        return
    if calculate_md5(path) != md5sum:
        raise ModelLoadError(
            f"{os.path.basename(path)} does not match EasyOCR's published checksum.",
            f"Delete it from {ocr_model_dir()} and retry so a clean copy is downloaded.",
        )
    try:
        torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - any failure means "not a plain tensor file"
        raise ModelLoadError(
            f"{os.path.basename(path)} is not a plain weights file (safe load refused: {type(exc).__name__}).",
            "Not loading it. Delete the file and retry; if this persists, report it.",
        ) from exc
    _VERIFIED_FILES.add(path)


def ensure_ocr_models(script: str) -> None:
    from easyocr.utils import download_and_unzip

    model_dir = ocr_model_dir()
    os.makedirs(model_dir, exist_ok=True)
    for spec in ocr_model_specs(script):
        path = os.path.join(model_dir, spec["filename"])
        if not os.path.exists(path):
            try:
                download_and_unzip(spec["url"], spec["filename"], model_dir, verbose=False)
            except OSError as exc:  # includes URLError
                raise ModelLoadError(
                    f"Could not download the {spec['name']} from EasyOCR's GitHub releases.",
                    "Check your internet connection, then retry. Once downloaded, OCR works offline.",
                ) from exc
        _verify_weights_file(path, spec["md5sum"])


def load_ocr(languages: tuple[str, ...]):
    """Returns a ready ``OCREngine`` for a valid language tuple."""
    from src.ocr_engine import OCREngine, validate_languages

    script, error = validate_languages(languages)
    if error:
        raise ModelLoadError(error, "Choose a valid language combination in the sidebar.")
    if script in config.OCR_BROKEN_SCRIPTS:
        raise ModelLoadError(config.OCR_BROKEN_SCRIPTS[script], "Choose another script.")
    try:
        import easyocr
    except ImportError as exc:
        raise ModelLoadError(
            "easyocr is not installed.", "Activate the .venv and run: pip install -r requirements.txt"
        ) from exc

    configure_torch()
    ensure_ocr_models(script)
    try:
        with quiet_torch_warnings():
            reader = easyocr.Reader(
                list(languages),
                gpu=False,
                download_enabled=False,
                verbose=False,
                model_storage_directory=ocr_model_dir(),
            )
    except (FileNotFoundError, ValueError) as exc:
        raise ModelLoadError(f"EasyOCR could not start ({exc}).", "Delete ~/.EasyOCR/model and retry.") from exc
    except RuntimeError as exc:  # e.g. weights/character-list mismatch inside EasyOCR
        raise ModelLoadError(
            f"EasyOCR's {config.OCR_SCRIPTS[script][0]} model failed to load ({str(exc).splitlines()[0]}).",
            "This is an EasyOCR packaging issue, not your input. Choose another script.",
        ) from exc
    except MemoryError as exc:
        raise ModelLoadError("Not enough memory to load EasyOCR.", "Close other heavy applications and retry.") from exc
    _LOADED.add(f"ocr:{script}")
    return OCREngine(reader, tuple(languages))
