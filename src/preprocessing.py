"""Upload validation and image preparation.

Everything happens in memory; nothing is written to disk. The returned
``PreparedImage`` carries a display copy (orientation fixed, EXIF stripped),
a size-capped working copy for models, metadata, a quality report and
user-facing warnings.
"""

from __future__ import annotations

import hashlib
import io
import time
import warnings
from dataclasses import dataclass, field
from pathlib import PurePath

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config

EXIF_ORIENTATION_TAG = 0x0112


class ImageValidationError(Exception):
    """Upload rejected. ``hint`` tells the user what to do next."""

    def __init__(self, message: str, hint: str):
        super().__init__(message)
        self.message = message
        self.hint = hint


@dataclass
class ImageMeta:
    filename: str
    format: str  # canonical: PNG / JPEG / WEBP
    width: int  # after orientation fix
    height: int
    original_mode: str
    file_size_bytes: int
    sha256: str
    orientation_corrected: bool
    had_alpha: bool
    frames: int
    working_size: tuple[int, int]

    @property
    def megapixels(self) -> float:
        return self.width * self.height / 1_000_000

    @property
    def aspect(self) -> str:
        if self.width == self.height:
            return "square"
        return "landscape" if self.width > self.height else "portrait"


@dataclass
class QualityReport:
    contrast_std: float  # grayscale std-dev, 0-255
    sharpness: float  # variance of Laplacian on the analysis copy
    is_blank: bool
    is_blurry: bool
    is_tiny: bool


@dataclass
class PreparedImage:
    display: Image.Image  # RGB, oriented, no metadata, full resolution
    working: Image.Image  # RGB, longest side <= MAX_WORKING_DIMENSION
    meta: ImageMeta
    quality: QualityReport
    warnings: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


def _reject(message: str, hint: str) -> ImageValidationError:
    return ImageValidationError(message, hint)


def _open(data: bytes) -> Image.Image:
    """Decode fully (so truncated files fail here, not later)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            probe = Image.open(io.BytesIO(data))
            probe.verify()  # structural check; invalidates `probe`
            img = Image.open(io.BytesIO(data))
            if img.width * img.height > config.MAX_PIXELS:
                raise _reject(
                    f"Image is {img.width}×{img.height} "
                    f"({img.width * img.height / 1e6:.1f} MP), above the "
                    f"{config.MAX_PIXELS / 1e6:.0f} MP limit.",
                    "Resize the image to a smaller resolution and upload again.",
                )
            img.load()
        except ImageValidationError:
            raise
        except (Image.DecompressionBombWarning, Image.DecompressionBombError):
            raise _reject(
                "Image dimensions are unreasonably large.",
                "Resize the image to a smaller resolution and upload again.",
            ) from None
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise _reject(
                "The file could not be decoded as an image (corrupt or truncated).",
                "Re-export the image from its source app as PNG or JPG and try again.",
            ) from exc
    return img


def _to_rgb(img: Image.Image) -> tuple[Image.Image, bool]:
    """Flatten transparency onto white. Returns (rgb, had_alpha)."""
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        rgb = img.convert("RGB")
    # Copy pixels into a fresh image so no EXIF/ICC/XMP metadata survives.
    clean = Image.new("RGB", rgb.size)
    clean.paste(rgb)
    return clean, has_alpha


def assess_quality(img: Image.Image) -> QualityReport:
    gray = img.convert("L")
    gray.thumbnail((config.QUALITY_ANALYSIS_SIZE, config.QUALITY_ANALYSIS_SIZE))
    g = np.asarray(gray, dtype=np.float32)
    contrast = float(g.std())
    if min(g.shape) >= 3:
        lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4.0 * g[1:-1, 1:-1]
        sharpness = float(lap.var())
    else:
        sharpness = 0.0
    is_blank = contrast < config.BLANK_STD_THRESHOLD
    return QualityReport(
        contrast_std=contrast,
        sharpness=sharpness,
        is_blank=is_blank,
        is_blurry=(not is_blank) and sharpness < config.BLUR_LAPLACIAN_THRESHOLD,
        is_tiny=min(img.size) < config.MIN_DIMENSION,
    )


def load_image(data: bytes, filename: str) -> PreparedImage:
    """Validate raw upload bytes and prepare the image. Raises ImageValidationError."""
    start = time.perf_counter()
    notes: list[str] = []

    if not data:
        raise _reject("The uploaded file is empty.", "Choose a different file.")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise _reject(
            f"File is {len(data) / 1_048_576:.1f} MB; the limit is {config.MAX_UPLOAD_MB} MB.",
            "Compress the image or export it as JPG at a lower quality.",
        )

    ext = PurePath(filename).suffix.lower().lstrip(".")
    if ext not in config.ALLOWED_EXTENSIONS:
        raise _reject(
            f"'.{ext or '?'}' files are not supported.",
            f"Upload one of: {', '.join(config.ALLOWED_EXTENSIONS).upper()}.",
        )

    img = _open(data)

    actual = config.ALLOWED_PIL_FORMATS.get(img.format or "")
    if actual is None:
        raise _reject(
            f"The file content is {img.format or 'unknown'}, which is not supported "
            "(the extension does not match the real format).",
            f"Convert it to {', '.join(config.ALLOWED_EXTENSIONS).upper()} and upload again.",
        )
    if actual != config.EXTENSION_TO_FORMAT[ext]:
        notes.append(f"File is named .{ext} but is actually {actual}; it was read as {actual}.")

    frames = getattr(img, "n_frames", 1)
    if frames > 1:
        img.seek(0)
        notes.append(f"Animated image ({frames} frames): only the first frame is analysed.")

    orientation = img.getexif().get(EXIF_ORIENTATION_TAG, 1)
    original_mode = img.mode
    oriented = ImageOps.exif_transpose(img)
    display, had_alpha = _to_rgb(oriented)
    if had_alpha:
        notes.append("Transparent areas were flattened onto a white background.")

    working = display.copy()
    if max(working.size) > config.MAX_WORKING_DIMENSION:
        working.thumbnail((config.MAX_WORKING_DIMENSION, config.MAX_WORKING_DIMENSION))
        notes.append(
            f"Large image: models receive a {working.width}×{working.height} copy "
            "(the preview keeps full resolution)."
        )

    quality = assess_quality(working)
    if quality.is_blank:
        notes.append(
            "The image is nearly uniform (blank or a solid colour); "
            "any result will be unreliable."
        )
    if quality.is_blurry:
        notes.append("The image looks blurry or very smooth; fine details and text may be missed.")
    if quality.is_tiny:
        notes.append(
            f"The image is very small ({display.width}×{display.height}); "
            "results may be unreliable."
        )

    meta = ImageMeta(
        filename=filename,
        format=actual,
        width=display.width,
        height=display.height,
        original_mode=original_mode,
        file_size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        orientation_corrected=orientation not in (None, 1),
        had_alpha=had_alpha,
        frames=frames,
        working_size=working.size,
    )
    return PreparedImage(
        display=display,
        working=working,
        meta=meta,
        quality=quality,
        warnings=notes,
        latency_ms=(time.perf_counter() - start) * 1000,
    )
