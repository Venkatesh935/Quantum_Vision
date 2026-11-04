"""Multilingual OCR with EasyOCR.

Language rules (verified against EasyOCR 1.7.2): each Indian script has its own
recognizer and can only be combined with English; Hindi and Marathi share the
Devanagari recognizer. ``validate_languages`` enforces this before EasyOCR is
touched. OCR runs once per image + settings (``RawOCR``); the confidence
slider then filters lines without re-running.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config
from src.results import OCRLine, OCRResult, RawOCR

# ====================================================================== languages

_SCRIPT_OF = {lang: script for script, (_, langs, _) in config.OCR_SCRIPTS.items() for lang in langs}
_SCRIPT_OF["en"] = "latin"


def validate_languages(languages) -> tuple[str | None, str | None]:
    """Returns (script, error). Exactly one of them is None."""
    langs = list(dict.fromkeys(languages))
    if not langs:
        return None, "Choose at least one language."
    unknown = [x for x in langs if x not in config.OCR_LANGUAGES]
    if unknown:
        return None, f"Unsupported language code(s): {', '.join(unknown)}."
    scripts = {_SCRIPT_OF[x] for x in langs if x != "en"}
    if len(scripts) > 1:
        names = " and ".join(sorted(config.OCR_LANGUAGES[x] for x in langs if x != "en"))
        return None, (
            f"{names} use different EasyOCR recognizers and cannot be read together. "
            "Pick one Indian script (plus English if needed)."
        )
    return (scripts.pop() if scripts else "latin"), None


def language_label(languages) -> str:
    return " + ".join(config.OCR_LANGUAGES[x] for x in languages)


# ====================================================================== preprocessing


@dataclass(frozen=True)
class OCROptions:
    grayscale: bool = False
    threshold: bool = False
    upscale: bool = False
    deskew: bool = False


def _rotate(arr: np.ndarray, angle: float) -> np.ndarray:
    import cv2

    h, w = arr.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(arr, m, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def estimate_skew(gray: np.ndarray) -> float | None:
    """Angle (degrees, counter-clockwise) that makes text lines horizontal, or None.

    Projection-profile search: text rows give the sharpest horizontal profile
    when level. Returns None for tiny corrections or when the best angle sits on
    the search limit (likely not a text page).
    """
    import cv2

    small = gray
    scale = 600 / max(gray.shape)
    if scale < 1:
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if bw.mean() > 127:  # light text on a dark background
        bw = 255 - bw
    if np.count_nonzero(bw) < 50:
        return None

    def sharpness(angle: float) -> float:
        rotated = _rotate(bw, angle)
        return float(np.var(rotated.sum(axis=1)))

    limit = config.OCR_MAX_DESKEW_DEG
    coarse = np.arange(-limit, limit + 0.01, 0.5)
    best = max(coarse, key=sharpness)
    fine = np.arange(best - 0.5, best + 0.51, 0.1)
    best = float(max(fine, key=sharpness))
    if abs(best) < config.OCR_MIN_DESKEW_DEG or abs(best) >= limit - 0.05:
        return None
    return round(best, 1)


def preprocess_for_ocr(image: Image.Image, opts: OCROptions) -> tuple[np.ndarray, list[str]]:
    """Returns (RGB or grayscale uint8 array, human-readable steps applied)."""
    import cv2

    arr = np.asarray(image.convert("RGB"))
    applied: list[str] = []

    if opts.upscale and min(arr.shape[:2]) < config.OCR_UPSCALE_MIN_SIDE:
        f = config.OCR_UPSCALE_FACTOR
        arr = cv2.resize(arr, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        applied.append(f"upscaled ×{f:g}")
    if opts.grayscale or opts.threshold or opts.deskew:
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        if opts.grayscale or opts.threshold:
            arr = gray
            applied.append("grayscale")
        if opts.deskew:
            angle = estimate_skew(gray)
            if angle is None:
                applied.append("deskew: already level or no clear text lines, not rotated")
            else:
                arr = _rotate(arr, angle)
                applied.append(f"deskewed {angle:+.1f}°")
    if opts.threshold:
        arr = cv2.adaptiveThreshold(arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
        applied.append("adaptive threshold")
    return arr, applied or ["none"]


# ====================================================================== post-processing


def _bounds(line: OCRLine) -> tuple[float, float, float, float]:
    xs = [p[0] for p in line.box]
    ys = [p[1] for p in line.box]
    return min(xs), min(ys), max(xs), max(ys)


def reading_order(lines: list[OCRLine]) -> list[list[OCRLine]]:
    """Group lines into rows (top to bottom), each row left to right."""
    if not lines:
        return []
    heights = [_bounds(x)[3] - _bounds(x)[1] for x in lines]
    tolerance = 0.5 * statistics.median(heights)
    rows: list[list[OCRLine]] = []
    for line in sorted(lines, key=lambda x: (_bounds(x)[1] + _bounds(x)[3]) / 2):
        cy = (_bounds(line)[1] + _bounds(line)[3]) / 2
        if rows:
            row_cy = statistics.mean((_bounds(x)[1] + _bounds(x)[3]) / 2 for x in rows[-1])
            if abs(cy - row_cy) <= tolerance:
                rows[-1].append(line)
                continue
        rows.append([line])
    return [sorted(row, key=lambda x: _bounds(x)[0]) for row in rows]


def filter_ocr(raw: RawOCR, min_confidence: float) -> OCRResult:
    kept = [x for x in raw.lines if x.confidence >= min_confidence]
    rows = reading_order(kept)
    ordered = [x for row in rows for x in row]
    text = "\n".join(" ".join(x.text for x in row) for row in rows)
    mean = statistics.mean(x.confidence for x in ordered) if ordered else 0.0

    notes: list[str] = []
    hidden = len(raw.lines) - len(kept)
    if not ordered:
        notes.append(
            f"No reliable text found above confidence {min_confidence:.2f}"
            + (f" ({hidden} low-confidence fragment(s) hidden)." if hidden else ".")
        )
    elif mean < config.OCR_LOW_CONFIDENCE_MEAN:
        notes.append(
            f"Low OCR confidence (mean {mean:.2f}). The text may be handwritten, stylised, blurred, "
            "very small, or in a script you did not select. EasyOCR is weak on handwriting, "
            "especially in Indian scripts. Check the text before using it."
        )
    return OCRResult(
        model_name=raw.model_name,
        task="ocr",
        latency_ms=raw.latency_ms,
        warnings=notes,
        languages=raw.languages,
        lines=ordered,
        full_text=text,
        mean_confidence=mean,
        min_confidence=min_confidence,
        n_raw=len(raw.lines),
        reliable=bool(ordered) and mean >= config.OCR_LOW_CONFIDENCE_MEAN,
    )


def annotate_ocr(image: Image.Image, result: OCRResult, color: str = "#7C5CFF") -> Image.Image:
    """Outline each kept line with its reading-order number.

    Numbers rather than text: Pillow without libraqm cannot shape Indic scripts,
    so the recognised text is shown in the table next to the image instead.
    """
    out = image.convert("RGB").copy()
    if not result.lines:
        return out
    draw = ImageDraw.Draw(out)
    longest = max(out.size)
    width = max(2, round(longest / 500))
    font = ImageFont.load_default(size=max(12, round(longest / 60)))
    for i, line in enumerate(result.lines, 1):
        draw.polygon([tuple(p) for p in line.box], outline=color, width=width)
        x1, y1, _, _ = _bounds(line)
        label = str(i)
        tx1, ty1, tx2, ty2 = draw.textbbox((0, 0), label, font=font)
        pad = width + 1
        cw, ch = tx2 - tx1 + 2 * pad, ty2 - ty1 + 2 * pad
        cx, cy = max(0, x1 - cw), max(0, y1)
        draw.rectangle((cx, cy, cx + cw, cy + ch), fill=color)
        draw.text((cx + pad - tx1, cy + pad - ty1), label, fill="#000000", font=font)  # 4.83:1 on #7C5CFF
    return out


# ====================================================================== engine


class OCREngine:
    """Wraps one ``easyocr.Reader``. Construct via model_registry."""

    def __init__(self, reader, languages: tuple[str, ...]):
        self.reader = reader
        self.languages = languages

    def read(self, image: Image.Image, opts: OCROptions) -> RawOCR:
        import cv2

        start = time.perf_counter()
        arr, applied = preprocess_for_ocr(image, opts)
        from src.model_registry import quiet_torch_warnings

        model_input = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        with quiet_torch_warnings():
            found = self.reader.readtext(model_input, detail=1, paragraph=False)
        lines = [
            OCRLine(str(text), float(conf), [(float(x), float(y)) for x, y in box])
            for box, text, conf in found
            if str(text).strip()
        ]
        processed = Image.fromarray(arr)
        return RawOCR(
            model_name=f"{config.OCR_DISPLAY_NAME} · {language_label(self.languages)}",
            languages=self.languages,
            lines=lines,
            preprocessing=applied,
            processed_size=processed.size,
            latency_ms=(time.perf_counter() - start) * 1000,
            processed_image=processed,
        )
