"""Correctly shaped multilingual text images with known ground truth.

Pillow without libraqm (the Windows wheels) draws Devanagari, Telugu and
Kannada with vowel signs in the wrong place, which would make OCR results
meaningless. Microsoft Edge (built into Windows) shapes these scripts
properly, so lines are laid out in one HTML page, screenshotted once by
headless Edge, and cut into one image per line. Renders are cached by content
hash, so Edge is only needed the first time.

Limitation: this is clean digital text in a few system fonts, easier than
photographed signs; conditions in ``degrade`` add common real-world damage.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import config

RENDER_CACHE = config.EVAL_DATA_DIR / "text_render"
ROW_HEIGHT = 140
PAGE_WIDTH = 1400

# Six everyday sentences per language (signs, notices, short statements).
SENTENCES = {
    "en": [
        "Welcome to the city library",
        "Platform 3: Express to Chennai",
        "Please keep your ticket safe",
        "Open from 9 AM to 6 PM",
        "No parking in front of the gate",
        "Today the weather is very pleasant",
    ],
    "hi": [
        "भारत एक विशाल देश है",
        "कृपया अपना टिकट संभाल कर रखें",
        "रेलवे स्टेशन यहाँ से दो किलोमीटर दूर है",
        "आज मौसम बहुत अच्छा है",
        "पुस्तकालय सुबह नौ बजे खुलता है",
        "गाड़ी गेट के सामने न खड़ी करें",
    ],
    "mr": [
        "महाराष्ट्र हे एक मोठे राज्य आहे",
        "कृपया आपले तिकीट जपून ठेवा",
        "शाळा सकाळी दहा वाजता सुरू होते",
        "पुणे शहरात आपले स्वागत आहे",
        "आज पाऊस पडत आहे",
        "माझे नाव राम आहे",
    ],
    "te": [
        "తెలుగు ఒక అందమైన భాష",
        "దయచేసి మీ టికెట్ జాగ్రత్తగా ఉంచండి",
        "హైదరాబాద్ నగరానికి స్వాగతం",
        "ఈ రోజు వాతావరణం బాగుంది",
        "పాఠశాల ఉదయం తొమ్మిది గంటలకు ప్రారంభమవుతుంది",
        "గేటు ముందు వాహనాలు నిలపవద్దు",
    ],
    "kn": [
        "ಕನ್ನಡ ಒಂದು ಸುಂದರ ಭಾಷೆ",
        "ದಯವಿಟ್ಟು ನಿಮ್ಮ ಟಿಕೆಟ್ ಜೋಪಾನವಾಗಿ ಇಡಿ",
        "ಬೆಂಗಳೂರು ನಗರಕ್ಕೆ ಸ್ವಾಗತ",
        "ಇಂದು ಹವಾಮಾನ ಚೆನ್ನಾಗಿದೆ",
        "ಶಾಲೆ ಬೆಳಿಗ್ಗೆ ಒಂಬತ್ತು ಗಂಟೆಗೆ ಪ್ರಾರಂಭವಾಗುತ್ತದೆ",
        "ಗೇಟಿನ ಮುಂದೆ ವಾಹನ ನಿಲ್ಲಿಸಬೇಡಿ",
    ],
}
FONTS = {"print": "Nirmala UI", "handwriting_style": "Ink Free"}  # Ink Free is a font, not real handwriting

EDGE_PATHS = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)


def _edge() -> str:
    for p in EDGE_PATHS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "Microsoft Edge was not found. It is needed once to render correctly shaped Indian-script text "
        "(Pillow on Windows cannot shape these scripts)."
    )


def _crop_ink(img: Image.Image, pad: int = 24) -> Image.Image:
    arr = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(arr < 200)
    if not len(xs):
        return img
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(img.width, xs.max() + 1 + pad), min(img.height, ys.max() + 1 + pad))
    return img.crop(box)


def render_lines(items: list[tuple[str, str, int]]) -> list[Image.Image]:
    """items: (text, css font family, px size) -> one tightly cropped RGB image per line."""
    key = hashlib.sha256(json.dumps(items, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]
    cached = RENDER_CACHE / f"{key}.png"
    if not cached.exists():
        rows = "".join(
            f'<div style="height:{ROW_HEIGHT}px;display:flex;align-items:center;padding-left:40px;'
            f"font-family:'{font}';font-size:{px}px;color:#111;white-space:nowrap\">{html.escape(text)}</div>"
            for text, font, px in items
        )
        page = f'<html><head><meta charset="utf-8"><style>body{{margin:0;background:#fff}}</style></head><body>{rows}</body></html>'
        RENDER_CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "page.html"
            src.write_text(page, encoding="utf-8")
            subprocess.run(
                [_edge(), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                 f"--window-size={PAGE_WIDTH},{ROW_HEIGHT * len(items)}", f"--screenshot={cached}", src.as_uri()],
                check=True, capture_output=True, timeout=120,
            )
    sheet = Image.open(cached).convert("RGB")
    return [_crop_ink(sheet.crop((0, i * ROW_HEIGHT, PAGE_WIDTH, (i + 1) * ROW_HEIGHT))) for i in range(len(items))]


# ---------------------------------------------------------------- damage
CONDITIONS = ("clean", "small", "rotated", "blur", "noisy_jpeg", "low_contrast")


def degrade(img: Image.Image, condition: str, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    if condition == "clean":
        return img
    if condition == "small":  # ~12 px tall letters, as in a distant sign or fine print
        return img.resize((max(1, img.width * 3 // 10), max(1, img.height * 3 // 10)), Image.Resampling.LANCZOS)
    if condition == "rotated":
        return img.rotate(7, expand=True, fillcolor="white", resample=Image.Resampling.BICUBIC)
    if condition == "blur":
        return img.filter(ImageFilter.GaussianBlur(2.0))
    if condition == "noisy_jpeg":
        arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 20, (img.height, img.width, 3))
        buf = io.BytesIO()
        Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=25)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if condition == "low_contrast":  # dark-grey text on light-grey paper
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return Image.fromarray((150 + arr * 50).astype(np.uint8))
    raise ValueError(condition)


def text_on_photo(text_img: Image.Image, background: Image.Image, seed: int = 0) -> Image.Image:
    """Paste a text line on a light panel inside a photo, like a sign or caption."""
    rng = np.random.default_rng(seed)
    bg = background.copy()
    scale = min(1.0, 0.8 * bg.width / text_img.width)
    t = text_img.resize((max(1, int(text_img.width * scale)), max(1, int(text_img.height * scale))))
    x = int(rng.integers(0, max(1, bg.width - t.width)))
    y = int(rng.integers(0, max(1, bg.height - t.height)))
    bg.paste(t, (x, y))
    return bg
