"""Auto mode: run quick probes, suggest the analyses that apply, and say why.

Probes reuse the real engines, so a probe's output *is* the result shown for a
suggested mode; nothing runs twice. ``decide`` is pure (no models) and holds
every routing rule; thresholds live in config.py. Any engine that is missing
or fails is skipped with a note, and routing continues with the rest.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from PIL import Image

import config
from src.object_detection import filter_detections
from src.ocr_engine import OCROptions, filter_ocr
from src.results import BaseResult, ConfidenceBand, RecognitionResult

MODE_ORDER = ("ocr", "traffic", "detection", "quantum", "general")


@dataclass
class RouteDecision:
    mode: str
    suggested: bool
    reasons: list[str]
    strength: float = 0.0  # used only to order suggestions


@dataclass
class Probes:
    """Raw probe outputs. ``None`` = probe not run (engine unavailable or failed)."""

    clip: RecognitionResult | None = None
    detections: Any = None  # RawDetections
    ocr: Any = None  # RawOCR (English, downscaled copy)
    traffic_full: Any = None  # TrafficSignResult on the whole image
    traffic_crops: list = field(default_factory=list)  # [(box, TrafficSignResult)] for detected stop signs
    quantum: Any = None  # QuantumResult
    skipped: dict[str, str] = field(default_factory=dict)  # probe -> reason
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class AutoResult(BaseResult):
    decisions: list[RouteDecision] = field(default_factory=list)
    probes: Probes = field(default_factory=Probes)

    @property
    def suggested(self) -> list[RouteDecision]:
        return [d for d in self.decisions if d.suggested]

    def to_dict(self) -> dict:  # probe objects hold images; export the routing summary only
        return {
            "task": self.task,
            "latency_ms": self.latency_ms,
            "warnings": self.warnings,
            "decisions": [vars(d) for d in self.decisions],
            "skipped_probes": self.probes.skipped,
            "probe_timings_ms": self.probes.timings_ms,
        }


# ====================================================================== rules


def _ocr_decision(p: Probes) -> RouteDecision:
    if p.ocr is None:
        return RouteDecision("ocr", False, [f"Text check skipped: {p.skipped.get('ocr', 'not run')}."])
    res = filter_ocr(p.ocr, config.ROUTER_OCR_MIN_CONFIDENCE)
    chars = readable_chars(p.ocr)
    if chars >= config.ROUTER_OCR_MIN_CHARS:
        preview = res.full_text.replace("\n", " ")[:40]
        return RouteDecision("ocr", True, [
            f"Found {len(res.lines)} line(s) of readable text ({chars} characters), e.g. “{preview}”.",
            "The quick check reads English only; open OCR mode for Hindi, Marathi, Kannada or Telugu.",
        ], strength=min(1.0, chars / 40) + 1)
    area = text_area_fraction(p.ocr)
    if len(p.ocr.lines) >= config.ROUTER_TEXT_REGION_MIN_FRAGMENTS and area >= config.ROUTER_TEXT_REGION_MIN_AREA:
        return RouteDecision("ocr", True, [
            f"Found {len(p.ocr.lines)} text-like region{'s' if len(p.ocr.lines) != 1 else ''} covering {area:.0%} "
            "of the image, but not readable "
            "as English: probably another script or handwriting.",
            "Open OCR mode and choose the script (Devanagari, Kannada, Telugu).",
        ], strength=1.5)
    return RouteDecision("ocr", False, [f"No readable English text with confidence ≥ {config.ROUTER_OCR_MIN_CONFIDENCE}."])


def readable_chars(raw_ocr) -> int:
    """Non-space characters the quick English check read with confidence ≥ ROUTER_OCR_MIN_CONFIDENCE."""
    text = filter_ocr(raw_ocr, config.ROUTER_OCR_MIN_CONFIDENCE).full_text
    return len(text.replace("\n", "").replace(" ", ""))


def text_area_fraction(raw_ocr) -> float:
    w, h = raw_ocr.processed_size
    area = 0.0
    for line in raw_ocr.lines:
        xs = [pt[0] for pt in line.box]
        ys = [pt[1] for pt in line.box]
        area += (max(xs) - min(xs)) * (max(ys) - min(ys))
    return area / max(1, w * h)


def _detection_decision(p: Probes) -> RouteDecision:
    if p.detections is None:
        return RouteDecision("detection", False, [f"Object check skipped: {p.skipped.get('detection', 'not run')}."])
    res = filter_detections(p.detections, config.ROUTER_DETECTION_SCORE, config.DETECTOR_DEFAULT_IOU)
    key = {k: v for k, v in res.counts.items() if k in config.ROUTER_DETECTION_KEY_CLASSES}
    others = sum(v for k, v in res.counts.items() if k not in key)
    summary = ", ".join(f"{k} ×{v}" for k, v in res.counts.items())
    if key:
        return RouteDecision("detection", True, [f"Detected people, vehicles or animals: {summary}."],
                             strength=1 + sum(key.values()) / 10)
    if others >= config.ROUTER_DETECTION_MIN_OTHER_OBJECTS:
        return RouteDecision("detection", True, [f"Detected several objects: {summary}."], strength=0.8)
    if res.counts:
        return RouteDecision("detection", False, [
            f"Only {summary}: too few, and no people, vehicles or animals (single boxes are often false on art and graphics)."
        ])
    return RouteDecision("detection", False, [f"No COCO objects with score ≥ {config.ROUTER_DETECTION_SCORE}."])


def _general_decision(p: Probes) -> RouteDecision:
    if p.clip is None:
        return RouteDecision("general", False, [f"Scene check skipped: {p.skipped.get('general', 'not run')}."])
    top = p.clip.top
    if p.clip.band == ConfidenceBand.UNRELIABLE:
        return RouteDecision("general", False, [f"CLIP found no reliable match across all label packs (best guess “{top.label}”)."])
    if p.clip.band == ConfidenceBand.LOW:
        # Phase 9 (outputs/evaluation/clip.json, all packs): High+Medium covers 54% of COCO photos but only
        # 11% of meaningless synthetic images; adding Low would cover 43% of those.
        return RouteDecision("general", False, [
            f"CLIP's best match is only a low-confidence guess (“{top.label}”). Open General recognition with "
            "your own labels to check it."
        ])
    return RouteDecision("general", True, [
        f"CLIP's best match across all label packs: “{top.label}” ({p.clip.band.value} confidence)."
    ], strength=0.5 + top.score)


def _traffic_decision(p: Probes) -> RouteDecision:
    accepted_crops = [(box, r) for box, r in p.traffic_crops if r.accepted]
    if accepted_crops:
        box, r = max(accepted_crops, key=lambda br: br[1].confidence)
        return RouteDecision("traffic", True, [
            f"A stop sign was detected; the cropped sign is recognised as “{r.top.label}” ({r.confidence:.0%} calibrated)."
        ], strength=2.5)
    if p.traffic_full is not None and p.traffic_full.accepted:
        r = p.traffic_full
        return RouteDecision("traffic", True, [
            f"The whole image looks like a single traffic sign: “{r.top.label}” ({r.confidence:.0%} calibrated)."
        ], strength=2.5)
    if p.traffic_full is None and not p.traffic_crops:
        return RouteDecision("traffic", False, [f"Sign check skipped: {p.skipped.get('traffic', 'not run')}."])
    note = "Not a close-up of one of the 43 GTSRB signs."
    if p.traffic_crops:
        note = "A stop sign was detected, but the sign model did not accept the crop."
    return RouteDecision("traffic", False, [note])


def _quantum_decision(p: Probes) -> RouteDecision:
    if p.quantum is None:
        return RouteDecision("quantum", False, [f"Quantum check skipped: {p.skipped.get('quantum', 'not run')}."])
    q = p.quantum
    if not q.accepted:
        return RouteDecision("quantum", False, [f"Out of scope for the hybrid model ({', '.join(q.supported_classes)})."])
    agree = config.ROUTER_QUANTUM_CLIP_AGREEMENT.get(q.top.label, ())
    clip_ok = p.clip is not None and p.clip.band != ConfidenceBand.UNRELIABLE and p.clip.top.label in agree
    if clip_ok:
        return RouteDecision("quantum", True, [
            f"The hybrid model says “{q.top.label}” ({q.confidence:.0%} calibrated) and CLIP agrees (“{p.clip.top.label}”)."
        ], strength=0.6)
    clip_label = f"“{p.clip.top.label}”" if p.clip is not None else "unavailable"
    return RouteDecision("quantum", False, [
        f"The hybrid model says “{q.top.label}”, but CLIP does not confirm it (CLIP: {clip_label}). "
        "This model often accepts look-alike photos, so Auto requires both to agree."
    ])


def _sign_explains_text_region(ocr: RouteDecision, traffic: RouteDecision, p: Probes) -> RouteDecision:
    """A sign close-up's digits or symbol look like one unreadable text region; don't send it to OCR."""
    readable = p.ocr is not None and readable_chars(p.ocr) >= config.ROUTER_OCR_MIN_CHARS
    whole_sign = p.traffic_full is not None and p.traffic_full.accepted
    if ocr.suggested and not readable and traffic.suggested and whole_sign:
        return RouteDecision("ocr", False, [
            "A text-like region was found, but the whole image is a traffic sign, so it is most likely the "
            "sign's own numbers or symbol."
        ])
    return ocr


def decide(p: Probes) -> list[RouteDecision]:
    """Every mode gets a decision with reasons; suggested ones first, strongest first."""
    traffic = _traffic_decision(p)
    ocr = _sign_explains_text_region(_ocr_decision(p), traffic, p)
    decisions = [ocr, traffic, _detection_decision(p), _quantum_decision(p), _general_decision(p)]
    return sorted(decisions, key=lambda d: (not d.suggested, -d.strength, MODE_ORDER.index(d.mode)))


# ====================================================================== probes


def _ocr_copy(image: Image.Image) -> Image.Image:
    small = image.copy()
    small.thumbnail((config.ROUTER_OCR_MAX_SIDE, config.ROUTER_OCR_MAX_SIDE))
    return small


def stop_sign_crops(image: Image.Image, raw_detections) -> list[tuple[tuple[float, float, float, float], Image.Image]]:
    res = filter_detections(raw_detections, config.ROUTER_DETECTION_SCORE, config.DETECTOR_DEFAULT_IOU)
    out = []
    for d in res.detections:
        if d.label != "stop sign":
            continue
        x1, y1, x2, y2 = d.box
        m = config.ROUTER_SIGN_CROP_MARGIN * max(x2 - x1, y2 - y1)
        box = (max(0, x1 - m), max(0, y1 - m), min(image.width, x2 + m), min(image.height, y2 + m))
        out.append((box, image.crop(box)))
    return out


def run_probes(
    image: Image.Image,
    loaders: dict[str, Callable[[], Any]],
    labels: list[str],
    progress: Callable[[str], None] = lambda _msg: None,
) -> AutoResult:
    """loaders: {"clip", "detector", "ocr", "traffic", "quantum"} -> zero-arg callables returning engines.

    A loader or engine that raises is recorded in ``probes.skipped`` and routing continues.
    """
    start = time.perf_counter()
    p = Probes()

    def attempt(name: str, message: str, fn):
        progress(message)
        t0 = time.perf_counter()
        try:
            out = fn()
        except Exception as exc:  # noqa: BLE001 - one failing probe must not stop routing
            p.skipped[name] = getattr(exc, "message", None) or f"{type(exc).__name__}: {exc}"
            return None
        finally:
            p.timings_ms[name] = (time.perf_counter() - t0) * 1000
        return out

    p.clip = attempt("general", "Scene check (CLIP, all label packs)",
                     lambda: loaders["clip"]().recognize(image, labels, top_k=5, label_source="all label packs"))
    p.detections = attempt("detection", "Object check (COCO detector)", lambda: loaders["detector"]().detect_raw(image))
    p.ocr = attempt("ocr", "Text check (English OCR)", lambda: loaders["ocr"]().read(_ocr_copy(image), OCROptions()))

    def traffic():
        clf = loaders["traffic"]()
        p.traffic_crops = [(box, clf.classify(crop)) for box, crop in
                           (stop_sign_crops(image, p.detections) if p.detections is not None else [])]
        return clf.classify(image)

    p.traffic_full = attempt("traffic", "Traffic-sign check", traffic)
    p.quantum = attempt("quantum", "Hybrid quantum check", lambda: loaders["quantum"]().classify(image))

    decisions = decide(p)
    notes = []
    if not any(d.suggested for d in decisions):
        notes.append("No analysis produced a reliable result for this image. Try a specific mode with custom settings.")
    return AutoResult(
        model_name="Auto router",
        task="auto",
        latency_ms=(time.perf_counter() - start) * 1000,
        warnings=notes,
        decisions=decisions,
        probes=p,
    )
