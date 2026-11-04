"""Typed result objects shared by every engine and the UI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ConfidenceBand(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    UNRELIABLE = "Unreliable"


@dataclass
class BaseResult:
    model_name: str
    task: str
    latency_ms: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LabelScore:
    label: str
    score: float  # relative match score (softmax over candidates)
    cosine: float  # raw image-text cosine similarity


@dataclass
class RecognitionResult(BaseResult):
    top_k: list[LabelScore] = field(default_factory=list)
    all_scores: list[LabelScore] = field(default_factory=list)  # sorted, every candidate
    band: ConfidenceBand = ConfidenceBand.UNRELIABLE
    band_reasons: list[str] = field(default_factory=list)
    margin: float = 0.0
    entropy: float = 1.0  # normalised to [0, 1]
    rejected: bool = False  # top label was the catch-all
    label_source: str = ""
    n_candidates: int = 0
    templates: list[str] = field(default_factory=list)
    tta_views: list[str] = field(default_factory=list)
    text_cache_hit: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def top(self) -> LabelScore | None:
        return self.top_k[0] if self.top_k else None


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in working-image pixels


@dataclass
class RawDetections:
    """Everything the network returned at permissive settings, before user filtering."""

    model_name: str
    image_size: tuple[int, int]
    detections: list[Detection]
    latency_ms: float


@dataclass
class DetectionResult(BaseResult):
    detections: list[Detection] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)  # most frequent first
    score_threshold: float = 0.5
    iou_threshold: float = 0.5
    n_raw: int = 0
    image_size: tuple[int, int] = (0, 0)

    @property
    def persons(self) -> int:
        return self.counts.get("person", 0)


@dataclass
class QuantumResult(BaseResult):
    supported_classes: list[str] = field(default_factory=list)
    top_k: list[LabelScore] = field(default_factory=list)  # score = calibrated probability
    accepted: bool = False
    reasons: list[str] = field(default_factory=list)
    confidence: float = 0.0
    centroid_distance: float = 0.0
    confidence_threshold: float = 0.0
    distance_threshold: float = 0.0
    temperature: float = 1.0
    measurements: list[float] = field(default_factory=list)  # ⟨Z_i⟩ per qubit
    angles: list[float] = field(default_factory=list)  # encoded rotation angles (angle encodings only)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def top(self) -> LabelScore | None:
        return self.top_k[0] if self.top_k else None


@dataclass
class OCRLine:
    text: str
    confidence: float  # EasyOCR recognizer confidence; not calibrated
    box: list[tuple[float, float]]  # 4 corner points in the processed image


@dataclass
class RawOCR:
    """Every line EasyOCR returned, before the confidence filter."""

    model_name: str
    languages: tuple[str, ...]
    lines: list[OCRLine]
    preprocessing: list[str]
    processed_size: tuple[int, int]
    latency_ms: float
    processed_image: Any = field(default=None, repr=False)  # PIL image EasyOCR actually read


@dataclass
class OCRResult(BaseResult):
    languages: tuple[str, ...] = ()
    lines: list[OCRLine] = field(default_factory=list)  # kept, in reading order
    full_text: str = ""
    mean_confidence: float = 0.0
    min_confidence: float = 0.0
    n_raw: int = 0
    reliable: bool = False
