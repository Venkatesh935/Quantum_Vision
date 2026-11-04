"""Auto routing: every rule in decide(), probe failure handling, stop-sign cropping."""

from __future__ import annotations

from PIL import Image

import config
from src.image_router import Probes, decide, run_probes, stop_sign_crops, text_area_fraction
from src.results import (
    ConfidenceBand,
    Detection,
    LabelScore,
    OCRLine,
    QuantumResult,
    RawDetections,
    RawOCR,
    RecognitionResult,
)
from src.traffic_signs import TrafficSignResult


def by_mode(decisions) -> dict:
    return {d.mode: d for d in decisions}


def clip(label: str, band=ConfidenceBand.HIGH) -> RecognitionResult:
    return RecognitionResult("CLIP", "general_recognition", 1.0, top_k=[LabelScore(label, 0.9, 0.3)], band=band)


def dets(*items, size=(400, 300)) -> RawDetections:
    return RawDetections("det", size, [Detection(label, score, box) for label, score, box in items], 1.0)


def ocr(*lines, size=(400, 200)) -> RawOCR:
    return RawOCR("EasyOCR", ("en",), [OCRLine(t, c, box) for t, c, box in lines], ["none"], size, 1.0)


def rect(x1, y1, x2, y2):
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def sign(accepted: bool, label="Stop", conf=0.99) -> TrafficSignResult:
    return TrafficSignResult("GTSRB CNN", "traffic_sign", 1.0, top_k=[LabelScore(label, conf, 0)], accepted=accepted,
                             confidence=conf)


def quantum(label: str, accepted=True) -> QuantumResult:
    return QuantumResult("hybrid", "hybrid_quantum", 1.0, supported_classes=list(config.QUANTUM_CLASSES),
                         top_k=[LabelScore(label, 0.95, 0)], accepted=accepted, confidence=0.95)


# ---------------------------------------------------------------- OCR rules


def test_readable_english_text_routes_to_ocr():
    d = by_mode(decide(Probes(ocr=ocr(("HELLO WORLD", 0.9, rect(10, 10, 200, 40))))))["ocr"]
    assert d.suggested and "readable text" in d.reasons[0]


def test_unreadable_text_regions_route_to_ocr_with_script_hint():
    p = Probes(ocr=ocr(("xq", 0.1, rect(0, 0, 200, 40)), ("zz", 0.12, rect(0, 60, 200, 100))))
    assert text_area_fraction(p.ocr) >= config.ROUTER_TEXT_REGION_MIN_AREA
    d = by_mode(decide(p))["ocr"]
    assert d.suggested and "another script" in d.reasons[0]


def test_single_unreadable_line_counts_when_large_enough():
    big = Probes(ocr=ocr(("xq", 0.1, rect(0, 0, 300, 80))))  # one line of another script: 30% of the image
    assert by_mode(decide(big))["ocr"].suggested
    small = Probes(ocr=ocr(("xq", 0.1, rect(0, 0, 60, 20))))  # a speck: 1.5%
    assert not by_mode(decide(small))["ocr"].suggested


# ---------------------------------------------------------------- detection rules


def test_key_class_routes_to_detection():
    d = by_mode(decide(Probes(detections=dets(("dog", 0.9, (0, 0, 50, 50))))))["detection"]
    assert d.suggested


def test_few_non_key_boxes_are_ignored_but_many_count():
    two = dets(("scissors", 0.71, (0, 0, 300, 200)), ("scissors", 0.65, (50, 0, 380, 180)))
    assert not by_mode(decide(Probes(detections=two)))["detection"].suggested
    three = dets(*[("book", 0.9, (i * 60, 0, i * 60 + 50, 40)) for i in range(3)])
    assert by_mode(decide(Probes(detections=three)))["detection"].suggested


def test_low_scores_are_below_router_threshold():
    low = dets(("person", config.ROUTER_DETECTION_SCORE - 0.05, (0, 0, 50, 90)))
    assert not by_mode(decide(Probes(detections=low)))["detection"].suggested


# ---------------------------------------------------------------- general / traffic / quantum rules


def test_general_follows_clip_band():
    assert by_mode(decide(Probes(clip=clip("bus"))))["general"].suggested
    assert by_mode(decide(Probes(clip=clip("bus", ConfidenceBand.MEDIUM))))["general"].suggested
    low = by_mode(decide(Probes(clip=clip("television", ConfidenceBand.LOW))))["general"]
    assert not low.suggested and "low-confidence" in low.reasons[0]
    assert not by_mode(decide(Probes(clip=clip("vase", ConfidenceBand.UNRELIABLE))))["general"].suggested


def test_sign_close_up_digits_do_not_trigger_ocr():
    region = ocr(("3O", 0.1, rect(100, 60, 300, 140)))  # unreadable "30" on a sign: 20% of the image
    on_sign = Probes(ocr=region, traffic_full=sign(True, "Speed limit (30km/h)"))
    d = by_mode(decide(on_sign))
    assert d["traffic"].suggested and not d["ocr"].suggested and "sign" in d["ocr"].reasons[0]
    # Readable text on a sign (e.g. STOP) is still offered, and the same region without a sign still counts.
    readable = Probes(ocr=ocr(("STOP", 0.95, rect(100, 60, 300, 140))), traffic_full=sign(True))
    assert by_mode(decide(readable))["ocr"].suggested
    assert by_mode(decide(Probes(ocr=region)))["ocr"].suggested


def test_traffic_from_accepted_stop_sign_crop_or_whole_image():
    crop_ok = Probes(traffic_full=sign(False), traffic_crops=[((0, 0, 10, 10), sign(True))])
    assert "stop sign was detected" in by_mode(decide(crop_ok))["traffic"].reasons[0]
    whole_ok = Probes(traffic_full=sign(True, "Yield"))
    assert by_mode(decide(whole_ok))["traffic"].suggested
    crop_rejected = Probes(traffic_full=sign(False), traffic_crops=[((0, 0, 10, 10), sign(False))])
    assert not by_mode(decide(crop_rejected))["traffic"].suggested


def test_quantum_requires_clip_agreement():
    assert by_mode(decide(Probes(quantum=quantum("cat"), clip=clip("kitten"))))["quantum"].suggested
    assert not by_mode(decide(Probes(quantum=quantum("cat"), clip=clip("painting"))))["quantum"].suggested
    assert not by_mode(decide(Probes(quantum=quantum("cat"), clip=clip("kitten", ConfidenceBand.UNRELIABLE))))["quantum"].suggested
    assert not by_mode(decide(Probes(quantum=quantum("cat", accepted=False), clip=clip("cat"))))["quantum"].suggested


def test_every_mode_always_gets_a_reason_and_suggested_come_first():
    decisions = decide(Probes(clip=clip("bus"), detections=dets(("bus", 0.9, (0, 0, 99, 99)))))
    assert {d.mode for d in decisions} == {"ocr", "traffic", "detection", "quantum", "general"}
    assert all(d.reasons for d in decisions)
    flags = [d.suggested for d in decisions]
    assert flags == sorted(flags, reverse=True)


# ---------------------------------------------------------------- probes


class FakeCLIP:
    def recognize(self, image, labels, **kw):
        return clip("bus")


def boom():
    raise RuntimeError("model missing")


def test_failing_engines_are_skipped_not_fatal():
    loaders = {"clip": lambda: FakeCLIP(), "detector": boom, "ocr": boom, "traffic": boom, "quantum": boom}
    res = run_probes(Image.new("RGB", (64, 64)), loaders, ["bus", "car"])
    assert set(res.probes.skipped) == {"detection", "ocr", "traffic", "quantum"}
    assert [d.mode for d in res.suggested] == ["general"]
    assert "model missing" in res.probes.skipped["ocr"]
    assert res.to_dict()["decisions"]  # exportable without images


def test_stop_sign_crop_has_margin_and_stays_inside_image():
    img = Image.new("RGB", (200, 100))
    crops = stop_sign_crops(img, dets(("stop sign", 0.95, (150, 10, 195, 60)), ("car", 0.9, (0, 0, 50, 50)), size=img.size))
    assert len(crops) == 1
    (x1, y1, x2, y2), crop = crops[0]
    assert x1 < 150 and y1 < 10 and x2 == 200 and y2 > 60
    assert crop.size == (round(x2 - x1), round(y2 - y1))
