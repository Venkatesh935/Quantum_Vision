"""CLIP recognition: pure logic always; real model only if it is already cached."""

from __future__ import annotations

import json
import math

import pytest
from PIL import Image, ImageDraw

import config
from src.general_recognition import (
    build_candidates,
    confidence_band,
    dedupe,
    load_label_pack,
    load_label_packs,
    normalized_entropy,
    parse_custom_labels,
    summarize,
)
from src.model_registry import ModelState, clip_status
from src.results import ConfidenceBand

# ---------------------------------------------------------------- label packs


def test_shipped_packs_load_cleanly():
    packs, errors = load_label_packs()
    assert errors == []
    assert {"animals", "birds", "vehicles", "food", "household", "electronics", "plants", "scenes", "symbols"} <= set(packs)
    for pack in packs.values():
        assert len(pack.labels) >= 10
        assert len(set(x.lower() for x in pack.labels)) == len(pack.labels)


def test_bad_pack_is_reported_not_fatal(tmp_path):
    (tmp_path / "good.json").write_text(json.dumps({"name": "G", "labels": ["a", "b"]}))
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "empty.json").write_text(json.dumps({"labels": []}))
    packs, errors = load_label_packs(tmp_path)
    assert list(packs) == ["good"]
    assert len(errors) == 2


def test_pack_dedupes_case_insensitively(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"labels": ["Dog", "dog", "  cat ", "CAT"]}))
    assert load_label_pack(p).labels == ("Dog", "cat")


def test_parse_custom_labels():
    labels, notes = parse_custom_labels("red apple, green apple\n tomato ;; red apple,")
    assert labels == ["red apple", "green apple", "tomato"]
    assert notes == []


def test_parse_custom_labels_limits():
    labels, notes = parse_custom_labels(",".join(f"x{i}" for i in range(5)) + "," + "y" * 61, limit=3)
    assert labels == ["x0", "x1", "x2"]
    assert len(notes) == 2


def test_build_candidates_modes():
    packs, _ = load_label_packs()
    labels, source = build_candidates(packs, "food", ["Pizza", "rasgulla"], custom_only=False)
    assert labels.count("pizza") == 1 and "rasgulla" in labels  # deduped across pack + custom
    assert "custom" in source
    only, _ = build_candidates(packs, "food", ["a", "b"], custom_only=True)
    assert only == ["a", "b"]
    everything, _ = build_candidates(packs, config.ALL_PACKS_KEY, [], custom_only=False)
    assert len(everything) == len(dedupe(x for p in packs.values() for x in p.labels))


# ---------------------------------------------------------------- scoring rules


def test_entropy_bounds():
    assert normalized_entropy([1.0, 0.0, 0.0]) == 0.0
    assert math.isclose(normalized_entropy([0.25] * 4), 1.0)


@pytest.mark.parametrize(
    ("args", "band"),
    [
        ((0.90, 0.80, 0.10, 0.30, False), ConfidenceBand.HIGH),
        ((0.60, 0.30, 0.30, 0.30, False), ConfidenceBand.MEDIUM),
        ((0.40, 0.30, 0.40, 0.30, False), ConfidenceBand.LOW),
        ((0.60, 0.05, 0.40, 0.30, False), ConfidenceBand.LOW),
        ((0.90, 0.80, 0.10, 0.30, True), ConfidenceBand.UNRELIABLE),  # catch-all won
        ((0.90, 0.80, 0.10, 0.20, False), ConfidenceBand.UNRELIABLE),  # weak cosine
        ((0.15, 0.01, 0.50, 0.30, False), ConfidenceBand.UNRELIABLE),  # low top score
        ((0.30, 0.01, 0.95, 0.30, False), ConfidenceBand.UNRELIABLE),  # flat distribution
    ],
)
def test_confidence_band_rules(args, band):
    got, reasons = confidence_band(*args)
    assert got == band
    assert reasons  # every band explains itself


def test_summarize_ranks_and_uses_best_real_label_cosine():
    out = summarize(
        ["cat", "dog", config.CLIP_REJECT_LABEL],
        [0.2, 0.1, 0.7],
        [0.30, 0.22, 0.25],
        top_k=2,
        reject_label=config.CLIP_REJECT_LABEL,
    )
    assert [s.label for s in out["top_k"]] == [config.CLIP_REJECT_LABEL, "cat"]
    assert out["rejected"] and out["band"] == ConfidenceBand.UNRELIABLE
    assert math.isclose(out["margin"], 0.5)


# ---------------------------------------------------------------- real model (skipped if not cached)

needs_clip = pytest.mark.skipif(
    clip_status().state not in (ModelState.DOWNLOADED, ModelState.LOADED),
    reason="CLIP weights not in the local Hugging Face cache (run the app or scripts/try_clip.py once)",
)


@pytest.fixture(scope="module")
def recognizer(tmp_path_factory):
    from src.model_registry import load_clip

    rec = load_clip()
    rec.cache_dir = tmp_path_factory.mktemp("emb")  # keep test caches out of the project
    return rec


def red_circle() -> Image.Image:
    img = Image.new("RGB", (224, 224), "white")
    ImageDraw.Draw(img).ellipse((40, 40, 184, 184), fill=(220, 20, 20))
    return img


@needs_clip
def test_clip_picks_obvious_label(recognizer):
    res = recognizer.recognize(red_circle(), ["red circle", "blue square", "green triangle"], include_reject=False)
    assert res.top.label == "red circle"
    assert math.isclose(sum(s.score for s in res.all_scores), 1.0, rel_tol=1e-4)
    assert res.model_name == config.CLIP_DISPLAY_NAME and res.latency_ms > 0


@needs_clip
def test_text_embedding_cache_hits_second_time(recognizer):
    labels = ["red circle", "blue square"]
    first = recognizer.recognize(red_circle(), labels)
    second = recognizer.recognize(red_circle(), labels)
    assert not first.text_cache_hit and second.text_cache_hit
    assert first.top.label == second.top.label


@needs_clip
def test_tta_uses_three_views(recognizer):
    res = recognizer.recognize(red_circle(), ["red circle", "blue square"], tta=True)
    assert len(res.tta_views) == 3


@needs_clip
def test_unrelated_short_list_is_not_trusted(recognizer):
    res = recognizer.recognize(red_circle(), ["bus", "truck", "airplane"])
    assert res.band in (ConfidenceBand.UNRELIABLE, ConfidenceBand.LOW)
