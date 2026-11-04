"""Traffic signs: calibration maths, split, model, checkpoint round-trip, OOD rejection logic."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

import config
from src.calibration import calibration_report, expected_calibration_error, fit_temperature, reliability_bins
from src.traffic_signs import TrafficSignClassifier, TrafficSignNet, load_class_names, to_tensor
from training.datasets import block_split, synthetic_ood
from training.metrics import classification_metrics, risk_coverage

# ---------------------------------------------------------------- calibration


def test_ece_perfect_and_overconfident():
    conf = np.array([0.9] * 10)
    assert expected_calibration_error(conf, np.array([1] * 9 + [0])) == pytest.approx(0.0, abs=1e-9)
    assert expected_calibration_error(conf, np.array([1] * 5 + [0] * 5)) == pytest.approx(0.4)


def test_reliability_bins_keep_empty_bins():
    bins = reliability_bins(np.array([0.95, 0.96]), np.array([1, 0]), n_bins=10)
    assert len(bins) == 10 and bins[-1]["count"] == 2 and bins[0]["count"] == 0


def test_temperature_cools_overconfident_logits():
    torch.manual_seed(0)
    labels = torch.randint(0, 5, (2000,))
    logits = torch.randn(2000, 5)
    logits[torch.arange(2000), labels] += 1.0  # some signal...
    logits *= 6.0  # ...but far too confident
    t = fit_temperature(logits, labels)
    assert t > 2.0
    rep = calibration_report(logits, labels, t)
    assert rep["calibrated"]["ece"] < rep["uncalibrated"]["ece"]
    assert rep["calibrated"]["accuracy"] == rep["uncalibrated"]["accuracy"]  # T never changes the argmax


# ---------------------------------------------------------------- data helpers


def test_block_split_is_disjoint_stratified_and_contiguous():
    labels = np.repeat(np.arange(3), 300)
    tr, va = block_split(labels, 0.2, block=30, seed=1)
    assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(labels)
    for c in range(3):
        assert np.isin(np.flatnonzero(labels == c), va).sum() == 60  # 2 of 10 blocks per class
    starts = va[np.r_[True, np.diff(va) != 1]]
    assert all(s % 30 == 0 for s in starts)  # held-out runs start on block boundaries


def test_block_split_reproducible():
    labels = np.repeat(np.arange(4), 100)
    assert np.array_equal(block_split(labels, 0.15, 10, 7)[1], block_split(labels, 0.15, 10, 7)[1])


def test_synthetic_ood_shapes():
    x = synthetic_ood(10, 48)
    assert x.shape == (10, 48, 48, 3) and x.dtype == np.uint8


def test_metrics_and_risk_coverage():
    m = classification_metrics(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]), ["a", "b", "c"])
    assert m["accuracy"] == 0.75 and len(m["confusion_matrix"]) == 3
    rc = risk_coverage(np.array([0.2, 0.9]), np.array([0, 1]), points=3)
    assert rc[0]["coverage"] == 1.0 and rc[-1]["coverage"] == 0.0 and rc[1]["accuracy_on_accepted"] == 1.0


# ---------------------------------------------------------------- model / checkpoint


def test_class_names():
    names = load_class_names()
    assert len(names) == 43 and names[14] == "Stop"


def test_model_shapes_and_gradients():
    model = TrafficSignNet()
    x = torch.randn(4, 3, config.GTSRB_IMAGE_SIZE, config.GTSRB_IMAGE_SIZE)
    assert model(x).shape == (4, 43)
    assert model.forward_features(x).shape == (4, TrafficSignNet.FEATURE_DIM)
    model(x).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def fake_checkpoint(conf_thr=0.5, dist_thr=0.5) -> dict:
    torch.manual_seed(0)
    model = TrafficSignNet()
    return {
        "state_dict": model.state_dict(),
        "class_names": load_class_names(),
        "config": {"image_size": 48, "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25], "dropout": 0.3},
        "temperature": 1.5,
        "centroids": torch.randn(43, TrafficSignNet.FEATURE_DIM),
        "ood": {"confidence_threshold": conf_thr, "distance_threshold": dist_thr},
        "seed": 0,
    }


def test_checkpoint_round_trip_with_weights_only(tmp_path):
    path = tmp_path / "ckpt.pt"
    torch.save(fake_checkpoint(), path)
    clf = TrafficSignClassifier.from_file(path)  # uses weights_only=True
    res = clf.classify(Image.new("RGB", (60, 60), "red"))
    assert len(res.top_k) == 3 and 0.0 <= res.confidence <= 1.0
    assert res.temperature == 1.5


def test_rejection_reasons():
    img = Image.new("RGB", (60, 60), "red")
    strict = TrafficSignClassifier(fake_checkpoint(conf_thr=1.01, dist_thr=-1.0)).classify(img)
    assert not strict.accepted and len(strict.reasons) == 2 and strict.warnings
    lenient = TrafficSignClassifier(fake_checkpoint(conf_thr=0.0, dist_thr=3.0)).classify(img)
    assert lenient.accepted and not lenient.reasons


def test_preprocessing_matches_training_normalisation():
    x = to_tensor(Image.new("RGB", (10, 10), (128, 128, 128)), [0.5] * 3, [0.25] * 3)
    assert x.shape == (1, 3, 48, 48)
    assert torch.allclose(x, torch.full_like(x, (128 / 255 - 0.5) / 0.25), atol=1e-6)


# ---------------------------------------------------------------- trained checkpoint (skipped until trained)

needs_ckpt = pytest.mark.skipif(not config.GTSRB_CHECKPOINT.exists(), reason="run training/train_gtsrb.py first")


@needs_ckpt
def test_trained_checkpoint_rejects_noise():
    clf = TrafficSignClassifier.from_file()
    rng = np.random.default_rng(0)
    rejected = sum(
        not clf.classify(Image.fromarray(rng.integers(0, 256, (48, 48, 3), dtype=np.uint8))).accepted
        for _ in range(20)
    )
    assert rejected >= 18
