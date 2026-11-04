"""Hybrid quantum model: shapes, trainability of the circuit, batching, baselines, checkpoint."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

import config
from src.classical_model import ClassicalMatchedHead, LinearProbe, NoMiddleHead, matched_hidden_size, parameter_count
from src.quantum_model import (
    ENCODINGS,
    ENTANGLERS,
    HybridQuantumHead,
    QuantumLayer,
    draw_circuit_text,
    encoding_dim,
    quantum_parameter_count,
    to_backbone_input,
    weight_shape,
)

COMBOS = list(itertools.product(ENCODINGS, ENTANGLERS))


@pytest.mark.parametrize(("encoding", "entangler"), COMBOS)
def test_head_shapes(encoding, entangler):
    head = HybridQuantumHead(4, n_qubits=3, n_layers=2, encoding=encoding, entangler=entangler)
    x = torch.randn(5, 512)
    assert head(x).shape == (5, 4)
    z = head.measurements(x)
    assert z.shape == (5, 3)
    assert torch.all(z.abs() <= 1.0 + 1e-5)  # ⟨Z⟩ lies in [-1, 1]


@pytest.mark.parametrize(("encoding", "entangler"), COMBOS)
def test_quantum_weights_get_gradients_and_change(encoding, entangler):
    torch.manual_seed(0)
    head = HybridQuantumHead(4, n_qubits=3, n_layers=2, encoding=encoding, entangler=entangler)
    before = head.quantum.weights.detach().clone()
    opt = torch.optim.SGD(head.parameters(), lr=0.1)
    loss = torch.nn.functional.cross_entropy(head(torch.randn(8, 512)), torch.randint(0, 4, (8,)))
    loss.backward()
    grad = head.quantum.weights.grad
    assert grad is not None and grad.abs().sum() > 0
    opt.step()
    assert not torch.allclose(before, head.quantum.weights.detach())


def test_batched_equals_per_sample():
    torch.manual_seed(1)
    layer = QuantumLayer(3, 2)
    x = torch.rand(4, 3) * 3
    batched = layer(x)
    single = torch.stack([layer(row.unsqueeze(0))[0] for row in x])
    assert torch.allclose(batched, single, atol=1e-6)


def test_angles_are_bounded():
    head = HybridQuantumHead(4, 4, 1)
    angles = head.encode(torch.randn(10, 512) * 100)
    assert angles.abs().max() <= np.pi + 1e-6


def test_weight_shapes_and_counts():
    assert weight_shape("strong", 4, 2) == (2, 4, 3)
    assert weight_shape("basic", 4, 2) == (2, 4)
    assert weight_shape("legacy", 4, 2) == (2, 4, 2)
    assert encoding_dim("amplitude", 3) == 8 and encoding_dim("angle_y", 3) == 3
    assert quantum_parameter_count(HybridQuantumHead(4, 4, 2)) == 24


def test_legacy_circuit_matches_original_structure():
    text = draw_circuit_text(3, 1, "angle_y", "legacy")
    assert text.count("RX") == 3 and text.count("RZ") == 3 and text.count("RY") == 3
    assert text.count("●") == 3  # CNOT chain 0→1, 1→2 plus the ring 2→0


@pytest.mark.parametrize("n_qubits", [2, 4, 6, 8])
def test_classical_baseline_parameter_match(n_qubits):
    target = int(np.prod(weight_shape("strong", n_qubits, 2)))
    head = ClassicalMatchedHead(4, n_qubits, target)
    h = matched_hidden_size(n_qubits, target)
    assert head.middle_parameter_count() == h * (2 * n_qubits + 1) + n_qubits
    # within one hidden unit of the circuit's parameter count
    assert abs(head.middle_parameter_count() - target) <= 2 * n_qubits + 1


def test_baselines_forward():
    x = torch.randn(3, 512)
    for model in (ClassicalMatchedHead(4, 4, 24), NoMiddleHead(4, 4), LinearProbe(4)):
        assert model(x).shape == (3, 4)
    assert parameter_count(LinearProbe(4)) == 512 * 4 + 4


def test_backbone_input_crop_and_normalise():
    imgs = torch.full((2, 40, 60, 3), 255, dtype=torch.uint8)
    x = to_backbone_input(imgs, size=32)
    assert x.shape == (2, 3, 32, 32)
    expected = (1.0 - 0.485) / 0.229
    assert torch.allclose(x[:, 0], torch.full_like(x[:, 0], expected), atol=1e-4)


def test_checkpoint_round_trip_weights_only(tmp_path):
    from src.quantum_inference import QuantumClassifier

    torch.manual_seed(0)
    head = HybridQuantumHead(4, 4, 2)
    ckpt = {
        "state_dict": head.state_dict(),
        "class_names": list(config.QUANTUM_CLASSES),
        "config": {**config.QUANTUM_DEFAULT, "input_size": 32,
                   "feature_mean": torch.zeros(512), "feature_std": torch.ones(512)},
        "temperature": 1.2,
        "centroids": torch.randn(4, 512),
        "ood": {"confidence_threshold": 0.5, "distance_threshold": 0.5},
        "seed": 0,
    }
    path = tmp_path / "q.pt"
    torch.save(ckpt, path)
    clf = QuantumClassifier.from_file(path, backbone=torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LazyLinear(512)))
    x = torch.randn(3, 512)
    assert torch.allclose(clf.head(x), head(x), atol=1e-6)  # same weights after reload


def test_partial_runs_round_trip(tmp_path):
    from training.train_quantum import append_partial, load_partial

    row = {"group": "qubits", "model": "hybrid q2 L2 angle_y strong", "kind": "hybrid", "n_qubits": 2, "n_layers": 2,
           "encoding": "angle_y", "entangler": "strong", "seed": 1, "params_total": 1050, "params_middle": 12,
           "best_epoch": 7, "val_acc": 0.75, "test_acc": 0.7, "macro_f1": 0.69, "temperature": 0.5}
    path = tmp_path / "partial.csv"
    append_partial(path, row, epochs=20)
    append_partial(path, {**row, "seed": 2}, epochs=5)  # different epochs: must not be reused
    loaded = load_partial(path, epochs=20)
    assert list(loaded) == [("hybrid q2 L2 angle_y strong", 1)]
    assert loaded[("hybrid q2 L2 angle_y strong", 1)] == row  # types restored exactly


needs_ckpt = pytest.mark.skipif(not config.QUANTUM_CHECKPOINT.exists(), reason="run training/train_quantum.py first")


@needs_ckpt
def test_trained_checkpoint_loads_and_rejects_noise():
    from PIL import Image

    from src.quantum_inference import QuantumClassifier

    clf = QuantumClassifier.from_file()
    rng = np.random.default_rng(0)
    res = clf.classify(Image.fromarray(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)))
    assert not res.accepted
    assert len(res.measurements) == clf.config["n_qubits"]
