"""Hybrid CNN–quantum classifier.

image → ResNet18 (frozen, ImageNet) → 512-d features → standardise
      → Linear → tanh·π (angle) or raw (amplitude) → quantum encoding
      → variational circuit (n_layers) → ⟨Z_i⟩ per qubit → Linear → logits

The circuit is simulated exactly on the CPU by PennyLane's ``default.qubit``
with ``diff_method="backprop"``. Simulation gives no speed-up: the cost grows
as 2^n_qubits. The quantum layer is here as a research component, evaluated
against parameter-matched classical baselines.
"""

from __future__ import annotations

import math

import pennylane as qml
import torch
import torch.nn as nn

ENCODINGS = {
    "angle_y": "AngleEmbedding, RY rotations (one feature per qubit)",
    "angle_x": "AngleEmbedding, RX rotations (one feature per qubit)",
    "amplitude": "AmplitudeEmbedding (2^n features in the state amplitudes)",
}
ENTANGLERS = {
    "strong": "StronglyEntanglingLayers (Rot gates + CNOT ring with varying range)",
    "basic": "BasicEntanglerLayers (RX + CNOT ring)",
    "legacy": "Your original circuit: RX, RZ per qubit + CNOT chain closed into a ring",
}


def encoding_dim(encoding: str, n_qubits: int) -> int:
    return 2**n_qubits if encoding == "amplitude" else n_qubits


def weight_shape(entangler: str, n_qubits: int, n_layers: int) -> tuple[int, ...]:
    if entangler == "strong":
        return qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
    if entangler == "basic":
        return qml.BasicEntanglerLayers.shape(n_layers=n_layers, n_wires=n_qubits)
    if entangler == "legacy":
        return (n_layers, n_qubits, 2)
    raise ValueError(f"unknown entangler {entangler!r}")


def _legacy_layers(weights, wires):
    """The circuit from the original Quantum Vision model.py, generalised to n qubits."""
    n = len(wires)
    for layer in range(weights.shape[0]):
        for i in wires:
            qml.RX(weights[layer, i, 0], wires=i)
            qml.RZ(weights[layer, i, 1], wires=i)
        for i in range(n - 1):
            qml.CNOT(wires=[i, i + 1])
        if n > 2:
            qml.CNOT(wires=[n - 1, 0])


def make_qnode(n_qubits: int, n_layers: int, encoding: str, entangler: str) -> qml.QNode:
    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding {encoding!r}")
    weight_shape(entangler, n_qubits, n_layers)  # validates entangler
    dev = qml.device("default.qubit", wires=n_qubits)
    wires = list(range(n_qubits))

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        if encoding == "amplitude":
            qml.AmplitudeEmbedding(inputs, wires=wires, normalize=True)
        else:
            qml.AngleEmbedding(inputs, wires=wires, rotation="Y" if encoding == "angle_y" else "X")
        if entangler == "strong":
            qml.StronglyEntanglingLayers(weights, wires=wires)
        elif entangler == "basic":
            qml.BasicEntanglerLayers(weights, wires=wires)
        else:
            _legacy_layers(weights, wires)
        return [qml.expval(qml.PauliZ(i)) for i in wires]

    return circuit


class QuantumLayer(nn.Module):
    """TorchLayer wrapper. Accepts a batch (B, encoding_dim) and returns ⟨Z⟩ of shape (B, n_qubits)."""

    def __init__(self, n_qubits: int, n_layers: int, encoding: str = "angle_y", entangler: str = "strong"):
        super().__init__()
        self.n_qubits, self.n_layers, self.encoding, self.entangler = n_qubits, n_layers, encoding, entangler
        self.qnode = make_qnode(n_qubits, n_layers, encoding, entangler)
        self.layer = qml.qnn.TorchLayer(self.qnode, {"weights": weight_shape(entangler, n_qubits, n_layers)})

    @property
    def weights(self) -> torch.nn.Parameter:
        return self.layer.weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.encoding == "amplitude":
            x = x + 1e-6  # an all-zero vector cannot be normalised into a quantum state
        out = self.layer(x)
        return out.float()


class HybridQuantumHead(nn.Module):
    """Trainable part on top of cached backbone features: projection → circuit → classifier."""

    def __init__(
        self,
        num_classes: int,
        n_qubits: int = 4,
        n_layers: int = 2,
        encoding: str = "angle_y",
        entangler: str = "strong",
        feature_dim: int = 512,
    ):
        super().__init__()
        self.encoding = encoding
        self.projection = nn.Linear(feature_dim, encoding_dim(encoding, n_qubits))
        self.quantum = QuantumLayer(n_qubits, n_layers, encoding, entangler)
        self.classifier = nn.Linear(n_qubits, num_classes)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        z = self.projection(features)
        return z if self.encoding == "amplitude" else torch.tanh(z) * math.pi  # angles in [-π, π]

    def measurements(self, features: torch.Tensor) -> torch.Tensor:
        return self.quantum(self.encode(features))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.measurements(features))


def quantum_parameter_count(head: HybridQuantumHead) -> int:
    return head.quantum.weights.numel()


# ====================================================================== frozen backbone

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_backbone_input(images: torch.Tensor, size: int = 224) -> torch.Tensor:
    """uint8 (N, H, W, 3) → normalised float (N, 3, size, size).

    Centre-crops to a square, then resizes with antialiasing. The same function
    prepares CIFAR's 32×32 training images and uploaded photos in the app.
    """
    import torch.nn.functional as F

    x = images.permute(0, 3, 1, 2).float() / 255.0
    h, w = x.shape[-2:]
    s = min(h, w)
    top, left = (h - s) // 2, (w - s) // 2
    x = x[..., top : top + s, left : left + s]
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def load_backbone() -> nn.Module:
    """ResNet18 with ImageNet weights, classifier removed, frozen, eval mode."""
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.inference_mode()
def extract_features(backbone: nn.Module, images, batch_size: int = 64, size: int = 224, progress=None) -> torch.Tensor:
    """uint8 numpy/tensor (N, H, W, 3) → (N, 512) features."""
    images = torch.as_tensor(images)
    out = []
    for i in range(0, len(images), batch_size):
        out.append(backbone(to_backbone_input(images[i : i + batch_size], size)))
        if progress:
            progress(min(i + batch_size, len(images)), len(images))
    return torch.cat(out)


def _draw_args(n_qubits: int, n_layers: int, encoding: str, entangler: str):
    inputs = torch.full((encoding_dim(encoding, n_qubits),), 0.5)
    weights = torch.zeros(weight_shape(entangler, n_qubits, n_layers))
    return make_qnode(n_qubits, n_layers, encoding, entangler), inputs, weights


def draw_circuit_text(n_qubits: int, n_layers: int, encoding: str, entangler: str) -> str:
    """Text diagram with templates expanded into the gates the simulator runs."""
    qnode, inputs, weights = _draw_args(n_qubits, n_layers, encoding, entangler)
    return qml.draw(qnode, decimals=None, level="device", show_matrices=False)(inputs, weights)


def draw_circuit_figure(n_qubits: int, n_layers: int, encoding: str, entangler: str):
    """Matplotlib figure (qml.draw_mpl) with templates expanded into gates."""
    import matplotlib

    matplotlib.use("Agg")
    qnode, inputs, weights = _draw_args(n_qubits, n_layers, encoding, entangler)
    fig, _ = qml.draw_mpl(qnode, decimals=None, style="black_white", level="device")(inputs, weights)
    return fig
