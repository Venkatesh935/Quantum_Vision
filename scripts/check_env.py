"""QVision AI - environment check.

Run from the project root with the venv active:
    python scripts/check_env.py

Prints versions of every core dependency, confirms the CPU PyTorch build,
and runs a tiny PennyLane circuit forward + backward through TorchLayer.
Exits with code 1 if anything required is missing or broken.
"""

from __future__ import annotations

import importlib
import platform
import sys
import time
from importlib import metadata

REQUIRED = [
    # (import name, distribution name)
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("pennylane", "pennylane"),
    ("streamlit", "streamlit"),
    ("transformers", "transformers"),
    ("safetensors", "safetensors"),
    ("easyocr", "easyocr"),
    ("plotly", "plotly"),
    ("PIL", "pillow"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("cv2", "opencv-python-headless"),
    ("pytest", "pytest"),
    ("dotenv", "python-dotenv"),
]

OK = "[ OK ]"
FAIL = "[FAIL]"
WARN = "[WARN]"


def dist_version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "?"


def check_imports() -> list[str]:
    failures = []
    print("\n== Packages ==")
    for module, dist in REQUIRED:
        try:
            importlib.import_module(module)
            print(f"{OK} {dist:<24} {dist_version(dist)}")
        except Exception as exc:  # noqa: BLE001 - report every failure kind
            failures.append(dist)
            print(f"{FAIL} {dist:<24} {type(exc).__name__}: {exc}")
    return failures


def check_torch() -> list[str]:
    import torch

    failures = []
    print("\n== PyTorch ==")
    print(f"     version            {torch.__version__}")
    print(f"     CUDA available     {torch.cuda.is_available()}")
    print(f"     threads            {torch.get_num_threads()}")
    if torch.cuda.is_available():
        print(f"{WARN} CUDA build detected; project targets CPU but this still works.")
    x = torch.randn(64, 64, requires_grad=True)
    (x @ x).sum().backward()
    if x.grad is None:
        failures.append("torch autograd")
        print(f"{FAIL} autograd produced no gradient")
    else:
        print(f"{OK} matmul + autograd")
    return failures


def check_quantum() -> list[str]:
    import pennylane as qml
    import torch

    print("\n== PennyLane tiny circuit (2 qubits, 1 layer, backprop) ==")
    n_qubits, n_layers = 2, 1
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    shapes = {"weights": qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)}
    try:
        layer = qml.qnn.TorchLayer(circuit, shapes)
    except AttributeError as exc:
        print(f"{FAIL} qml.qnn.TorchLayer unavailable in this PennyLane version: {exc}")
        return ["pennylane TorchLayer"]

    torch.manual_seed(0)
    inputs = torch.rand(3, n_qubits) * torch.pi  # batch of 3
    start = time.perf_counter()
    out = layer(inputs)
    out.sum().backward()
    elapsed_ms = (time.perf_counter() - start) * 1000

    grad = layer.weights.grad
    print(f"     output shape       {tuple(out.shape)}  (expected (3, {n_qubits}))")
    print(f"     output values      {out.detach().numpy().round(4).tolist()}")
    print(f"     weight grad norm   {grad.norm().item():.6f}" if grad is not None else "     weight grad        None")
    print(f"     forward+backward   {elapsed_ms:.1f} ms")

    failures = []
    if tuple(out.shape) != (3, n_qubits):
        failures.append("quantum output shape")
    if grad is None or grad.abs().sum().item() == 0.0:
        failures.append("quantum gradients")
    if failures:
        print(f"{FAIL} quantum check: {', '.join(failures)}")
    else:
        print(f"{OK} forward + backward, non-zero gradients")
    return failures


def main() -> int:
    print("== System ==")
    print(f"     python             {sys.version.split()[0]} ({sys.executable})")
    print(f"     platform           {platform.platform()}")
    in_venv = sys.prefix != sys.base_prefix
    print(f"{OK if in_venv else WARN} virtual env active  {in_venv}")
    if sys.version_info[:2] != (3, 12):
        print(f"{WARN} project is tested on Python 3.12; you are on {sys.version_info.major}.{sys.version_info.minor}")

    failures = check_imports()
    if "torch" not in failures:
        failures += check_torch()
    if "torch" not in failures and "pennylane" not in failures:
        failures += check_quantum()

    print("\n== Result ==")
    if failures:
        print(f"{FAIL} {len(failures)} problem(s): {', '.join(failures)}")
        return 1
    print(f"{OK} environment ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
