"""Static checks of the security and CPU-first rules across all project code.

Parses the source with ``ast`` (comments and docstrings that merely mention
torch.load do not count) so a future edit cannot quietly break a rule.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import config

SOURCES = sorted(
    p
    for folder in ("src", "training", "scripts")
    for p in (config.ROOT_DIR / folder).rglob("*.py")
) + [config.ROOT_DIR / "app.py", config.ROOT_DIR / "config.py"]


def calls(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Call):
            yield node


def dotted(func: ast.expr) -> str:
    parts = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
    return ".".join(reversed(parts))


def keyword(call: ast.Call, name: str):
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value.value if isinstance(kw.value, ast.Constant) else kw.value
    return None


def where(path: Path, node: ast.AST) -> str:
    return f"{path.relative_to(config.ROOT_DIR)}:{node.lineno}"


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_torch_load_is_safe_and_cpu(path):
    for c in calls(path):
        if dotted(c.func) == "torch.load":
            assert keyword(c, "weights_only") is True, f"{where(path, c)}: torch.load without weights_only=True"
            assert keyword(c, "map_location") == "cpu", f"{where(path, c)}: torch.load without map_location='cpu'"


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_no_remote_code_unsafe_deserialisation_or_eval(path):
    banned = {"pickle.load", "pickle.loads", "eval", "exec", "os.system", "torch.hub.load"}
    for c in calls(path):
        name = dotted(c.func)
        assert name not in banned, f"{where(path, c)}: {name} is not allowed"
        if name.endswith("from_pretrained"):
            assert keyword(c, "trust_remote_code") in (None, False), f"{where(path, c)}: trust_remote_code"


def test_hugging_face_models_require_safetensors():
    found = 0
    for path in SOURCES:
        for c in calls(path):
            if dotted(c.func).endswith("Model.from_pretrained"):
                found += 1
                assert keyword(c, "use_safetensors") is True, f"{where(path, c)}: weights must be safetensors"
    assert found, "expected at least one model loaded with from_pretrained"


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: p.name)
def test_cpu_first_no_hard_coded_cuda(path):
    for c in calls(path):
        assert not dotted(c.func).endswith(".cuda"), f"{where(path, c)}: .cuda() call"
        if dotted(c.func) == "easyocr.Reader":
            assert keyword(c, "gpu") is False, f"{where(path, c)}: EasyOCR Reader must use gpu=False"
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Constant) and node.value in ("cuda", "cuda:0"):
            pytest.fail(f"{where(path, node)}: hard-coded CUDA device")


def test_no_secrets_in_source():
    import re

    pattern = re.compile(r"(hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,})")
    for path in SOURCES:
        assert not pattern.search(path.read_text(encoding="utf-8")), f"{path.name}: looks like a hard-coded token"
