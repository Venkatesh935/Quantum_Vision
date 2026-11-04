"""Missing weights, offline / no-network behaviour and unsafe checkpoints.

Every failure must surface as ModelLoadError with a next step, never a raw
traceback. The network is blocked by patching sockets, so these tests prove
what happens without internet, not just with HF_HUB_OFFLINE set.
"""

from __future__ import annotations

import os
import socket

import pytest
import torch

import config
from src import model_registry as reg
from src.model_registry import ModelLoadError, ModelState


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise OSError("network blocked by test")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


class Evil:
    """Pickles to a call of os.mkdir: a stand-in for code hidden in a checkpoint."""

    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return os.mkdir, (self.marker,)


def write_code_checkpoint(path, tmp_path) -> str:
    marker = str(tmp_path / "code_ran")
    torch.save({"weights": Evil(marker)}, path)
    return marker


def assert_actionable(err: ModelLoadError, *hint_words: str) -> None:
    assert err.message and err.hint
    for word in hint_words:
        assert word in err.hint


# ---------------------------------------------------------------- CLIP


def test_clip_unknown_model_offline_says_how_to_fix(monkeypatch, no_network):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ModelLoadError) as exc:
        reg.load_clip("qvision-test/not-a-real-model", revision=None)
    assert_actionable(exc.value, "HF_HUB_OFFLINE")


def test_clip_unknown_model_without_network_says_check_internet(monkeypatch, no_network):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(ModelLoadError) as exc:
        reg.load_clip("qvision-test/not-a-real-model", revision=None)
    assert_actionable(exc.value, "internet")


def test_clip_status_offline_and_not_cached(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(reg, "_hf_cached", lambda *a, **k: False)
    monkeypatch.setattr(reg, "_LOADED", set())
    assert reg.clip_status().state == ModelState.UNAVAILABLE


@pytest.mark.skipif(not reg._hf_cached(config.CLIP_MODEL_ID, config.CLIP_REVISION), reason="CLIP not cached")
def test_cached_clip_loads_with_network_blocked(monkeypatch, no_network):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)  # no offline flag: must fall back to the cache by itself
    recognizer = reg.load_clip()
    assert next(recognizer.model.parameters()).device.type == "cpu"


# ---------------------------------------------------------------- detector


@pytest.fixture
def empty_torch_hub(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    monkeypatch.setattr(reg, "_LOADED", set())
    return tmp_path


def test_detector_not_downloaded_status(empty_torch_hub):
    assert reg.detector_status().state == ModelState.NOT_DOWNLOADED


def test_detector_download_without_network(empty_torch_hub, no_network):
    with pytest.raises(ModelLoadError) as exc:
        reg.load_detector()
    assert_actionable(exc.value, "internet")


def test_detector_corrupt_cached_file(empty_torch_hub):
    name = os.path.basename(reg._detector_weights().url)
    (empty_torch_hub / "checkpoints").mkdir()
    (empty_torch_hub / "checkpoints" / name).write_bytes(b"not a checkpoint" * 100)
    with pytest.raises(ModelLoadError) as exc:
        reg.load_detector()
    assert_actionable(exc.value, "Delete")


# ---------------------------------------------------------------- checkpoints trained in this project


CHECKPOINTS = [
    ("GTSRB_CHECKPOINT", reg.traffic_status, reg.load_traffic, "train_gtsrb.py"),
    ("QUANTUM_CHECKPOINT", reg.quantum_status, reg.load_quantum, "train_quantum.py"),
]


@pytest.mark.parametrize("attr,status_fn,load_fn,script", CHECKPOINTS)
def test_untrained_model_points_to_training_script(monkeypatch, tmp_path, attr, status_fn, load_fn, script):
    monkeypatch.setattr(config, attr, tmp_path / "missing.pt")
    monkeypatch.setattr(reg, "_LOADED", set())
    status = status_fn()
    assert status.state == ModelState.UNAVAILABLE and script in status.detail
    with pytest.raises(ModelLoadError) as exc:
        load_fn()
    assert_actionable(exc.value, script)


@pytest.mark.parametrize("attr,status_fn,load_fn,script", CHECKPOINTS)
def test_corrupt_checkpoint_asks_for_retraining(monkeypatch, tmp_path, attr, status_fn, load_fn, script):
    path = tmp_path / "corrupt.pt"
    path.write_bytes(b"\x00garbage" * 64)
    monkeypatch.setattr(config, attr, path)
    with pytest.raises(ModelLoadError) as exc:
        load_fn()
    assert_actionable(exc.value, script)


@pytest.mark.parametrize("attr,status_fn,load_fn,script", CHECKPOINTS)
def test_checkpoint_with_code_is_refused_and_never_runs(monkeypatch, tmp_path, attr, status_fn, load_fn, script):
    path = tmp_path / "evil.pt"
    marker = write_code_checkpoint(path, tmp_path)
    monkeypatch.setattr(config, attr, path)
    with pytest.raises(ModelLoadError):
        load_fn()
    assert not os.path.exists(marker)


# ---------------------------------------------------------------- OCR weights


@pytest.fixture
def empty_ocr_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(reg, "ocr_model_dir", lambda: str(tmp_path))
    monkeypatch.setattr(reg, "_LOADED", set())
    monkeypatch.setattr(reg, "_VERIFIED_FILES", set())
    return tmp_path


def test_ocr_status_lists_missing_files_and_size(empty_ocr_dir):
    status = reg.ocr_status("latin")
    assert status.state == ModelState.NOT_DOWNLOADED
    assert "MB" in status.detail and "CRAFT" in status.detail


def test_ocr_download_without_network(empty_ocr_dir, no_network):
    with pytest.raises(ModelLoadError) as exc:
        reg.ensure_ocr_models("latin")
    assert_actionable(exc.value, "internet")


def test_ocr_file_with_wrong_checksum_is_refused(empty_ocr_dir):
    spec = reg.ocr_model_specs("latin")[0]
    (empty_ocr_dir / spec["filename"]).write_bytes(b"tampered")
    with pytest.raises(ModelLoadError) as exc:
        reg.ensure_ocr_models("latin")
    assert "checksum" in exc.value.message


def test_ocr_file_with_code_is_refused_even_if_checksum_matches(empty_ocr_dir, tmp_path):
    from easyocr.utils import calculate_md5

    path = empty_ocr_dir / "evil.pth"
    marker = write_code_checkpoint(path, tmp_path)
    with pytest.raises(ModelLoadError) as exc:
        reg._verify_weights_file(str(path), calculate_md5(str(path)))
    assert "safe load refused" in exc.value.message
    assert not os.path.exists(marker)
