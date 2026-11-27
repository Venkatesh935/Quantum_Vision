"""Camera input: the OpenCV wrapper (with a fake webcam) and the three image sources in the app."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

import config
from src import camera
from src.model_registry import ModelState, detector_status

APP = str(config.ROOT_DIR / "app.py")


# ---------------------------------------------------------------- fake OpenCV capture


class FakeCapture:
    """Stands in for cv2.VideoCapture: BGR frames, or a camera that cannot open / stops sending."""

    opened, delivers = True, True
    instances: list[FakeCapture] = []

    def __init__(self, index, backend):
        self.index, self.backend, self.released = index, backend, False
        FakeCapture.instances.append(self)

    def isOpened(self):  # noqa: N802 - OpenCV's name
        return self.opened

    def set(self, prop, value):
        return True

    def read(self):
        if not self.delivers:
            return False, None
        frame = np.zeros((48, 64, 3), np.uint8)
        frame[..., 0] = 255  # blue in BGR
        return True, frame

    def release(self):
        self.released = True


@pytest.fixture
def fake_cv2(monkeypatch):
    import cv2

    FakeCapture.opened, FakeCapture.delivers, FakeCapture.instances = True, True, []
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    return FakeCapture


def test_frames_are_rgb_and_release_switches_off(fake_cv2):
    cam = camera.LocalCamera(index=0)
    img = cam.read()
    assert img.mode == "RGB" and img.getpixel((0, 0)) == (0, 0, 255)  # BGR blue became RGB blue
    cam.release()
    assert not cam.is_open and fake_cv2.instances[0].released
    with pytest.raises(camera.CameraError):
        cam.read()


def test_missing_or_busy_camera_explains_what_to_do(fake_cv2):
    fake_cv2.opened = False
    with pytest.raises(camera.CameraError) as exc:
        camera.LocalCamera(index=3)
    assert "index 3" in exc.value.message and "Privacy" in exc.value.hint
    assert all(c.released for c in fake_cv2.instances)  # every backend tried is closed again


def test_camera_that_opens_but_sends_nothing_is_rejected(fake_cv2):
    fake_cv2.delivers = False
    with pytest.raises(camera.CameraError):
        camera.LocalCamera()


def test_frame_timer_reports_frames_per_second():
    ticks = iter([0.0, 0.5, 1.0, 1.5])
    timer = camera.FrameTimer(clock=lambda: next(ticks))
    timer.tick()
    assert timer.fps is None  # one frame is not a rate
    for _ in range(3):
        timer.tick()
    assert timer.fps == pytest.approx(2.0)


def test_to_jpeg_round_trips():
    data = camera.to_jpeg(Image.new("RGB", (32, 16), "red"))
    assert Image.open(io.BytesIO(data)).size == (32, 16)


# ---------------------------------------------------------------- the app


def scene() -> Image.Image:
    img = Image.new("RGB", (640, 480), (120, 160, 200))
    ImageDraw.Draw(img).ellipse((200, 120, 440, 360), fill=(200, 30, 30))
    return img


class FakeLocalCamera:
    def __init__(self, *args, **kwargs):
        self.is_open = True

    def read(self):
        return scene()

    def release(self):
        self.is_open = False


class BrokenCamera:
    def __init__(self, *args, **kwargs):
        raise camera.CameraError("No camera could be opened (camera index 0).", camera.NO_CAMERA_HINT)


def app_with_source(source: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["source"] = source
    return at.run()


def test_upload_is_the_default_source():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.session_state["source"] == "upload" and len(at.file_uploader) == 1 and len(at.camera_input) == 0


def test_camera_photo_goes_through_the_normal_checks():
    at = app_with_source("photo")
    assert len(at.camera_input) == 1 and len(at.file_uploader) == 0
    at.camera_input[0].set_value(("shot.jpg", camera.to_jpeg(scene()), "image/jpeg")).run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}["Size"] == "640×480"
    assert at.button(key="qv_primary_analyze")  # ready to analyze in any mode


def test_live_camera_failure_shows_a_next_step(monkeypatch):
    monkeypatch.setattr(camera, "LocalCamera", BrokenCamera)
    at = app_with_source("live")
    at.button(key="live_start").click().run()
    assert not at.exception
    assert any("No camera could be opened" in e.value and "What to do next" in e.value for e in at.error)
    assert at.session_state["live_on"] is False


needs_detector = pytest.mark.skipif(
    detector_status().state not in (ModelState.DOWNLOADED, ModelState.LOADED),
    reason="detector weights not cached",
)


@needs_detector
def test_live_detection_then_capture_and_discard(monkeypatch):
    monkeypatch.setattr(camera, "LocalCamera", FakeLocalCamera)
    at = app_with_source("live")
    at.button(key="live_start").click().run()
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Objects", "Persons (est.)", "Speed"} <= labels
    # Capture freezes the frame: the camera is released and the frame becomes the image to analyze.
    at.button(key="live_capture").click().run()
    assert not at.exception
    assert at.session_state["live_on"] is False and at.session_state["captured"] is not None
    assert {m.label: m.value for m in at.metric}["Size"] == "640×480"
    at.button(key="live_discard").click().run()
    assert at.session_state["captured"] is None


@needs_detector
def test_switching_source_switches_the_camera_off(monkeypatch):
    monkeypatch.setattr(camera, "LocalCamera", FakeLocalCamera)
    at = app_with_source("live")
    at.button(key="live_start").click().run()
    assert "_camera" in at.session_state
    at.session_state["source"] = "upload"
    at.run()
    assert "_camera" not in at.session_state and at.session_state["live_on"] is False
