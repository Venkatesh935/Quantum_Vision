"""Webcam access for live detection (OpenCV), kept free of Streamlit so it can be tested.

``LocalCamera`` opens the camera of the computer running the app. Frames are
returned as in-memory PIL images and are never written to disk. Every failure
becomes ``CameraError`` with a next step, like ``ModelLoadError``.
"""

from __future__ import annotations

import io
import sys
import time
from collections import deque

from PIL import Image

import config


class CameraError(RuntimeError):
    def __init__(self, message: str, hint: str):
        super().__init__(message)
        self.message = message
        self.hint = hint


def _backends() -> list[int]:
    import cv2

    # DirectShow opens in about a second on Windows; Media Foundation is the fallback.
    return [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_ANY]


NO_CAMERA_HINT = (
    "Check that a webcam is connected and not in use by another app (Teams, Zoom, the Camera app). "
    "On Windows, allow access in Settings → Privacy & security → Camera → "
    "'Let desktop apps access your camera'. With several cameras, set QVISION_CAMERA_INDEX=1 in .env."
)


class LocalCamera:
    """One open webcam. Use ``read()`` for frames and ``release()`` to switch it off."""

    def __init__(self, index: int = config.CAMERA_INDEX, size: tuple[int, int] = config.CAMERA_FRAME_SIZE):
        try:
            import cv2
        except ImportError as exc:
            raise CameraError("OpenCV is not installed.", "Run: pip install -r requirements.txt") from exc
        self.index = index
        self._cap = None
        for backend in _backends():
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
                ok, _ = cap.read()  # some drivers open but deliver nothing; prove a frame arrives
                if ok:
                    self._cap = cap
                    break
            cap.release()
        if self._cap is None:
            raise CameraError(f"No camera could be opened (camera index {index}).", NO_CAMERA_HINT)

    @property
    def is_open(self) -> bool:
        return self._cap is not None

    def read(self) -> Image.Image:
        import cv2

        if self._cap is None:
            raise CameraError("The camera is switched off.", "Click Start camera.")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError("The camera stopped sending frames.", NO_CAMERA_HINT)
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def to_jpeg(image: Image.Image, quality: int = 90) -> bytes:
    """Encode a frame in memory, so a captured frame can go through the normal upload checks."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class FrameTimer:
    """Frames per second over the last few frames (what the live view can actually deliver)."""

    def __init__(self, window: int = 10, clock=time.perf_counter):
        self._times: deque[float] = deque(maxlen=window)
        self._clock = clock

    def tick(self) -> None:
        self._times.append(self._clock())

    @property
    def fps(self) -> float | None:
        if len(self._times) < 2:
            return None
        span = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / span if span > 0 else None
