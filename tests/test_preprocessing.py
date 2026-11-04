"""Upload validation: valid, corrupt, huge, wrong type, blank, blurry, EXIF."""

from __future__ import annotations

import io
import tomllib

import numpy as np
import pytest
from PIL import Image

import config
from src.preprocessing import EXIF_ORIENTATION_TAG, ImageValidationError, load_image

RNG = np.random.default_rng(0)


def noise(w: int = 200, h: int = 120, mode: str = "RGB") -> Image.Image:
    channels = {"RGB": 3, "RGBA": 4}[mode]
    arr = RNG.integers(0, 256, size=(h, w, channels), dtype=np.uint8)
    return Image.fromarray(arr, mode)


def encode(img: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


# ---------------------------------------------------------------- valid inputs


@pytest.mark.parametrize(
    ("fmt", "name", "expected"),
    [("JPEG", "a.jpg", "JPEG"), ("JPEG", "a.JPEG", "JPEG"), ("PNG", "a.png", "PNG"), ("WEBP", "a.webp", "WEBP")],
)
def test_valid_formats(fmt, name, expected):
    out = load_image(encode(noise(), fmt), name)
    assert out.meta.format == expected
    assert out.display.mode == "RGB"
    assert (out.meta.width, out.meta.height) == (200, 120)
    assert out.warnings == []
    assert not out.quality.is_blank and not out.quality.is_blurry


def test_rgba_is_flattened_with_warning():
    out = load_image(encode(noise(mode="RGBA"), "PNG"), "t.png")
    assert out.display.mode == "RGB"
    assert out.meta.had_alpha
    assert any("Transparent" in w for w in out.warnings)


def test_extension_mismatch_is_accepted_with_note():
    out = load_image(encode(noise(), "PNG"), "really_png.jpg")
    assert out.meta.format == "PNG"
    assert any("actually PNG" in w for w in out.warnings)


def test_exif_orientation_fixed_and_metadata_stripped():
    img = noise(40, 20)
    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = 6  # rotate 90° CW on display
    out = load_image(encode(img, "JPEG", exif=exif.tobytes()), "phone.jpg")
    assert (out.meta.width, out.meta.height) == (20, 40)
    assert out.meta.orientation_corrected
    assert len(out.display.getexif()) == 0
    assert "exif" not in out.display.info


def test_large_image_gets_capped_working_copy(monkeypatch):
    monkeypatch.setattr(config, "MAX_WORKING_DIMENSION", 100)
    out = load_image(encode(noise(400, 200), "PNG"), "big.png")
    assert out.display.size == (400, 200)
    assert max(out.working.size) == 100
    assert any("Large image" in w for w in out.warnings)


def test_animated_uses_first_frame():
    frames = [noise(), noise()]
    data = encode(frames[0], "PNG", save_all=True, append_images=frames[1:])
    out = load_image(data, "anim.png")
    assert out.meta.frames == 2
    assert any("first frame" in w for w in out.warnings)


# ---------------------------------------------------------------- quality warnings


def test_blank_image_warns():
    out = load_image(encode(Image.new("RGB", (200, 200), (240, 240, 240)), "PNG"), "blank.png")
    assert out.quality.is_blank
    assert not out.quality.is_blurry  # blank is reported once, not twice
    assert any("nearly uniform" in w for w in out.warnings)


def test_smooth_gradient_warns_blurry():
    ramp = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (256, 1))
    out = load_image(encode(Image.fromarray(ramp).convert("RGB"), "PNG"), "ramp.png")
    assert not out.quality.is_blank
    assert out.quality.is_blurry


def test_tiny_image_warns():
    out = load_image(encode(noise(16, 16), "PNG"), "tiny.png")
    assert out.quality.is_tiny
    assert any("very small" in w for w in out.warnings)


# ---------------------------------------------------------------- rejections


def test_empty_file_rejected():
    with pytest.raises(ImageValidationError, match="empty"):
        load_image(b"", "x.png")


def test_random_bytes_rejected():
    with pytest.raises(ImageValidationError, match="could not be decoded"):
        load_image(RNG.bytes(5000), "x.png")


def test_text_file_renamed_png_rejected():
    with pytest.raises(ImageValidationError, match="could not be decoded"):
        load_image(b"hello, this is not an image\n" * 20, "notes.png")


def test_truncated_jpeg_rejected():
    data = encode(noise(400, 400), "JPEG")
    with pytest.raises(ImageValidationError, match="could not be decoded"):
        load_image(data[: len(data) // 2], "cut.jpg")


def test_unsupported_extension_rejected():
    with pytest.raises(ImageValidationError, match="not supported"):
        load_image(encode(noise(), "GIF"), "a.gif")


def test_unsupported_content_behind_allowed_extension_rejected():
    with pytest.raises(ImageValidationError, match="BMP"):
        load_image(encode(noise(), "BMP"), "sneaky.png")


def test_file_too_large_rejected(monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 1000)
    with pytest.raises(ImageValidationError, match="limit"):
        load_image(encode(noise(), "PNG"), "a.png")


def test_too_many_pixels_rejected(monkeypatch):
    monkeypatch.setattr(config, "MAX_PIXELS", 10_000)
    with pytest.raises(ImageValidationError, match="MP limit"):
        load_image(encode(noise(200, 120), "PNG"), "a.png")


def test_rejections_carry_a_hint():
    with pytest.raises(ImageValidationError) as info:
        load_image(b"junk", "a.jpg")
    assert info.value.hint


# ---------------------------------------------------------------- config consistency


def test_upload_limit_matches_streamlit_config():
    with open(config.ROOT_DIR / ".streamlit" / "config.toml", "rb") as f:
        toml = tomllib.load(f)
    assert toml["server"]["maxUploadSize"] == config.MAX_UPLOAD_MB
    assert toml["server"]["fileWatcherType"] == "none"
