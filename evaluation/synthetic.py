"""Synthetic images with known properties: unsupported content, blank and blurred variants.

These are a weak stand-in for real "nothing recognisable" photos (abstract art,
textures, screenshots). They test that the rules fire on clearly empty or
meaningless input; they do not prove the rules work on every real case.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OOD_KINDS = ("noise", "cloudy_noise", "gradient", "flat", "stripes", "checker", "polygons")


def ood_image(kind: str, seed: int, size: int = 320) -> Image.Image:
    rng = np.random.default_rng(seed)
    if kind == "noise":
        return Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))
    if kind == "cloudy_noise":
        small = rng.integers(0, 256, (12, 12, 3), dtype=np.uint8)
        return Image.fromarray(small).resize((size, size), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(8))
    if kind == "gradient":
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        t = np.linspace(0, 1, size)[None, :, None] if rng.random() < 0.5 else np.linspace(0, 1, size)[:, None, None]
        arr = a + (b - a) * np.broadcast_to(t, (size, size, 1))
        return Image.fromarray(arr.astype(np.uint8))
    if kind == "flat":
        return Image.new("RGB", (size, size), tuple(int(v) for v in rng.integers(0, 256, 3)))
    if kind == "stripes":
        period = int(rng.integers(8, 48))
        stripe = (np.arange(size) // period % 2).astype(bool)
        arr = np.where(stripe[None, :, None], rng.integers(0, 256, 3), rng.integers(0, 256, 3))
        return Image.fromarray(np.broadcast_to(arr, (size, size, 3)).astype(np.uint8))
    if kind == "checker":
        cell = int(rng.integers(10, 60))
        idx = (np.arange(size)[:, None] // cell + np.arange(size)[None, :] // cell) % 2
        arr = np.where(idx[..., None].astype(bool), rng.integers(0, 256, 3), rng.integers(0, 256, 3))
        return Image.fromarray(arr.astype(np.uint8))
    if kind == "polygons":
        img = Image.new("RGB", (size, size), tuple(int(v) for v in rng.integers(0, 256, 3)))
        d = ImageDraw.Draw(img)
        for _ in range(int(rng.integers(3, 9))):
            pts = [tuple(int(v) for v in rng.integers(0, size, 2)) for _ in range(int(rng.integers(3, 7)))]
            d.polygon(pts, fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
        return img
    raise ValueError(kind)


def ood_set(per_kind: int = 50) -> list[tuple[str, Image.Image]]:
    return [(kind, ood_image(kind, seed)) for kind in OOD_KINDS for seed in range(per_kind)]


BLANK_KINDS = ("flat", "near_flat", "dark_photo", "overexposed_photo")


def blank_variant(photo: Image.Image, kind: str, seed: int = 0) -> Image.Image:
    """Images a user would call blank: uniform, almost uniform, nearly black or nearly white."""
    rng = np.random.default_rng(seed)
    if kind == "flat":
        return Image.new("RGB", photo.size, tuple(int(v) for v in rng.integers(0, 256, 3)))
    if kind == "near_flat":  # sensor noise on a uniform surface
        base = np.full((photo.height, photo.width, 3), rng.integers(30, 220, 3), dtype=np.float32)
        return Image.fromarray((base + rng.normal(0, 2, base.shape)).clip(0, 255).astype(np.uint8))
    arr = np.asarray(photo, dtype=np.float32)
    if kind == "dark_photo":  # lens cap / pocket shot: 3% of the original brightness
        return Image.fromarray((arr * 0.03).astype(np.uint8))
    if kind == "overexposed_photo":
        return Image.fromarray((245 + arr * 0.03).clip(0, 255).astype(np.uint8))
    raise ValueError(kind)


def blurred(photo: Image.Image, radius: float) -> Image.Image:
    return photo.filter(ImageFilter.GaussianBlur(radius))
