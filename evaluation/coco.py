"""COCO val2017 from the official host, read straight from the zip (no extraction).

    python -m evaluation.coco          # download (~1 GB) and verify into config.EVAL_DATA_DIR/coco

Only the annotation JSON is extracted (~25 MB). Images are decoded in memory
on demand, so evaluation never writes 5000 JPEGs to disk.
"""

from __future__ import annotations

import io
import json
import random
import sys
import urllib.request
import zipfile
from functools import cached_property
from pathlib import Path

from PIL import Image

import config

COCO_DIR = config.EVAL_DATA_DIR / "coco"


def _download(url: str, dest: Path, attempts: int = 8) -> None:
    """Resumes a partial .part file with HTTP Range requests; retries dropped connections."""
    if dest.exists():
        return
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    for attempt in range(1, attempts + 1):
        done = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if done and r.status != 206:  # server ignored Range: start over
                    done = 0
                total = done + int(r.headers.get("Content-Length", 0))
                with open(part, "ab" if done else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if done % (50 << 20) < (1 << 20):
                            print(f"  {done >> 20} / {total >> 20} MB", flush=True)
            if done >= total:
                break
        except OSError as err:  # ConnectionResetError, timeouts, URLError
            print(f"  connection dropped at {done >> 20} MB ({err}); retry {attempt}/{attempts}", flush=True)
    else:
        raise OSError(f"could not finish downloading {url} after {attempts} attempts")
    part.rename(dest)


def _verify_zip(path: Path) -> None:
    """CRC-checks every member; raises on corruption (COCO publishes no checksums)."""
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
    if bad:
        raise OSError(f"{path.name} is corrupt (first bad member: {bad}); delete it and re-run")


def download_coco_val(folder: Path = COCO_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    ann_json = folder / "instances_val2017.json"
    if not ann_json.exists():
        url, name = config.COCO_SOURCE["annotations"]
        _download(url, folder / name)
        _verify_zip(folder / name)
        with zipfile.ZipFile(folder / name) as z:
            ann_json.write_bytes(z.read(config.COCO_SOURCE["annotations_member"]))
        (folder / name).unlink()  # the other annotation files are not needed
    url, name = config.COCO_SOURCE["images"]
    fresh = not (folder / name).exists()
    _download(url, folder / name)
    if fresh:
        _verify_zip(folder / name)
    print(f"COCO val2017 ready in {folder}")


class CocoVal:
    def __init__(self, folder: Path = COCO_DIR):
        self.folder = folder
        ann = folder / "instances_val2017.json"
        if not ann.exists() or not (folder / config.COCO_SOURCE["images"][1]).exists():
            raise FileNotFoundError(f"COCO val2017 not found in {folder}. Run: python -m evaluation.coco")
        self.ann_path = ann
        data = json.loads(ann.read_text(encoding="utf-8"))
        self.images = {im["id"]: im for im in data["images"]}
        self.categories = {c["id"]: c["name"] for c in data["categories"]}
        self.labels: dict[int, list[str]] = {i: [] for i in self.images}
        self._objects: dict[int, list[tuple[str, float]]] = {i: [] for i in self.images}
        for a in data["annotations"]:
            if not a.get("iscrowd"):
                name = self.categories[a["category_id"]]
                self.labels[a["image_id"]].append(name)
                self._objects[a["image_id"]].append((name, a["bbox"][2] * a["bbox"][3]))

    def objects(self, image_id: int) -> list[tuple[str, float]]:
        """(category name, box area in pixels) for every non-crowd object."""
        return self._objects[image_id]

    @cached_property
    def _zip(self) -> zipfile.ZipFile:
        return zipfile.ZipFile(self.folder / config.COCO_SOURCE["images"][1])

    def ids(self, limit: int | None = None, seed: int = 0) -> list[int]:
        ids = sorted(self.images)
        if limit and limit < len(ids):
            ids = sorted(random.Random(seed).sample(ids, limit))
        return ids

    def image(self, image_id: int) -> Image.Image:
        raw = self._zip.read(f"val2017/{self.images[image_id]['file_name']}")
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def jpeg_bytes(self, image_id: int) -> bytes:
        return self._zip.read(f"val2017/{self.images[image_id]['file_name']}")


if __name__ == "__main__":
    download_coco_val()
    sys.exit(0)
