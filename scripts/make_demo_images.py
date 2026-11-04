"""Export a small set of demo images from datasets already on disk.

Usage (from the project root, venv active):
    python scripts/make_demo_images.py            # writes demo_images/

Uses only data the project already downloaded: CIFAR-10 and GTSRB test images,
COCO val2017 photos (if evaluate.py's copy exists), text rendered by Microsoft
Edge, and synthetic noise. demo_images/ is git-ignored: these images keep their
datasets' terms, so use them for local demos, not for publishing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

import config  # noqa: E402
from evaluation import synthetic  # noqa: E402
from training.datasets import DatasetError, load_cifar10, load_gtsrb  # noqa: E402

OUT = config.ROOT_DIR / "demo_images"
GTSRB_PICKS = {"stop": 14, "yield": 13, "speed_limit_30": 1}
COCO_PICKS = {  # first COCO val2017 photo whose annotations match each rule in main()
    "street": "people and vehicles",
    "stop_sign": "stop sign",
    "cat": "cat",
}


def save(img: Image.Image, name: str, note: str, manifest: dict) -> None:
    img.save(OUT / name)
    manifest[name] = note
    print(f"  {name}: {note}")


def main() -> int:
    OUT.mkdir(exist_ok=True)
    manifest: dict[str, str] = {}

    try:
        x, y = load_cifar10("test")
        classes = list(config.CIFAR_SOURCE["classes"])
        for cls in config.QUANTUM_CLASSES:
            i = int(next(k for k, t in enumerate(y) if classes[t] == cls))
            save(Image.fromarray(x[i]).resize((128, 128), Image.Resampling.BICUBIC), f"cifar_{cls}.png",
                 f"CIFAR-10 test #{i} ({cls}), 32×32 upscaled", manifest)
    except DatasetError as err:
        print(f"  CIFAR-10 skipped: {err}")

    try:
        names = json.loads(config.GTSRB_CLASSES_FILE.read_text(encoding="utf-8"))
        x, y = load_gtsrb("test")
        for short, cls in GTSRB_PICKS.items():
            i = int(next(k for k, t in enumerate(y) if t == cls))
            save(Image.fromarray(x[i]).resize((192, 192), Image.Resampling.BICUBIC), f"sign_{short}.png",
                 f"GTSRB test #{i} ({names[cls] if isinstance(names, list) else names[str(cls)]})", manifest)
    except DatasetError as err:
        print(f"  GTSRB skipped: {err}")

    try:
        from evaluation.coco import CocoVal

        coco = CocoVal()
        key = set(config.ROUTER_DETECTION_KEY_CLASSES)
        for short, want in COCO_PICKS.items():
            for i in coco.ids():
                labels = coco.labels[i]
                w, h = coco.images[i]["width"], coco.images[i]["height"]
                big = [n for n, a in coco.objects(i) if a >= 0.05 * w * h]
                ok = {
                    "street": "person" in big and len(set(big) & key) >= 2,
                    "stop_sign": "stop sign" in big,
                    "cat": big.count("cat") == 1 and len(set(labels)) <= 2,
                }[short]
                if ok:
                    save(coco.image(i), f"photo_{short}.jpg", f"COCO val2017 #{i} ({want})", manifest)
                    break
    except FileNotFoundError as err:
        print(f"  COCO skipped: {err}")

    try:
        from evaluation.text_render import SENTENCES, render_lines

        for lang in ("en", "hi", "te"):
            a, b = render_lines([(s, "Nirmala UI", 48) for s in SENTENCES[lang][:2]])
            page = Image.new("RGB", (max(a.width, b.width) + 40, a.height + b.height + 60), "white")
            page.paste(a, (20, 20))
            page.paste(b, (20, a.height + 40))
            save(page, f"text_{lang}.png", f"rendered {lang} text: {SENTENCES[lang][0]} / {SENTENCES[lang][1]}", manifest)
    except FileNotFoundError as err:
        print(f"  text skipped: {err}")

    save(synthetic.ood_image("noise", 0), "noise.png", "synthetic random noise (should be rejected everywhere)", manifest)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(manifest)} images to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
