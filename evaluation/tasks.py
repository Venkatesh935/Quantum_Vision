"""Evaluation tasks. Each returns a JSON-ready dict; evaluate.py saves it.

Every number written here comes from running the real engines on the data
named in the task's "data" field. Nothing is estimated or copied, except
fields explicitly named "published_reference", which cite a paper or docs.
"""

from __future__ import annotations

import io
import time
from collections import defaultdict
from typing import Callable, Iterable, Iterator

import numpy as np
from PIL import Image

import config
from evaluation import synthetic
from evaluation.coco import CocoVal
from evaluation.text_render import CONDITIONS, FONTS, SENTENCES, degrade, render_lines, text_on_photo

Progress = Callable[[str], None]


def _pct(values, qs=(5, 25, 50, 75, 95)) -> dict:
    return {f"p{q}": float(np.percentile(values, q)) for q in qs} if len(values) else {}


def _batched(it: Iterable, n: int) -> Iterator[list]:
    batch = []
    for x in it:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ====================================================================== detection


def evaluate_detection(coco: CocoVal, limit: int | None, progress: Progress) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from src.model_registry import load_detector
    from src.object_detection import filter_detections

    detector = load_detector()
    name_to_cat = {v: k for k, v in coco.categories.items()}
    ids = coco.ids(limit)
    gt_api = COCO(str(coco.ann_path))
    submissions, latencies = [], []
    tp = fp = n_gt = 0
    person_pairs = []  # (ground truth persons, estimated persons)
    for i, img_id in enumerate(ids):
        if i % 250 == 0:
            progress(f"detection {i}/{len(ids)}")
        raw = detector.detect_raw(coco.image(img_id))
        latencies.append(raw.latency_ms)
        # mAP: every box down to the raw floor (0.05) after the app's per-class NMS, as in torchvision's protocol.
        for d in filter_detections(raw, config.DETECTOR_RAW_SCORE_THRESH, config.DETECTOR_DEFAULT_IOU).detections:
            if d.label in name_to_cat:
                x1, y1, x2, y2 = d.box
                submissions.append({"image_id": img_id, "category_id": name_to_cat[d.label],
                                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": d.score})
        # Operating point the user sees by default.
        shown = filter_detections(raw, config.DETECTOR_DEFAULT_SCORE, config.DETECTOR_DEFAULT_IOU)
        gts = [a for a in gt_api.loadAnns(gt_api.getAnnIds(imgIds=img_id, iscrowd=False))]
        gt_boxes = defaultdict(list)
        for a in gts:
            x, y, w, h = a["bbox"]
            gt_boxes[coco.categories[a["category_id"]]].append([x, y, x + w, y + h])
        n_gt += len(gts)
        used = defaultdict(set)
        for d in sorted(shown.detections, key=lambda d: -d.score):
            best, best_j = 0.0, None
            for j, g in enumerate(gt_boxes.get(d.label, [])):
                if j not in used[d.label] and (iou := _iou(d.box, g)) > best:
                    best, best_j = iou, j
            if best >= 0.5:
                tp += 1
                used[d.label].add(best_j)
            else:
                fp += 1
        crowd = bool(gt_api.getAnnIds(imgIds=img_id, catIds=[name_to_cat["person"]], iscrowd=True))
        person_pairs.append((len(gt_boxes.get("person", [])), shown.counts.get("person", 0), crowd))

    progress("detection: COCOeval")
    ev = COCOeval(gt_api, gt_api.loadRes(submissions) if submissions else COCO(), "bbox")
    ev.params.imgIds = ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    names = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]

    buckets = {"1-2": (1, 2), "3-5": (3, 5), "6-10": (6, 10), "11+": (11, 10**9)}
    people = {}
    for name, (lo, hi) in buckets.items():
        rows = [(g, e) for g, e, crowd in person_pairs if lo <= g <= hi and not crowd]
        if rows:
            g, e = np.array(rows).T
            people[name] = {"images": len(rows), "mean_gt": float(g.mean()), "mean_estimated": float(e.mean()),
                            "ratio_estimated_to_gt": float(e.sum() / g.sum()), "mean_abs_error": float(np.abs(e - g).mean())}
    crowd_imgs = [(g, e) for g, e, crowd in person_pairs if crowd]
    return {
        "data": f"COCO val2017, {len(ids)} images" + (" (seeded random subset)" if limit else " (all)"),
        "coco_metrics": {n: float(v) for n, v in zip(names, ev.stats)},
        "published_reference": {"AP": config.DETECTOR_PUBLISHED_MAP / 100,
                                "source": "torchvision model docs, FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1"},
        "protocol": "boxes with score ≥ 0.05 after per-class NMS at the app's default IoU; pycocotools bbox evaluation",
        "operating_point": {"score_threshold": config.DETECTOR_DEFAULT_SCORE, "iou_match": 0.5,
                            "precision": tp / max(1, tp + fp), "recall": tp / max(1, n_gt), "true_positives": tp,
                            "false_positives": fp, "ground_truth_objects": n_gt},
        "person_count": {"by_true_count": people,
                         "images_with_crowd_regions": {"images": len(crowd_imgs),
                                                       "mean_estimated": float(np.mean([e for _, e in crowd_imgs])) if crowd_imgs else None},
                         "note": "COCO marks dense groups as 'crowd' regions with no per-person boxes; those images are reported separately"},
        "latency_ms": _pct(latencies, (50, 90)),
    }


# ====================================================================== CLIP


def _clip_scores(rec, images: Iterable[Image.Image], labels: list[str], include_reject: bool, batch: int = 32) -> Iterator[dict]:
    """Same maths as ClipRecognizer.recognize (tta off), batched for speed."""
    import torch

    from src.general_recognition import summarize

    reject = config.CLIP_REJECT_PROMPTS if include_reject else None
    text, _ = rec.text_embeddings(labels, config.CLIP_TEMPLATES, reject)
    all_labels = labels + ([config.CLIP_REJECT_LABEL] if include_reject else [])
    scale = rec.model.logit_scale.exp()
    for chunk in _batched(images, batch):
        px = rec.processor.image_processor(images=chunk, return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            emb = rec.model.visual_projection(rec.model.vision_model(pixel_values=px).pooler_output)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            cos = emb @ text.T
            probs = (scale * cos).softmax(dim=-1)
        for p, c in zip(probs.tolist(), cos.tolist()):
            yield summarize(all_labels, p, c, 1, config.CLIP_REJECT_LABEL if include_reject else None)


def _top_cosine(s: dict) -> float:
    real = [r for r in s["all_scores"] if r.label != config.CLIP_REJECT_LABEL]
    return real[0].cosine


def _band_table(stats: list[dict], correct: list[bool] | None) -> dict:
    from src.results import ConfidenceBand

    out = {}
    for band in ConfidenceBand:
        idx = [i for i, s in enumerate(stats) if s["band"] == band]
        row = {"n": len(idx), "share": len(idx) / max(1, len(stats))}
        if correct is not None and idx:
            row["accuracy"] = float(np.mean([correct[i] for i in idx]))
        out[band.value.lower()] = row
    return out


def evaluate_clip(coco: CocoVal, limit: int | None, progress: Progress) -> dict:
    from src.general_recognition import build_candidates, load_label_packs
    from src.model_registry import load_clip
    from training.datasets import load_cifar10

    rec = load_clip()
    out: dict = {}

    # Self-check: the batched path must reproduce recognize() exactly.
    probe = synthetic.ood_image("polygons", 0)
    single = rec.recognize(probe, ["cat", "dog", "car"], top_k=3)
    batched = next(_clip_scores(rec, [probe], ["cat", "dog", "car"], True))
    assert abs(single.top.score - batched["top_k"][0].score) < 1e-4, "batched CLIP path diverged from recognize()"

    # 1) CIFAR-10 zero-shot: a public benchmark with a published number for these weights.
    progress("clip: CIFAR-10 zero-shot")
    x, y = load_cifar10("test")
    if limit:  # quick runs only; the default evaluates all 10,000
        x, y = x[:limit], y[:limit]
    classes = list(config.CIFAR_SOURCE["classes"])
    stats = list(_clip_scores(rec, (Image.fromarray(im) for im in x), classes, include_reject=False, batch=64))
    correct = [s["top_k"][0].label == classes[t] for s, t in zip(stats, y)]
    out["cifar10_zero_shot"] = {
        "data": f"CIFAR-10 test, {len(y)} images (32×32, upscaled by CLIP's preprocessing)",
        "labels": "the 10 class names; no catch-all option",
        "top1_accuracy": float(np.mean(correct)),
        "published_reference": {"top1_accuracy": 0.913, "source": "Radford et al. 2021 (CLIP), zero-shot table, ViT-B/32; "
                                "used 18 prompt templates, this app uses 8"},
        "by_band": _band_table(stats, correct),
    }

    # 2) COCO photos with the 80 COCO names + catch-all: does the band track correctness on real photos?
    ids = [i for i in coco.ids(limit or 2000) if coco.labels[i]]
    progress(f"clip: COCO-80 on {len(ids)} photos")
    names = sorted(set(coco.categories.values()))
    stats = list(_clip_scores(rec, (coco.image(i) for i in ids), names, include_reject=True))
    hit = [s["top_k"][0].label in coco.labels[i] for s, i in zip(stats, ids)]
    cos80 = np.array([_top_cosine(s) for s in stats])
    hit_arr = np.array(hit)
    out["coco80"] = {
        "data": f"COCO val2017, {len(ids)} photos with at least one object",
        "labels": "the 80 COCO category names + catch-all",
        "metric": "hit = the top label names an object annotated in the photo (COCO photos contain several objects)",
        "hit_rate": float(np.mean(hit)),
        "catch_all_top_rate": float(np.mean([s["rejected"] for s in stats])),
        "by_band": _band_table(stats, hit),
        # Would a cosine floor remove mostly wrong answers or mostly right ones?
        "cosine_floor_effect": [
            {"floor": f, "share_below": float((cos80 < f).mean()),
             "hit_rate_below": float(hit_arr[cos80 < f].mean()) if (cos80 < f).any() else None,
             "hit_rate_at_or_above": float(hit_arr[cos80 >= f].mean()) if (cos80 >= f).any() else None}
            for f in (0.20, 0.22, 0.24, 0.26)
        ],
    }

    # 2b) Wrong label list: photos with only animals vs the Vehicles pack (no right answer exists),
    #     and photos with a large vehicle vs the same pack (a right answer exists).
    packs_all, _ = load_label_packs()
    vehicle_labels = list(packs_all["vehicles"].labels)
    animals = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
    vehicles = {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"}

    def big(i, names_):
        w, h = coco.images[i]["width"], coco.images[i]["height"]
        return any(n in names_ and a >= 0.10 * w * h for n, a in coco.objects(i))

    pool = coco.ids(limit or None)
    animal_only = [i for i in pool if big(i, animals) and not set(coco.labels[i]) & vehicles][:300]
    vehicle_big = [i for i in pool if big(i, vehicles)][:300]
    progress(f"clip: wrong-list test, {len(animal_only)} animal / {len(vehicle_big)} vehicle photos vs Vehicles pack")
    mis = list(_clip_scores(rec, (coco.image(i) for i in animal_only), vehicle_labels, include_reject=True))
    mat = list(_clip_scores(rec, (coco.image(i) for i in vehicle_big), vehicle_labels, include_reject=True))
    mis_cos = np.array([_top_cosine(s) for s in mis])
    mat_cos = np.array([_top_cosine(s) for s in mat])
    out["wrong_label_list"] = {
        "data": f"{len(animal_only)} COCO photos with a large animal and no vehicle; {len(vehicle_big)} with a large vehicle",
        "labels": f"Vehicles pack ({len(vehicle_labels)} labels) + catch-all",
        "animal_photos_bands": _band_table(mis, None),
        "vehicle_photos_bands": _band_table(mat, None),
        "top_cosine": {"animal_photos": _pct(mis_cos), "vehicle_photos": _pct(mat_cos)},
        "cosine_floor_sweep": [
            {"floor": f, "animal_photos_below": float((mis_cos < f).mean()), "vehicle_photos_below": float((mat_cos < f).mean())}
            for f in (0.18, 0.20, 0.22, 0.23, 0.24, 0.25, 0.26)
        ],
    }

    # 3) All label packs: how often real photos vs meaningless images land in "unreliable", and the cosine floor.
    labels, _ = build_candidates(packs_all, config.ALL_PACKS_KEY, [], False)
    progress("clip: all label packs on COCO and synthetic images")
    coco_stats = list(_clip_scores(rec, (coco.image(i) for i in ids), labels, include_reject=True))
    ood = synthetic.ood_set()
    ood_stats = list(_clip_scores(rec, (im for _, im in ood), labels, include_reject=True))
    coco_cos = np.array([_top_cosine(s) for s in coco_stats])
    ood_cos = np.array([_top_cosine(s) for s in ood_stats])
    ood_by_kind = defaultdict(list)
    for (kind, _), s in zip(ood, ood_stats):
        ood_by_kind[kind].append(s["band"].value == "Unreliable")
    out["all_packs"] = {
        "data": f"same {len(ids)} COCO photos; {len(ood)} synthetic images ({', '.join(synthetic.OOD_KINDS)})",
        "labels": f"all label packs ({len(labels)} labels) + catch-all",
        "coco_bands": _band_table(coco_stats, None),
        "synthetic_bands": _band_table(ood_stats, None),
        "synthetic_unreliable_by_kind": {k: float(np.mean(v)) for k, v in ood_by_kind.items()},
        "top_cosine": {"coco": _pct(coco_cos), "synthetic": _pct(ood_cos)},
        "cosine_floor_sweep": [
            {"floor": f, "coco_below": float((coco_cos < f).mean()), "synthetic_below": float((ood_cos < f).mean())}
            for f in (0.18, 0.20, 0.22, 0.23, 0.24, 0.25, 0.26, 0.28)
        ],
        "current_floor": config.CLIP_UNRELIABLE_MAX_COSINE,
    }
    return out


# ====================================================================== OCR

OCR_LANGS = {"en": ("en",), "hi": ("hi", "en"), "mr": ("mr", "en"), "te": ("te", "en"), "kn": ("kn", "en")}
OCR_OPTION_SETS = {
    "none": {},
    "upscale+deskew": {"upscale": True, "deskew": True},
    "upscale+deskew+threshold": {"upscale": True, "deskew": True, "threshold": True},
}


def cer(predicted: str, expected: str) -> float:
    p, e = " ".join(predicted.split()), " ".join(expected.split())
    prev = list(range(len(e) + 1))
    for i, cp in enumerate(p, 1):
        cur = [i]
        for j, ce in enumerate(e, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cp != ce)))
        prev = cur
    return prev[-1] / max(1, len(e))


def evaluate_ocr(progress: Progress) -> dict:
    from src.model_registry import load_ocr
    from src.ocr_engine import OCROptions, filter_ocr

    rows = []
    for lang, languages in OCR_LANGS.items():
        engine = load_ocr(languages)
        fonts = ["print", "handwriting_style"] if lang == "en" else ["print"]
        for style in fonts:
            images = render_lines([(s, FONTS[style], 48) for s in SENTENCES[lang]])
            progress(f"ocr: {lang} {style}")
            for k, (truth, img) in enumerate(zip(SENTENCES[lang], images)):
                for cond in CONDITIONS:
                    damaged = degrade(img, cond, seed=k)
                    for opt_name, opts in OCR_OPTION_SETS.items():
                        raw = engine.read(damaged, OCROptions(**opts))
                        res = filter_ocr(raw, config.OCR_DEFAULT_MIN_CONFIDENCE)
                        confs = [ln.confidence for ln in raw.lines]
                        rows.append({"lang": lang, "style": style, "condition": cond, "options": opt_name,
                                     "cer": min(1.0, cer(res.full_text, truth)), "exact": " ".join(res.full_text.split()) == truth,
                                     "mean_confidence": float(np.mean(confs)) if confs else 0.0, "ms": raw.latency_ms})

    def table(keys: tuple[str, ...]) -> list[dict]:
        groups = defaultdict(list)
        for r in rows:
            groups[tuple(r[k] for k in keys)].append(r)
        return [{**dict(zip(keys, key)), "n": len(g), "mean_cer": float(np.mean([r["cer"] for r in g])),
                 "exact_rate": float(np.mean([r["exact"] for r in g]))} for key, g in sorted(groups.items())]

    conf = np.array([r["mean_confidence"] for r in rows])
    err = np.array([r["cer"] for r in rows])
    return {
        "data": "6 sentences per language rendered by Microsoft Edge (Nirmala UI; English also in the Ink Free "
                "handwriting-style font), 48 px, each under 6 conditions; not photographs",
        "metric": "character error rate (edit distance / length of truth, capped at 1) on the text the app shows "
                  f"(lines with confidence ≥ {config.OCR_DEFAULT_MIN_CONFIDENCE})",
        "by_language_condition_options": table(("lang", "style", "condition", "options")),
        "by_language": table(("lang", "style")),
        "by_condition_options": table(("condition", "options")),
        "confidence_vs_error": {
            "reads_with_mean_conf_ge_0.5": {"n": int((conf >= 0.5).sum()), "mean_cer": float(err[conf >= 0.5].mean()) if (conf >= 0.5).any() else None},
            "reads_with_mean_conf_lt_0.5": {"n": int((conf < 0.5).sum()), "mean_cer": float(err[conf < 0.5].mean()) if (conf < 0.5).any() else None},
            "spearman": float(_spearman(conf, err)),
        },
        "latency_ms": _pct([r["ms"] for r in rows], (50, 90)),
        "items": rows,
    }


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


# ====================================================================== routing


def _routing_inputs(coco: CocoVal, n_random: int) -> list[tuple[str, str, Image.Image, dict]]:
    """(group, id, image, ground truth) for photos and rendered text."""
    items = []
    stop_ids = sorted({i for i in coco.images if "stop sign" in coco.labels[i]})
    random_ids = [i for i in coco.ids(n_random, seed=1) if i not in stop_ids]
    for i in random_ids:
        items.append(("coco_random", str(i), None, {"coco_id": i}))
    for i in stop_ids:
        items.append(("coco_stop_sign", str(i), None, {"coco_id": i}))
    backgrounds = [coco.image(i) for i in coco.ids(40, seed=7)]
    for lang in SENTENCES:
        lines = render_lines([(s, FONTS["print"], 48) for s in SENTENCES[lang]])
        for k, img in enumerate(lines):
            items.append((f"text_line_{lang}", f"{lang}{k}", img, {"lang": lang}))
            items.append((f"text_on_photo_{lang}", f"{lang}{k}", text_on_photo(img, backgrounds[(k * 5 + len(lang)) % 40], k), {"lang": lang}))
        for k in range(0, 6, 2):  # two-line pages
            a, b = lines[k], lines[k + 1]
            page = Image.new("RGB", (max(a.width, b.width), a.height + b.height + 20), "white")
            page.paste(a, (0, 0))
            page.paste(b, (0, a.height + 20))
            items.append((f"text_page_{lang}", f"{lang}p{k}", page, {"lang": lang}))
    return items


def evaluate_routing(coco: CocoVal, n_random: int, progress: Progress) -> dict:
    import functools

    from src import model_registry as reg
    from src.general_recognition import build_candidates, load_label_packs
    from src.image_router import run_probes, text_area_fraction
    from src.ocr_engine import filter_ocr

    packs, _ = load_label_packs()
    labels, _ = build_candidates(packs, config.ALL_PACKS_KEY, [], False)
    loaders = {
        "clip": functools.cache(reg.load_clip),
        "detector": functools.cache(reg.load_detector),
        "ocr": functools.cache(lambda: reg.load_ocr(("en",))),
        "traffic": functools.cache(reg.load_traffic),
        "quantum": functools.cache(reg.load_quantum),
    }
    coco_name = {"airplane": "airplane", "automobile": "car", "cat": "cat", "dog": "dog"}
    rows = []
    items = _routing_inputs(coco, n_random)
    for n, (group, key, img, truth) in enumerate(items):
        if n % 50 == 0:
            progress(f"routing {n}/{len(items)}")
        if img is None:
            img = coco.image(truth["coco_id"])
        res = run_probes(img, loaders, labels)
        p = res.probes
        sug = {d.mode for d in res.suggested}
        row = {"group": group, "id": key, "suggested": sorted(sug), "ms": res.latency_ms}
        if p.ocr is not None:
            shown = filter_ocr(p.ocr, config.ROUTER_OCR_MIN_CONFIDENCE)
            row.update(ocr_chars=len(shown.full_text.replace("\n", "").replace(" ", "")),
                       ocr_fragments=len(p.ocr.lines), ocr_area=text_area_fraction(p.ocr))
        if p.quantum is not None:
            row.update(q_label=p.quantum.top.label, q_accepted=bool(p.quantum.accepted))
        if p.clip is not None:
            row.update(clip_label=p.clip.top.label, clip_band=p.clip.band.value)
        if "coco_id" in truth:
            cid = truth["coco_id"]
            w, h = coco.images[cid]["width"], coco.images[cid]["height"]
            big = [a for a, area in coco.objects(cid) if area >= 0.01 * w * h]
            # Mirrors the rule's intent: a person/vehicle/animal, or several objects, large enough to matter.
            row.update(gt_key_object=bool(set(big) & set(config.ROUTER_DETECTION_KEY_CLASSES))
                       or len(big) >= config.ROUTER_DETECTION_MIN_OTHER_OBJECTS,
                       gt_labels=sorted(set(coco.labels[cid])))
            if p.quantum is not None:
                row["q_true_class_present"] = coco_name[p.quantum.top.label] in coco.labels[cid]
        rows.append(row)

    def rate(group_prefix: str, mode: str, cond=lambda r: True) -> dict:
        g = [r for r in rows if r["group"].startswith(group_prefix) and cond(r)]
        return {"n": len(g), "suggested_rate": float(np.mean([mode in r["suggested"] for r in g])) if g else None}

    coco_rows = [r for r in rows if r["group"] == "coco_random"]
    pos_indic = [r for r in rows if r["group"].startswith("text_") and not r["group"].endswith("_en") and "ocr_area" in r]
    sweep = []
    for frags in (1, 2):
        for area in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.16):
            def fires(r, area=area, frags=frags):
                return r.get("ocr_chars", 0) >= config.ROUTER_OCR_MIN_CHARS or (
                    r.get("ocr_fragments", 0) >= frags and r.get("ocr_area", 0) >= area)
            sweep.append({"min_fragments": frags, "min_area": area,
                          "indic_text_recall": float(np.mean([fires(r) for r in pos_indic])) if pos_indic else None,
                          "coco_photo_fire_rate": float(np.mean([fires(r) for r in coco_rows])) if coco_rows else None})

    det_true = [r for r in coco_rows if r["gt_key_object"]]
    det_false = [r for r in coco_rows if not r["gt_key_object"]]
    q_sug = [r for r in coco_rows if "quantum" in r["suggested"]]
    texts = {}
    for lang in SENTENCES:
        for kind in ("text_line", "text_on_photo", "text_page"):
            texts[f"{kind}_{lang}"] = rate(f"{kind}_{lang}", "ocr")
    return {
        "data": f"{len(coco_rows)} random COCO val2017 photos, {sum(r['group'] == 'coco_stop_sign' for r in rows)} COCO photos "
                f"with a stop sign, {len(rows) - len(coco_rows) - sum(r['group'] == 'coco_stop_sign' for r in rows)} rendered text images",
        "ocr": {
            "text_images": texts,
            "coco_photos": {"readable_text_rate": float(np.mean([r.get("ocr_chars", 0) >= config.ROUTER_OCR_MIN_CHARS for r in coco_rows])),
                            "suggested_rate": rate("coco_random", "ocr")["suggested_rate"],
                            "note": "COCO photos often contain real text (signs, shirts, buses); readable English there is a correct suggestion"},
            "text_region_area_sweep": sweep,
            "current_min_area": config.ROUTER_TEXT_REGION_MIN_AREA,
            "current_min_fragments": config.ROUTER_TEXT_REGION_MIN_FRAGMENTS,
        },
        "detection": {
            "ground_truth": f"COCO annotates a person, vehicle or animal, or at least {config.ROUTER_DETECTION_MIN_OTHER_OBJECTS} "
                            "objects, each covering ≥ 1% of the photo",
            "recall": rate("coco_random", "detection", lambda r: r["gt_key_object"]),
            "suggested_without_key_object": rate("coco_random", "detection", lambda r: not r["gt_key_object"]),
            "n_with": len(det_true), "n_without": len(det_false),
        },
        "traffic": {
            "coco_stop_sign_photos": rate("coco_stop_sign", "traffic"),
            "coco_random_photos": rate("coco_random", "traffic"),
            "note": "GTSRB was trained on tight sign crops; COCO stop signs are often small, angled or partly hidden",
        },
        "quantum": {
            "hybrid_accepted_rate_on_coco": float(np.mean([r.get("q_accepted", False) for r in coco_rows])),
            "suggested_rate_on_coco": float(np.mean(["quantum" in r["suggested"] for r in coco_rows])),
            "suggested_and_class_present": int(sum(r.get("q_true_class_present", False) for r in q_sug)),
            "suggested_total": len(q_sug),
            "accepted_but_class_absent": int(sum(r.get("q_accepted", False) and not r.get("q_true_class_present", False) for r in coco_rows)),
            "photos_showing_its_classes": {
                cls: {"n": len(m), "accepted": int(sum(r.get("q_accepted", False) for r in m))}
                for cls, name in coco_name.items()
                for m in [[r for r in coco_rows if name in r.get("gt_labels", [])]]
            },
        },
        "general": rate("coco_random", "general"),
        "nothing_suggested_on_coco": float(np.mean([not r["suggested"] for r in coco_rows])),
        "latency_ms": _pct([r["ms"] for r in rows], (50, 90)),
        "items": rows,
    }


# ====================================================================== image quality checks


def evaluate_quality(coco: CocoVal, limit: int | None, progress: Progress) -> dict:
    from src.preprocessing import ImageValidationError, load_image

    def check(img_bytes: bytes, name: str):
        try:
            return load_image(img_bytes, name).quality
        except ImageValidationError:
            return None

    def png(img: Image.Image) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    ids = coco.ids(limit)
    progress(f"quality: {len(ids)} COCO photos")
    originals = [check(coco.jpeg_bytes(i), "x.jpg") for i in ids]
    originals = [q for q in originals if q is not None]
    sharp = np.array([q.sharpness for q in originals])
    contrast = np.array([q.contrast_std for q in originals])

    sub = coco.ids(300, seed=3)
    progress("quality: degraded variants")
    blur = {}
    blur_sharp = {}
    for radius in (1, 2, 4, 8):
        qs = [check(png(synthetic.blurred(coco.image(i), radius)), "x.png") for i in sub]
        blur[str(radius)] = float(np.mean([q.is_blurry or q.is_blank for q in qs]))
        blur_sharp[str(radius)] = np.array([q.sharpness for q in qs])
    blank = {}
    for kind in synthetic.BLANK_KINDS:
        qs = [check(png(synthetic.blank_variant(coco.image(i), kind, n)), "x.png") for n, i in enumerate(sub[:100])]
        blank[kind] = float(np.mean([q.is_blank for q in qs]))

    sweep = [{"threshold": t, "photos_flagged": float((sharp < t).mean()),
              **{f"blur_r{r}_flagged": float((blur_sharp[r] < t).mean()) for r in blur_sharp}}
             for t in (20, 40, 60, 80, 100, 150)]
    return {
        "data": f"{len(originals)} COCO val2017 photos as uploaded (JPEG); 300 of them blurred, 100 turned blank",
        "coco_photos": {"blank_warning_rate": float(np.mean([q.is_blank for q in originals])),
                        "blurry_warning_rate": float(np.mean([q.is_blurry for q in originals])),
                        "tiny_warning_rate": float(np.mean([q.is_tiny for q in originals])),
                        "sharpness": _pct(sharp), "contrast_std": _pct(contrast)},
        "blurred_flag_rate_by_radius": blur,
        "blank_flag_rate_by_kind": blank,
        "blur_threshold_sweep": sweep,
        "current": {"blur_threshold": config.BLUR_LAPLACIAN_THRESHOLD, "blank_threshold": config.BLANK_STD_THRESHOLD},
        "note": "Some COCO photos are genuinely soft (motion, shallow focus), so a blurry warning on them is not always wrong.",
    }


TASKS = ("detection", "clip", "ocr", "routing", "quality")


def run_task(name: str, limit: int | None, routing_n: int, progress: Progress) -> dict:
    t0 = time.perf_counter()
    if name == "ocr":
        out = evaluate_ocr(progress)
    else:
        coco = CocoVal()
        out = {
            "detection": lambda: evaluate_detection(coco, limit, progress),
            "clip": lambda: evaluate_clip(coco, limit, progress),
            "routing": lambda: evaluate_routing(coco, routing_n, progress),
            "quality": lambda: evaluate_quality(coco, limit, progress),
        }[name]()
    out["wall_clock_s"] = time.perf_counter() - t0
    return out
