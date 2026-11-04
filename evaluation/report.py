"""Build outputs/evaluation/report.md from saved result files only.

Sections appear only for results that exist. Every number is read from a
JSON file in outputs/; this module computes nothing new except formatting.
"""

from __future__ import annotations

import json
from pathlib import Path

import config


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _p(x, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _bands(by_band: dict, with_acc: bool, acc_name: str = "Accuracy") -> str:
    header = ["Band", "Share of images"] + ([acc_name] if with_acc else [])
    rows = [[b, _p(v["share"])] + ([_p(v.get("accuracy")) if v["n"] else "–"] if with_acc else []) for b, v in by_band.items()]
    return _table(header, rows)


def detection_section(d: dict) -> str:
    m, op, pub = d["coco_metrics"], d["operating_point"], d["published_reference"]
    people = d["person_count"]["by_true_count"]
    return "\n\n".join([
        "## Object detection (COCO val2017)",
        f"Data: {d['data']}. Protocol: {d['protocol']}.",
        _table(["Metric", "This app", "Published (torchvision)"], [
            ["box mAP@[.5:.95]", f"{m['AP']:.3f}", f"{pub['AP']:.3f}"],
            ["AP50", f"{m['AP50']:.3f}", "–"], ["AP75", f"{m['AP75']:.3f}", "–"],
            ["AP small / medium / large", f"{m['AP_small']:.3f} / {m['AP_medium']:.3f} / {m['AP_large']:.3f}", "–"],
        ]),
        f"At the default score threshold ({op['score_threshold']}), matching at IoU ≥ 0.5: precision "
        f"**{_p(op['precision'])}**, recall **{_p(op['recall'])}** ({op['true_positives']} of {op['ground_truth_objects']} objects).",
        "Estimated person count against the annotated count (images without crowd regions):",
        _table(["True persons", "Images", "Mean true", "Mean estimated", "Estimated ÷ true"],
               [[k, v["images"], f"{v['mean_gt']:.1f}", f"{v['mean_estimated']:.1f}", f"{v['ratio_estimated_to_gt']:.2f}"]
                for k, v in people.items()]),
        f"Median latency {d['latency_ms']['p50']:.0f} ms per photo.",
    ])


def clip_section(c: dict) -> str:
    cz, c80, ap = c["cifar10_zero_shot"], c["coco80"], c["all_packs"]
    sweep = _table(["Cosine floor", "COCO photos below", "Synthetic images below"],
                   [[f"{r['floor']:.2f}" + (" (current)" if abs(r["floor"] - ap["current_floor"]) < 1e-9 else ""),
                     _p(r["coco_below"]), _p(r["synthetic_below"])] for r in ap["cosine_floor_sweep"]])
    return "\n\n".join([
        "## General recognition (CLIP ViT-B/32)",
        f"**CIFAR-10 zero-shot:** top-1 accuracy **{_p(cz['top1_accuracy'])}** on {cz['data']}; "
        f"published {_p(cz['published_reference']['top1_accuracy'])} ({cz['published_reference']['source']}).",
        _bands(cz["by_band"], True),
        f"**COCO photos, 80 COCO names + catch-all:** the top label names an annotated object in **{_p(c80['hit_rate'])}** "
        f"of {c80['data'].split(',')[1].strip()}; catch-all chosen {_p(c80['catch_all_top_rate'])}.",
        _bands(c80["by_band"], True, "Hit rate"),
        f"**Candidates: {ap['labels']}.** Share of images per band, real photos vs synthetic meaningless images.",
        _table(["Band", "COCO photos", "Synthetic"],
               [[b, _p(ap["coco_bands"][b]["share"]), _p(ap["synthetic_bands"][b]["share"])] for b in ap["coco_bands"]]),
        "Cosine-floor check (the 'weak similarity' rule alone):",
        sweep,
    ] + ([
        f"**Wrong label list** ({c['wrong_label_list']['labels']}): {c['wrong_label_list']['data']}. "
        "The animal photos have no correct answer in this list, so they should be flagged; the vehicle photos should not.",
        _table(["Band", "Animal photos (no right answer)", "Vehicle photos"],
               [[b, _p(c["wrong_label_list"]["animal_photos_bands"][b]["share"]),
                 _p(c["wrong_label_list"]["vehicle_photos_bands"][b]["share"])] for b in c["wrong_label_list"]["animal_photos_bands"]]),
        _table(["Cosine floor", "Animal photos below (good)", "Vehicle photos below (bad)"],
               [[f"{r['floor']:.2f}" + (" (current)" if abs(r["floor"] - ap["current_floor"]) < 1e-9 else ""),
                 _p(r["animal_photos_below"]), _p(r["vehicle_photos_below"])] for r in c["wrong_label_list"]["cosine_floor_sweep"]]),
    ] if "wrong_label_list" in c else []))


def ocr_section(o: dict) -> str:
    by_lang = _table(["Language", "Style", "Reads", "Mean CER", "Exact lines"],
                     [[r["lang"], r["style"], r["n"], f"{r['mean_cer']:.3f}", _p(r["exact_rate"])] for r in o["by_language"]])
    conds = sorted({r["condition"] for r in o["by_condition_options"]})
    opts = list(dict.fromkeys(r["options"] for r in o["by_condition_options"]))
    lookup = {(r["condition"], r["options"]): r["mean_cer"] for r in o["by_condition_options"]}
    by_cond = _table(["Condition"] + [f"CER, {x}" for x in opts],
                     [[c] + [f"{lookup[(c, x)]:.3f}" for x in opts] for c in conds])
    ce = o["confidence_vs_error"]
    return "\n\n".join([
        "## OCR (EasyOCR)",
        f"Data: {o['data']}. Metric: {o['metric']}.",
        "All conditions and preprocessing options pooled, per language:",
        by_lang,
        "Per condition (all languages), by preprocessing:",
        by_cond,
        f"Confidence as a warning signal: reads with mean confidence ≥ 0.5 had mean CER "
        f"{ce['reads_with_mean_conf_ge_0.5']['mean_cer']:.3f} (n={ce['reads_with_mean_conf_ge_0.5']['n']}); below 0.5, "
        f"{ce['reads_with_mean_conf_lt_0.5']['mean_cer']:.3f} (n={ce['reads_with_mean_conf_lt_0.5']['n']}). "
        f"Spearman (confidence, CER) = {ce['spearman']:.2f}.",
    ])


def routing_section(r: dict) -> str:
    texts = r["ocr"]["text_images"]
    langs = sorted({k.rsplit("_", 1)[1] for k in texts})
    kinds = ("text_line", "text_on_photo", "text_page")
    text_table = _table(["Language", "Single line", "Line on a photo", "Two-line page"],
                        [[lang] + [_p(texts[f"{k}_{lang}"]["suggested_rate"]) for k in kinds] for lang in langs])
    cur_area, cur_frags = r["ocr"]["current_min_area"], r["ocr"].get("current_min_fragments")
    sweep = _table(["Min fragments", "Min text-region area", "Indian-script text found", "COCO photos where OCR fires"],
                   [[s.get("min_fragments", "–"), f"{s['min_area']:.0%}" + (
                       " (current)" if abs(s["min_area"] - cur_area) < 1e-9 and s.get("min_fragments") == cur_frags else ""),
                     _p(s["indic_text_recall"]), _p(s["coco_photo_fire_rate"])] for s in r["ocr"]["text_region_area_sweep"]])
    det, tr, q = r["detection"], r["traffic"], r["quantum"]
    return "\n\n".join([
        "## Auto routing",
        f"Data: {r['data']}.",
        "OCR suggested for rendered text (rate):",
        text_table,
        f"On random COCO photos OCR was suggested for {_p(r['ocr']['coco_photos']['suggested_rate'])} "
        f"(readable English text in {_p(r['ocr']['coco_photos']['readable_text_rate'])}). {r['ocr']['coco_photos']['note']}.",
        "Text-region rule threshold sweep:",
        sweep,
        f"**Detection** suggested for {_p(det['recall']['suggested_rate'])} of photos where {det['ground_truth']} "
        f"(n={det['n_with']}), and for {_p(det['suggested_without_key_object']['suggested_rate'])} of the others "
        f"(n={det['n_without']}).",
        f"**Traffic sign** suggested for {_p(tr['coco_stop_sign_photos']['suggested_rate'])} of {tr['coco_stop_sign_photos']['n']} "
        f"COCO photos containing a stop sign, and {_p(tr['coco_random_photos']['suggested_rate'])} of random photos. {tr['note']}.",
        f"**Quantum** hybrid accepted {_p(q['hybrid_accepted_rate_on_coco'])} of random COCO photos on its own; with the CLIP-agreement "
        f"rule it was suggested for {_p(q['suggested_rate_on_coco'])} ({q['suggested_and_class_present']} of {q['suggested_total']} "
        f"suggestions had that class annotated). Accepted although the class is absent: {q['accepted_but_class_absent']} photos."
        + (" Photos showing its own classes, accepted / total: " + ", ".join(
            f"{k} {v['accepted']}/{v['n']}" for k, v in q["photos_showing_its_classes"].items()) + "."
           if "photos_showing_its_classes" in q else ""),
        f"**General** suggested for {_p(r['general']['suggested_rate'])}; nothing suggested for {_p(r['nothing_suggested_on_coco'])}. "
        f"Median Auto latency {r['latency_ms']['p50']:.0f} ms.",
    ])


def quality_section(q: dict) -> str:
    c = q["coco_photos"]
    sweep = _table(["Blur threshold", "Photos flagged"] + [f"Blur r={k[6:-8]} flagged" for k in q["blur_threshold_sweep"][0] if k.startswith("blur_r")],
                   [[f"{s['threshold']}" + (" (current)" if s["threshold"] == q["current"]["blur_threshold"] else ""),
                     _p(s["photos_flagged"])] + [_p(v) for k, v in s.items() if k.startswith("blur_r")] for s in q["blur_threshold_sweep"]])
    return "\n\n".join([
        "## Upload quality checks",
        f"Data: {q['data']}.",
        f"Warnings on ordinary photos: blank {_p(c['blank_warning_rate'])}, blurry {_p(c['blurry_warning_rate'])}, "
        f"tiny {_p(c['tiny_warning_rate'])}.",
        "Blurred copies flagged: " + ", ".join(f"radius {k}: {_p(v)}" for k, v in q["blurred_flag_rate_by_radius"].items()) + ".",
        "Blank variants flagged: " + ", ".join(f"{k}: {_p(v)}" for k, v in q["blank_flag_rate_by_kind"].items()) + ".",
        sweep,
        q["note"],
    ])


def trained_models_section() -> str:
    parts = []
    g = _load(config.GTSRB_OUTPUT_DIR / "metrics.json")
    if g:
        rj = g["rejection"]
        parts.append("\n\n".join([
            "## Traffic signs (GTSRB CNN, trained in this project)",
            _table(["Metric", "Value"], [
                ["Test accuracy", _p(g["test"]["accuracy"], 2)], ["Macro F1", f"{g['test']['macro_f1']:.3f}"],
                ["ECE before → after temperature scaling",
                 f"{g['calibration_test']['uncalibrated']['ece']:.4f} → {g['calibration_test']['calibrated']['ece']:.4f}"],
                ["Coverage (accepted test images)", _p(rj["test_coverage"])],
                ["Accuracy on accepted images", _p(rj["test_accuracy_on_accepted"], 2)],
            ]),
            f"Source: outputs/gtsrb/metrics.json ({g['created'][:10]}).",
        ]))
    s = _load(config.QUANTUM_OUTPUT_DIR / "summary.json")
    if s:
        main = [m for m in s["models"] if m["group"] == "main"] or s["models"][:4]
        pdiff = s["paired_difference_hybrid_minus_classical"]
        parts.append("\n\n".join([
            "## Hybrid quantum vs classical (CIFAR-10, 4 classes)",
            _table(["Model", "Parameters", "Test accuracy (mean ± std over seeds)"],
                   [[m["model"], m["params_total"], f"{100 * m['test_acc']['mean']:.2f} ± {100 * m['test_acc']['std']:.2f}%"
                     if isinstance(m["test_acc"], dict) else _p(m["test_acc"], 2)] for m in main]),
            f"Paired difference hybrid − classical: {100 * pdiff['mean']:+.1f} ± {100 * pdiff['std']:.1f} points "
            f"over {pdiff['n_seeds']} seeds. Source: outputs/quantum/summary.json ({s['created'][:10]}).",
        ]))
    b = _load(config.BENCHMARK_OUTPUT_DIR / "latency.json")
    if b:
        rows = [[r["engine"], f"{r['warm']['median_ms']:.1f}", f"{r['cold_load_ms']:.0f}" if "cold_load_ms" in r else "–"]
                for r in b["rows"] if "warm" in r]
        parts.append("\n\n".join(["## Speed (CPU)", _table(["Engine", "Median ms per image", "First load ms"], rows),
                                  f"Source: outputs/benchmarks/latency.json ({b['created'][:10]}), synthetic inputs."]))
    return "\n\n".join(parts)


SECTIONS = {"detection": detection_section, "clip": clip_section, "ocr": ocr_section,
            "routing": routing_section, "quality": quality_section}


def write_report() -> Path:
    out = config.EVALUATION_OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    parts = ["# QVision AI: evaluation report",
             "Generated by `python evaluate.py` from the result files in `outputs/`. "
             "Every number below is read from those files; see LIMITATIONS.md for what they do not show."]
    for name, fn in SECTIONS.items():
        data = _load(out / f"{name}.json")
        if data:
            try:
                parts.append(fn(data) + f"\n\n_Source: outputs/evaluation/{name}.json, {data['created'][:10]}, "
                                        f"{data['wall_clock_s'] / 60:.1f} min._")
            except (KeyError, TypeError, ValueError) as err:
                parts.append(f"## {name}\n\nCould not format {name}.json ({type(err).__name__}: {err}); re-run the task.")
    parts.append(trained_models_section())
    path = out / "report.md"
    path.write_text("\n\n".join(p for p in parts if p) + "\n", encoding="utf-8")
    return path
