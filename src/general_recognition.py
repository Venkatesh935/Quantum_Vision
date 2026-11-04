"""Open-vocabulary recognition with CLIP.

Scores are a softmax over the *candidate list only*: they say which candidate
matches best relative to the others, not how likely the label is in general.
The UI calls them "relative match scores". Bands come from the documented
rules in ``confidence_band``; thresholds live in config.py.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import config
from src.results import ConfidenceBand, LabelScore, RecognitionResult

if TYPE_CHECKING:
    import torch
    from PIL import Image

# ====================================================================== label packs


@dataclass(frozen=True)
class LabelPack:
    key: str
    name: str
    description: str
    labels: tuple[str, ...]


class LabelPackError(ValueError):
    pass


def load_label_pack(path: Path) -> LabelPack:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LabelPackError(f"{path.name}: cannot read ({exc})") from exc
    labels = raw.get("labels")
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
        raise LabelPackError(f"{path.name}: 'labels' must be a non-empty list of strings")
    return LabelPack(
        key=path.stem,
        name=str(raw.get("name", path.stem)),
        description=str(raw.get("description", "")),
        labels=tuple(dedupe(labels)),
    )


def load_label_packs(directory: Path = config.LABELS_DIR) -> tuple[dict[str, LabelPack], list[str]]:
    """Returns (packs by key, error messages for packs that failed to load)."""
    packs: dict[str, LabelPack] = {}
    errors: list[str] = []
    for path in sorted(directory.glob("*.json")):
        try:
            pack = load_label_pack(path)
            packs[pack.key] = pack
        except LabelPackError as exc:
            errors.append(str(exc))
    return packs, errors


def dedupe(labels) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for label in labels:
        clean = " ".join(str(label).split())
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            out.append(clean)
    return out


def parse_custom_labels(text: str, limit: int = config.MAX_CUSTOM_LABELS) -> tuple[list[str], list[str]]:
    """Split on commas/newlines/semicolons. Returns (labels, warnings)."""
    labels = dedupe(re.split(r"[,\n;]+", text or ""))
    notes: list[str] = []
    too_long = [x for x in labels if len(x) > 60]
    if too_long:
        labels = [x for x in labels if len(x) <= 60]
        notes.append(f"Skipped {len(too_long)} label(s) longer than 60 characters.")
    if len(labels) > limit:
        notes.append(f"Only the first {limit} custom labels are used.")
        labels = labels[:limit]
    return labels, notes


def build_candidates(
    packs: dict[str, LabelPack],
    pack_key: str,
    custom: list[str],
    custom_only: bool,
) -> tuple[list[str], str]:
    """Returns (candidate labels, human-readable source description)."""
    if custom_only:
        return dedupe(custom), "custom labels"
    if pack_key == config.ALL_PACKS_KEY:
        base = [label for p in packs.values() for label in p.labels]
        source = f"all {len(packs)} label packs"
    else:
        base = list(packs[pack_key].labels)
        source = f"label pack '{packs[pack_key].name}'"
    if custom:
        source += " + custom labels"
    return dedupe(base + custom), source


# ====================================================================== scoring rules


def normalized_entropy(probs: list[float]) -> float:
    k = len(probs)
    if k <= 1:
        return 0.0
    h = -sum(p * math.log(p) for p in probs if p > 0)
    return h / math.log(k)


def confidence_band(
    top_score: float,
    margin: float,
    entropy: float,
    top_cosine: float,
    rejected: bool,
) -> tuple[ConfidenceBand, list[str]]:
    """Documented rules (thresholds in config.py). Returns (band, reasons)."""
    reasons: list[str] = []
    if rejected:
        reasons.append("The best match is the catch-all 'something else' option.")
    if top_cosine < config.CLIP_UNRELIABLE_MAX_COSINE:
        reasons.append(
            f"Weak image-text similarity ({top_cosine:.3f} < {config.CLIP_UNRELIABLE_MAX_COSINE}): "
            "no candidate describes the image well."
        )
    if top_score < config.CLIP_UNRELIABLE_TOP_SCORE:
        reasons.append(f"Top score {top_score:.2f} is below {config.CLIP_UNRELIABLE_TOP_SCORE}.")
    if entropy > config.CLIP_UNRELIABLE_ENTROPY:
        reasons.append(f"Scores are spread almost evenly (entropy {entropy:.2f}).")
    if reasons:
        return ConfidenceBand.UNRELIABLE, reasons

    if top_score >= config.CLIP_HIGH_TOP_SCORE and margin >= config.CLIP_HIGH_MARGIN:
        return ConfidenceBand.HIGH, [
            f"Top score {top_score:.2f} ≥ {config.CLIP_HIGH_TOP_SCORE} and margin {margin:.2f} ≥ {config.CLIP_HIGH_MARGIN}."
        ]
    if top_score >= config.CLIP_MEDIUM_TOP_SCORE and margin >= config.CLIP_MEDIUM_MARGIN:
        return ConfidenceBand.MEDIUM, [
            f"Top score {top_score:.2f} ≥ {config.CLIP_MEDIUM_TOP_SCORE} and margin {margin:.2f} ≥ {config.CLIP_MEDIUM_MARGIN}."
        ]
    if margin < config.CLIP_MEDIUM_MARGIN:
        return ConfidenceBand.LOW, [f"Small margin between the top two labels ({margin:.2f})."]
    return ConfidenceBand.LOW, [f"Top score {top_score:.2f} is below {config.CLIP_MEDIUM_TOP_SCORE}."]


def summarize(
    labels: list[str],
    probs: list[float],
    cosines: list[float],
    top_k: int,
    reject_label: str | None,
) -> dict:
    order = sorted(range(len(labels)), key=lambda i: probs[i], reverse=True)
    ranked = [LabelScore(labels[i], float(probs[i]), float(cosines[i])) for i in order]
    top = ranked[0]
    margin = top.score - (ranked[1].score if len(ranked) > 1 else 0.0)
    entropy = normalized_entropy(probs)
    rejected = reject_label is not None and top.label == reject_label
    # A rejected image is judged by the best *real* label's similarity.
    real = [r for r in ranked if r.label != reject_label]
    top_cosine = real[0].cosine if real else top.cosine
    band, reasons = confidence_band(top.score, margin, entropy, top_cosine, rejected)
    return {
        "top_k": ranked[:top_k],
        "all_scores": ranked,
        "margin": margin,
        "entropy": entropy,
        "rejected": rejected,
        "band": band,
        "band_reasons": reasons,
    }


# ====================================================================== model


def _pad_to_square(img: "Image.Image") -> "Image.Image":
    from PIL import Image

    side = max(img.size)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas


class ClipRecognizer:
    """Wraps a Hugging Face CLIP model. Construct via model_registry, not directly."""

    def __init__(self, model, processor, model_id: str, cache_dir: Path = config.CACHE_DIR):
        self.model = model.eval()
        self.processor = processor
        self.model_id = model_id
        self.cache_dir = cache_dir / "text_embeddings"
        self._memory: dict[str, "torch.Tensor"] = {}

    # ---------------------------------------------------------------- text side
    def _cache_key(self, labels: list[str], templates: tuple[str, ...]) -> str:
        payload = json.dumps([self.model_id, labels, list(templates)], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _encode_prompts(self, prompts: list[str]) -> "torch.Tensor":
        import torch

        out = []
        with torch.inference_mode():
            for i in range(0, len(prompts), 256):
                tok = self.processor.tokenizer(
                    prompts[i : i + 256], padding=True, truncation=True, return_tensors="pt"
                )
                pooled = self.model.text_model(
                    input_ids=tok["input_ids"], attention_mask=tok["attention_mask"]
                ).pooler_output
                out.append(self.model.text_projection(pooled))
        emb = torch.cat(out)
        return emb / emb.norm(dim=-1, keepdim=True)

    def text_embeddings(
        self, labels: list[str], templates: tuple[str, ...], reject_prompts: tuple[str, ...] | None
    ) -> tuple["torch.Tensor", bool]:
        """(K, D) normalised label embeddings, prompt-ensembled. Returns (emb, cache_hit)."""
        import torch

        key = self._cache_key(labels + ([config.CLIP_REJECT_LABEL] if reject_prompts else []), templates)
        if key in self._memory:
            return self._memory[key], True
        path = self.cache_dir / f"{key}.pt"
        if path.exists():
            try:
                emb = torch.load(path, map_location="cpu", weights_only=True)
                self._memory[key] = emb
                return emb, True
            except Exception:  # noqa: BLE001 - a bad cache file is simply rebuilt
                path.unlink(missing_ok=True)

        prompts = [t.format(label) for label in labels for t in templates]
        per_prompt = self._encode_prompts(prompts).view(len(labels), len(templates), -1)
        emb = per_prompt.mean(dim=1)
        if reject_prompts:
            emb = torch.cat([emb, self._encode_prompts(list(reject_prompts)).mean(dim=0, keepdim=True)])
        emb = emb / emb.norm(dim=-1, keepdim=True)

        self._memory[key] = emb
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save(emb, path)
        except OSError:
            pass  # caching is an optimisation only
        return emb, False

    # ---------------------------------------------------------------- image side
    def image_embedding(self, image: "Image.Image", tta: bool) -> tuple["torch.Tensor", list[str]]:
        import torch
        from PIL import ImageOps

        views = {"center crop": image}
        if tta:
            views["full image (padded)"] = _pad_to_square(image)
            views["horizontal flip"] = ImageOps.mirror(image)
        pixels = self.processor.image_processor(images=list(views.values()), return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            pooled = self.model.vision_model(pixel_values=pixels).pooler_output
            emb = self.model.visual_projection(pooled)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        mean = emb.mean(dim=0)
        return mean / mean.norm(), list(views)

    # ---------------------------------------------------------------- full pipeline
    def recognize(
        self,
        image: "Image.Image",
        labels: list[str],
        *,
        top_k: int = config.DEFAULT_TOP_K,
        templates: tuple[str, ...] = config.CLIP_TEMPLATES,
        include_reject: bool = True,
        tta: bool = False,
        label_source: str = "",
    ) -> RecognitionResult:
        import torch

        if len(labels) < 2 and not include_reject:
            raise ValueError("Need at least two candidate labels (or enable the catch-all option).")
        if not labels:
            raise ValueError("No candidate labels.")

        t0 = time.perf_counter()
        reject_prompts = config.CLIP_REJECT_PROMPTS if include_reject else None
        text_emb, cache_hit = self.text_embeddings(labels, templates, reject_prompts)
        t1 = time.perf_counter()
        img_emb, views = self.image_embedding(image, tta)
        t2 = time.perf_counter()

        all_labels = labels + ([config.CLIP_REJECT_LABEL] if include_reject else [])
        with torch.inference_mode():
            cos = text_emb @ img_emb
            probs = (self.model.logit_scale.exp() * cos).softmax(dim=-1)
        stats = summarize(
            all_labels,
            probs.tolist(),
            cos.tolist(),
            top_k,
            config.CLIP_REJECT_LABEL if include_reject else None,
        )
        t3 = time.perf_counter()

        notes = []
        if len(all_labels) <= 3:
            notes.append(
                "Very few candidates: scores are relative to this short list, "
                "so a high score does not mean the label is correct."
            )
        return RecognitionResult(
            model_name=config.CLIP_DISPLAY_NAME,
            task="general_recognition",
            latency_ms=(t3 - t0) * 1000,
            warnings=notes,
            label_source=label_source,
            n_candidates=len(all_labels),
            templates=list(templates),
            tta_views=views,
            text_cache_hit=cache_hit,
            timings_ms={
                "text_embeddings": (t1 - t0) * 1000,
                "image_embedding": (t2 - t1) * 1000,
                "scoring": (t3 - t2) * 1000,
            },
            **stats,
        )
