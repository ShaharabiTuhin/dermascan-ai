"""
model_service.py - one place that answers "what does this image
most likely show?", whichever engine is available.

Two engines, in order of preference:

1. A real Vision Transformer from Hugging Face, loaded lazily on the
   first request (loading at import time would make the app take
   half a minute to boot and would crash it on machines without the
   ML stack). Set MODEL_ID in .env and install requirements-ml.txt.
   The pipeline runs on GPU when PyTorch sees one, CPU otherwise,
   and the loaded pipeline is cached for the life of the process.

2. A clearly-labelled DEMO engine used when the ML stack is not
   installed. It scores the image from simple colour/texture
   statistics so the whole product - upload, ranking, history,
   UI - can be tried end to end. Its output says mode="demo" and
   the UI shows a badge, because presenting a heuristic as a
   medical model would be dishonest. It is a placeholder for the
   real model, nothing more.

The image is processed in memory and never written to disk.
"""

import hashlib
import io
import logging
import math
import os
import threading

from PIL import Image, ImageFilter, ImageStat

from .labels import LABEL_CODES, describe

log = logging.getLogger(__name__)

_lock = threading.Lock()
_pipeline = None          # the HF pipeline, once loaded
_pipeline_failed = False  # don't retry a failed load on every request


def _check_image_quality(image):
    """Analyse image and return a list of gentle quality warning strings."""
    warnings = []
    try:
        width, height = image.size
        if width < 256 or height < 256:
            warnings.append(
                "Image is quite small (under 256x256 pixels); a closer, higher-resolution photo may give clearer results."
            )

        gray = image.convert("L")
        stat = ImageStat.Stat(gray)
        mean_brightness = stat.mean[0]

        if mean_brightness < 35:
            warnings.append(
                "Image is very dark; try taking the photo in better lighting."
            )
        elif mean_brightness > 225:
            warnings.append(
                "Image appears overexposed or washed out; check for flash glare."
            )

        edges = gray.filter(ImageFilter.FIND_EDGES)
        edge_stat = ImageStat.Stat(edges)
        if edge_stat.mean[0] < 3.5 or edge_stat.stddev[0] < 8.0:
            warnings.append(
                "Image may be blurry or lack sharp focus; ensure the lesion is crisp and in focus."
            )
    except Exception as exc:
        log.warning("Image quality check encountered an issue: %s", exc)

    return warnings


def _load_pipeline():
    """Returns the HF image-classification pipeline or None."""
    global _pipeline, _pipeline_failed
    if _pipeline is not None or _pipeline_failed:
        return _pipeline
    with _lock:
        if _pipeline is not None or _pipeline_failed:
            return _pipeline
        model_id = os.environ.get("MODEL_ID", "").strip()
        if not model_id:
            _pipeline_failed = True
            log.info("DermaScan engine status: active engine = demo (MODEL_ID not set)")
            return None
        try:
            from transformers import pipeline
            log.info("Loading model %s (first request, may download)", model_id)
            pipe = pipeline("image-classification", model=model_id)

            model_labels = []
            if hasattr(pipe, "model") and hasattr(pipe.model, "config"):
                config = pipe.model.config
                id2label = getattr(config, "id2label", None)
                if id2label and isinstance(id2label, dict):
                    model_labels = [str(v).lower() for v in id2label.values()]

            matched = False
            if model_labels:
                for ml in model_labels:
                    if any(c == ml or LABELS_NAME[c] in ml or ml in LABELS_NAME[c] for c in LABEL_CODES):
                        matched = True
                        break
            else:
                matched = True

            if not matched:
                log.error("Model %s loaded, but none of its labels match the 7 HAM10000 categories (%s). Staying on demo engine.", model_id, LABEL_CODES)
                _pipeline_failed = True
                return None

            _pipeline = pipe
            log.info("DermaScan engine status: active engine = model (model_id=%s)", model_id)
        except Exception as exc:  # missing torch, offline, bad id...
            _pipeline_failed = True
            log.warning("Could not load model %s (%s) - using demo engine", model_id, exc)
    return _pipeline


def _normalise(scores):
    """Turn raw scores into (code, probability) pairs summing to 1."""
    total = sum(scores.values()) or 1.0
    ranked = sorted(((code, s / total) for code, s in scores.items()),
                    key=lambda item: item[1], reverse=True)
    return ranked


def _predict_with_model(pipe, image):
    results = pipe(image)
    scores = {}
    for item in results:
        label = str(item["label"]).lower()
        # HF models variously label outputs "mel", "Melanoma",
        # "LABEL_4"... map anything recognisable onto our 7 codes,
        # and keep unrecognised labels out rather than guessing.
        code = next((c for c in LABEL_CODES
                     if c == label or LABELS_NAME[c] in label), None)
        if code:
            scores[code] = scores.get(code, 0.0) + float(item["score"])
    if not scores:
        return None
    for code in LABEL_CODES:
        scores.setdefault(code, 0.0)
    return _normalise(scores)


# lowercase display names, used when matching HF label strings
from .labels import LABELS as _LABELS  # noqa: E402
LABELS_NAME = {code: data[0].lower() for code, data in _LABELS.items()}


def _predict_demo(image_bytes, image):
    """Deterministic heuristic scoring from image statistics.

    Uses the mean RGB, the darkness spread and a hash of the bytes,
    so the same image always gets the same answer and different
    images get visibly different rankings. It is stable and demoable
    - and it is NOT a medical model (see module docstring).
    """
    small = image.convert("RGB").resize((32, 32))
    pixels = list(small.getdata())
    n = len(pixels)
    mean = [sum(p[i] for p in pixels) / n for i in range(3)]
    spread = math.sqrt(sum((p[0] - mean[0]) ** 2 for p in pixels) / n)

    digest = hashlib.sha256(image_bytes).digest()
    seed = [digest[i] / 255.0 for i in range(len(LABEL_CODES))]

    # hand-tuned nudges: very dark, high-contrast lesions lean towards
    # the pigmented classes; reddish images towards vascular, etc.
    darkness = 1.0 - (sum(mean) / 3.0) / 255.0
    redness = mean[0] / (mean[1] + mean[2] + 1.0)
    base = {
        "nv":    0.30 + 0.25 * darkness,
        "mel":   0.10 + 0.30 * darkness * (spread / 60.0),
        "bkl":   0.16 + 0.10 * (spread / 60.0),
        "bcc":   0.10 + 0.12 * redness,
        "akiec": 0.09 + 0.10 * redness,
        "vasc":  0.07 + 0.22 * max(0.0, redness - 0.9),
        "df":    0.08 + 0.08 * darkness,
    }
    scores = {code: max(0.01, base[code] * (0.55 + seed[i]))
              for i, code in enumerate(LABEL_CODES)}
    return _normalise(scores)


def predict(image_bytes):
    """Returns (ranked_results, mode, quality_warnings) where each result is a dict
    with the label description plus a confidence between 0 and 1."""
    image = Image.open(io.BytesIO(image_bytes))
    image.load()

    quality_warnings = _check_image_quality(image)

    pipe = _load_pipeline()
    ranked, mode = None, "demo"
    if pipe is not None:
        try:
            ranked = _predict_with_model(pipe, image.convert("RGB"))
            if ranked:
                mode = "model"
        except Exception as exc:
            log.warning("Model inference failed (%s) - using demo engine", exc)
            ranked = None
    if ranked is None:
        ranked = _predict_demo(image_bytes, image)

    results = []
    for code, prob in ranked:
        item = describe(code)
        item["confidence"] = round(prob, 4)
        results.append(item)
    return results, mode, quality_warnings


def engine_status():
    if _pipeline is not None:
        return {"engine": "model",
                "model_id": os.environ.get("MODEL_ID", "")}
    return {"engine": "demo",
            "model_id": os.environ.get("MODEL_ID", "")}
