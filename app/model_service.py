"""Image model integrations for classification and visual description.

Hugging Face classifiers are loaded lazily and return model scores.
Gemini is opt-in and returns non-diagnostic visual observations only.
Without a configured classifier, no lesion scores are produced.
"""

import base64
import io
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image, ImageFilter, ImageOps, ImageStat

from .labels import LABEL_CODES, LABELS, describe

log = logging.getLogger(__name__)

_lock = threading.Lock()
_pipeline = None          # the HF pipeline, once loaded
_pipeline_failed = False  # don't retry a failed load on every request

_MODEL_LABEL_ALIASES = {
    "akiec": ("actinic_keratoses", "actinic_keratosis"),
    "bcc": ("basal_cell_carcinoma",),
    "bkl": ("benign_keratosis-like_lesions",),
    "df": ("dermatofibroma",),
    "mel": ("melanoma",),
    "nv": ("melanocytic_nevi", "melanocytic_nevus"),
    "vasc": ("vascular_lesions", "vascular_lesion"),
}


def _normalise_label(label):
    return re.sub(r"[^a-z0-9]", "", str(label).lower())


_LABEL_CODE_BY_NAME = {}
for _code, _details in LABELS.items():
    _LABEL_CODE_BY_NAME[_normalise_label(_code)] = _code
    _LABEL_CODE_BY_NAME[_normalise_label(_details[0])] = _code
    for _alias in _MODEL_LABEL_ALIASES.get(_code, ()):
        _LABEL_CODE_BY_NAME[_normalise_label(_alias)] = _code


def _label_code(label):
    return _LABEL_CODE_BY_NAME.get(_normalise_label(label))


class GeminiAPIError(RuntimeError):
    """A Gemini request failed or returned an unusable response."""


def gemini_available():
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def describe_with_gemini(image_bytes, mime_type):
    """Return non-diagnostic visual observations from Gemini."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise GeminiAPIError("Gemini is not configured on this server.")

    model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", model):
        raise GeminiAPIError("The configured Gemini model name is invalid.")

    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        + urllib.parse.quote(model, safe="")
        + ":generateContent"
    )
    prompt = (
        "Describe only directly visible, non-diagnostic image features such "
        "as focus, color variation, symmetry, or border appearance. Do not "
        "name or guess a skin condition, mention cancer, estimate risk or "
        "probabilities, or recommend treatment. If a lesion is visible, say "
        "that a photo cannot determine what it is and that a clinician can "
        "assess it. If the image is unclear, say so. Keep the response under "
        "80 words."
    )
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {
                    "inline_data": {
                        "mime_type": mime_type,
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                },
            ]
        }],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 180},
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                response_data = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 503 and attempt < 2:
                delay = 2 ** attempt
                log.warning(
                    "Gemini API returned HTTP 503; retrying in %s second(s)",
                    delay,
                )
                time.sleep(delay)
                continue

            log.error("Gemini API returned HTTP %s", exc.code)
            if exc.code == 503:
                message = (
                    "Gemini is temporarily unavailable (HTTP 503). "
                    "Please try again in a few minutes."
                )
            elif exc.code == 429:
                message = (
                    "Gemini's request limit was reached. Check the API "
                    "quota or try again later."
                )
            elif exc.code in (401, 403):
                message = (
                    "Gemini rejected the API key or its permissions. "
                    "Check the server configuration."
                )
            elif exc.code == 404:
                message = (
                    "The configured Gemini model was not found. Check "
                    "GEMINI_MODEL."
                )
            else:
                message = (
                    "Gemini could not process this image (HTTP "
                    f"{exc.code}). Check the model configuration and try again."
                )
            raise GeminiAPIError(message) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            log.error("Gemini API request failed: %s", exc)
            raise GeminiAPIError(
                "Gemini is unavailable right now. Please try again."
            ) from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            log.error("Gemini API returned invalid JSON")
            raise GeminiAPIError(
                "Gemini returned an unreadable response. Please try again."
            ) from exc

    try:
        parts = response_data["candidates"][0]["content"]["parts"]
        text = "\n".join(
            part["text"] for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ).strip()
    except (KeyError, IndexError, TypeError) as exc:
        log.error("Gemini API response did not contain text")
        raise GeminiAPIError(
            "Gemini did not return visual observations. Please try again."
        ) from exc

    if not text:
        raise GeminiAPIError(
            "Gemini did not return visual observations. Please try again."
        )
    return text[:2000]


def check_image_quality(image):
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
                    model_labels = [str(v) for v in id2label.values()]

            matched = (
                not model_labels
                or any(_label_code(model_label) for model_label in model_labels)
            )

            if not matched:
                log.error(
                    "Model %s has no labels matching the supported categories "
                    "(%s). No classifier is available.",
                    model_id, LABEL_CODES,
                )
                _pipeline_failed = True
                return None

            _pipeline = pipe
            log.info("DermaScan engine status: active engine = model (model_id=%s)", model_id)
        except Exception as exc:  # missing torch, offline, bad id...
            _pipeline_failed = True
            log.warning("Could not load model %s (%s)", model_id, exc)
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
        code = _label_code(item["label"])
        if code:
            scores[code] = scores.get(code, 0.0) + float(item["score"])
    if not scores:
        return None
    for code in LABEL_CODES:
        scores.setdefault(code, 0.0)
    return _normalise(scores)

def predict(image_bytes):
    """Returns (ranked_results, mode, quality_warnings) where each result is a dict
    with the label description plus a model score between 0 and 1.

    The result list is empty when no classifier is available.
    """
    image = Image.open(io.BytesIO(image_bytes))
    image.load()
    # Phone photos are often stored rotated; honour EXIF orientation
    # so the model sees the lesion the way the user framed it.
    image = ImageOps.exif_transpose(image)

    quality_warnings = check_image_quality(image)

    pipe = _load_pipeline()
    if pipe is None:
        return [], "demo", quality_warnings

    try:
        rgb = image.convert("RGB")
        rgb.thumbnail((1024, 1024))  # bound CPU/memory on huge photos
        ranked = _predict_with_model(pipe, rgb)
    except Exception as exc:
        log.warning("Model inference failed: %s", exc)
        ranked = None
    if not ranked:
        return [], "demo", quality_warnings

    results = []
    for code, prob in ranked:
        item = describe(code)
        item["confidence"] = round(prob, 4)
        results.append(item)
    return results, "model", quality_warnings


def engine_status():
    if _pipeline is not None:
        return {"engine": "model",
                "model_id": os.environ.get("MODEL_ID", "")}
    return {"engine": "demo",
            "model_id": os.environ.get("MODEL_ID", "")}
