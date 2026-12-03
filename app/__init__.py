"""
DermaScan - preliminary skin-lesion screening.

Flask application factory. Configuration comes from the environment
(see .env.example); nothing secret is hard-coded, and the app runs
out of the box in demo-engine mode with zero configuration.
"""

import io
import os
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image

from . import model_service
from .history import History

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024          # 8 MB is plenty for a photo
RATE_LIMIT = 20                              # predictions per IP per hour
BASE_DIR = Path(__file__).resolve().parent.parent


def _is_valid_image(data):
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        return img.format in {"JPEG", "PNG", "WEBP"}
    except Exception:
        return False


def create_app(test_config=None):
    app = Flask(__name__,
                template_folder=str(BASE_DIR / "templates"),
                static_folder=str(BASE_DIR / "static"))
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
        SECRET_KEY=os.environ.get("SECRET_KEY", "dev-only-change-me"),
    )
    if test_config:
        app.config.update(test_config)

    db_path = (test_config or {}).get(
        "HISTORY_DB", os.environ.get(
            "HISTORY_DB", str(BASE_DIR / "data" / "history.sqlite3")))
    history = History(db_path)
    hits = defaultdict(deque)   # ip -> deque[timestamps], in-memory

    # -- security headers on every response --------------------------
    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; "
            "style-src 'self'; script-src 'self'")
        return response

    def rate_limited(ip):
        now = time.time()
        window = hits[ip]
        while window and now - window[0] > 3600:
            window.popleft()
        if len(window) >= RATE_LIMIT:
            return True
        window.append(now)
        return False

    # -- pages ---------------------------------------------------------
    @app.get("/")
    def index():
        return render_template(
            "index.html",
            gemini_enabled=model_service.gemini_available(),
        )

    @app.get("/health")
    def health():
        return jsonify({
            "status": "ok",
            "gemini_available": model_service.gemini_available(),
            **model_service.engine_status(),
        })

    # -- API -----------------------------------------------------------
    @app.post("/api/predict")
    def predict():
        if rate_limited(request.remote_addr or "unknown"):
            return jsonify({"error": "Too many scans from this address. "
                                     "Please wait a while and try again."}), 429

        upload = request.files.get("image")
        if upload is None or upload.filename == "":
            return jsonify({"error": "No image was sent."}), 400

        ext = upload.filename.rsplit(".", 1)[-1].lower() \
            if "." in upload.filename else ""
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify({"error": "Please upload a JPG, PNG or "
                                     "WebP image."}), 400

        data = upload.read()
        if not data:
            return jsonify({"error": "That file is empty."}), 400
        if not _is_valid_image(data):
            # the extension said "image" but the bytes disagree -
            # this is the check that stops disguised uploads
            return jsonify({"error": "That file is not a valid image."}), 400

        abcde_count = request.form.get("abcde_count", 0, type=int)
        abcde_count = max(0, min(5, abcde_count))

        if request.form.get("analysis_mode") == "gemini":
            if request.form.get("gemini_consent") != "1":
                return jsonify({
                    "error": "Consent is required before sending this photo "
                             "to Google Gemini."
                }), 400
            if not model_service.gemini_available():
                return jsonify({
                    "error": "Gemini is not configured on this server."
                }), 503

            image = Image.open(io.BytesIO(data))
            image.load()
            mime_type = Image.MIME.get(image.format)
            if not mime_type:
                return jsonify({
                    "error": "That image format is not supported."
                }), 400
            try:
                observations = model_service.describe_with_gemini(
                    data, mime_type
                )
            except model_service.GeminiAPIError as exc:
                return jsonify({"error": str(exc)}), 502

            return jsonify({
                "engine": "gemini",
                "observations": observations,
                "results": [],
                "quality_warnings": model_service.check_image_quality(image),
                "abcde_count": abcde_count,
                "scanned_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "disclaimer": "AI-generated visual observations only; this "
                              "is not a diagnosis. See a dermatologist about "
                              "any lesion that concerns you.",
            })

        if request.form.get("analysis_mode"):
            return jsonify({"error": "Unsupported analysis mode."}), 400

        results, mode, quality_warnings = model_service.predict(data)
        if mode == "demo":
            return jsonify({
                "engine": "demo",
                "results": [],
                "quality_warnings": quality_warnings,
                "abcde_count": abcde_count,
                "scanned_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "disclaimer": "No image-classification model is available. "
                              "Demo mode does not provide lesion "
                              "classifications or medical probabilities.",
            })

        entry = history.add(data, results[0], mode, abcde_count)
        return jsonify({
            "engine": mode,
            "results": results,
            "quality_warnings": quality_warnings,
            "abcde_count": abcde_count,
            "scanned_at": entry["created_at"],
            "disclaimer": "Preliminary screening only. This is not a "
                          "diagnosis - see a dermatologist about any "
                          "lesion that concerns you.",
        })

    @app.get("/api/history")
    def get_history():
        return jsonify({"scans": history.recent()})

    @app.delete("/api/history")
    def clear_history():
        history.clear()
        return jsonify({"cleared": True})

    @app.errorhandler(413)
    def too_large(_err):
        return jsonify({"error": "That image is larger than 8 MB. "
                                 "Please upload a smaller photo."}), 413

    return app
