"""
DermaScan - preliminary skin-lesion screening.

Flask application factory. Configuration comes from the environment
(see .env.example); nothing secret is hard-coded, and the app runs
out of the box in demo-engine mode with zero configuration.
"""

import hashlib
import io
import os
import secrets
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request, session
from PIL import Image, ImageOps

from . import model_service
from .history import History

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024          # 8 MB is plenty for a photo
MAX_IMAGE_PIXELS = 40_000_000                # decompression-bomb guard
RATE_LIMIT = 20                              # predictions per IP per hour
BASE_DIR = Path(__file__).resolve().parent.parent


def _is_valid_image(data):
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_IMAGE_PIXELS:
            return False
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
        # No hard-coded fallback secret: without SECRET_KEY each process
        # gets a random one (browser history sessions reset on restart).
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        # Vercel is always HTTPS, so default the cookie to Secure there.
        SESSION_COOKIE_SECURE=(
            os.environ.get("COOKIE_SECURE") == "1"
            or bool(os.environ.get("VERCEL"))),
        PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 30,
    )
    if test_config:
        app.config.update(test_config)

    # Serverless filesystems (Vercel) are read-only except /tmp, and
    # create_app() runs at import time there - writing the history DB
    # under the project directory crashed the whole function with
    # 500 FUNCTION_INVOCATION_FAILED. /tmp is writable but ephemeral
    # (per instance), which is fine for convenience history.
    default_db = (
        "/tmp/dermascan/history.sqlite3"
        if os.environ.get("VERCEL")
        else str(BASE_DIR / "data" / "history.sqlite3"))
    db_path = (test_config or {}).get(
        "HISTORY_DB", os.environ.get("HISTORY_DB", default_db))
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
            "style-src 'self'; script-src 'self'; "
            "base-uri 'self'; form-action 'self'; frame-ancestors 'none'")
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()")
        if request.is_secure:
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains")
        return response

    def owner_hash():
        # Anonymous per-browser history scope: a random id in an
        # httpOnly signed cookie; only its hash reaches the database,
        # so one visitor can never list or clear another's scans.
        if "owner_id" not in session:
            session["owner_id"] = secrets.token_hex(16)
            session.permanent = True
        return hashlib.sha256(session["owner_id"].encode()).hexdigest()

    def rate_limited(ip):
        now = time.time()
        if len(hits) > 4096:  # bound memory: drop expired windows
            for key in [k for k, w in hits.items()
                        if not w or now - w[-1] > 3600]:
                del hits[key]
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
            "engine": model_service.engine_status()["engine"],
            "model_configured": bool(
                model_service.engine_status()["model_id"]),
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
            # Re-encode before it leaves this server: applies EXIF
            # orientation, strips EXIF/GPS metadata, bounds the size.
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((1600, 1600))
            buf = io.BytesIO()
            image.save(buf, "JPEG", quality=88)
            try:
                observations = model_service.describe_with_gemini(
                    buf.getvalue(), "image/jpeg"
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

        entry = history.add(data, results[0], mode, abcde_count,
                            owner_hash=owner_hash())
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
        return jsonify({"scans": history.recent(owner_hash=owner_hash())})

    @app.delete("/api/history")
    def clear_history():
        history.clear(owner_hash=owner_hash())
        return jsonify({"cleared": True})

    @app.errorhandler(413)
    def too_large(_err):
        return jsonify({"error": "That image is larger than 8 MB. "
                                 "Please upload a smaller photo."}), 413

    return app
