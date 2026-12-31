"""End-to-end tests through the Flask test client.

External model calls are mocked; no ML stack or API key is needed.
Run:  python -m pytest tests/ -q
"""

import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from app import create_app, model_service
from app.history import History
from app.labels import LABEL_CODES, describe


def make_app(tmp_path):
    return create_app({"TESTING": True,
                       "HISTORY_DB": str(tmp_path / "h.sqlite3")})


def image_upload(colour=(120, 60, 50), fmt="PNG", name="lesion.png"):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), colour).save(buf, fmt)
    buf.seek(0)
    return {"image": (buf, name)}


def model_results():
    scores = [0.4, 0.2, 0.12, 0.1, 0.08, 0.06, 0.04]
    return [
        {**describe(code), "confidence": score}
        for code, score in zip(LABEL_CODES, scores)
    ]


def test_home_page_loads_without_gemini_consent_control(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = make_app(tmp_path).test_client()
    page = client.get("/")
    assert page.status_code == 200
    assert b"DermaScan" in page.data
    assert b"Preliminary screening only" in page.data
    assert b'id="gemini-consent"' not in page.data


def test_health_reports_demo_engine(tmp_path):
    client = make_app(tmp_path).test_client()
    data = client.get("/health").get_json()
    assert data["status"] == "ok"
    assert data["engine"] == "demo"


def test_demo_mode_does_not_return_simulated_diagnoses(tmp_path):
    client = make_app(tmp_path).test_client()
    res = client.post("/api/predict", data=image_upload(),
                      content_type="multipart/form-data")
    assert res.status_code == 200
    body = res.get_json()
    assert body["engine"] == "demo"
    assert body["results"] == []
    assert "does not provide lesion classifications" in body["disclaimer"]
    assert client.get("/api/history").get_json()["scans"] == []


def test_model_results_are_ranked_and_returned(tmp_path, monkeypatch):
    monkeypatch.setattr(
        model_service, "predict",
        lambda _data: (model_results(), "model", []),
    )
    client = make_app(tmp_path).test_client()
    res = client.post("/api/predict", data=image_upload(),
                      content_type="multipart/form-data")
    body = res.get_json()
    confidences = [r["confidence"] for r in body["results"]]
    assert res.status_code == 200
    assert body["engine"] == "model"
    assert len(body["results"]) == 7
    assert confidences == sorted(confidences, reverse=True)
    assert abs(sum(confidences) - 1.0) < 0.01


def test_model_service_returns_loaded_classifier_scores(monkeypatch):
    monkeypatch.setattr(model_service, "_load_pipeline", lambda: object())
    monkeypatch.setattr(
        model_service,
        "_predict_with_model",
        lambda _pipe, _image: [("nv", 1.0)],
    )
    image = image_upload()["image"][0].read()
    results, mode, _warnings = model_service.predict(image)
    assert mode == "model"
    assert results[0]["code"] == "nv"
    assert results[0]["confidence"] == 1.0


def test_model_label_aliases_cover_the_configured_hugging_face_model():
    model_labels = [
        "benign_keratosis-like_lesions",
        "basal_cell_carcinoma",
        "actinic_keratoses",
        "vascular_lesions",
        "melanocytic_Nevi",
        "melanoma",
        "dermatofibroma",
    ]
    assert {
        model_service._label_code(label) for label in model_labels
    } == set(LABEL_CODES)


def test_scan_is_recorded_in_history(tmp_path, monkeypatch):
    monkeypatch.setattr(
        model_service, "predict",
        lambda _data: (model_results(), "model", []),
    )
    client = make_app(tmp_path).test_client()
    client.post("/api/predict", data=image_upload(),
                content_type="multipart/form-data")
    scans = client.get("/api/history").get_json()["scans"]
    assert len(scans) == 1
    assert scans[0]["top_name"]
    client.delete("/api/history")
    assert client.get("/api/history").get_json()["scans"] == []


def test_history_hides_legacy_demo_classifications(tmp_path):
    history = History(str(tmp_path / "history.sqlite3"))
    fake = {**describe("nv"), "confidence": 0.9}
    history.add(b"demo-image", fake, "demo")
    assert history.recent() == []


def test_gemini_requires_consent_and_does_not_create_diagnostic_history(
        tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        model_service,
        "describe_with_gemini",
        lambda _data, _mime: "The image is slightly out of focus.",
    )
    client = make_app(tmp_path).test_client()

    denied_upload = image_upload()
    denied_upload["analysis_mode"] = "gemini"
    denied = client.post(
        "/api/predict",
        data=denied_upload,
        content_type="multipart/form-data",
    )
    assert denied.status_code == 400
    assert "Consent is required" in denied.get_json()["error"]

    consented_upload = image_upload()
    consented_upload.update({
        "analysis_mode": "gemini",
        "gemini_consent": "1",
    })
    response = client.post(
        "/api/predict",
        data=consented_upload,
        content_type="multipart/form-data",
    )
    body = response.get_json()
    assert response.status_code == 200
    assert body["engine"] == "gemini"
    assert body["observations"] == "The image is slightly out of focus."
    assert body["results"] == []
    assert client.get("/api/history").get_json()["scans"] == []


def test_gemini_request_sends_image_with_server_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    image = b"private-image-data"

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({
                "candidates": [{
                    "content": {
                        "parts": [{"text": "Visible color variation."}]
                    }
                }]
            }).encode("utf-8")

    def fake_urlopen(request, timeout):
        assert timeout == 30
        assert request.get_header("X-goog-api-key") == "test-key"
        payload = json.loads(request.data)
        parts = payload["contents"][0]["parts"]
        assert parts[0]["text"].find("Do not") >= 0
        assert parts[1]["inline_data"]["mime_type"] == "image/png"
        assert base64.b64decode(
            parts[1]["inline_data"]["data"]
        ) == image
        return FakeResponse()

    monkeypatch.setattr(model_service.urllib.request, "urlopen", fake_urlopen)
    assert model_service.describe_with_gemini(image, "image/png") == (
        "Visible color variation."
    )


def test_gemini_retries_transient_service_unavailable(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    monkeypatch.setattr(model_service.time, "sleep", lambda _delay: None)
    attempts = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps({
                "candidates": [{
                    "content": {"parts": [{"text": "Visible features only."}]}
                }]
            }).encode("utf-8")

    def fake_urlopen(_request, timeout):
        attempts.append(timeout)
        if len(attempts) < 3:
            raise model_service.urllib.error.HTTPError(
                "https://example.test", 503, "Unavailable", {}, io.BytesIO()
            )
        return FakeResponse()

    monkeypatch.setattr(model_service.urllib.request, "urlopen", fake_urlopen)
    result = model_service.describe_with_gemini(b"image", "image/png")
    assert result == "Visible features only."
    assert attempts == [30, 30, 30]


def test_gemini_requires_server_key(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = make_app(tmp_path).test_client()
    upload = image_upload()
    upload.update({
        "analysis_mode": "gemini",
        "gemini_consent": "1",
    })
    response = client.post(
        "/api/predict",
        data=upload,
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    assert "not configured" in response.get_json()["error"]


def test_missing_and_disguised_uploads_are_rejected(tmp_path):
    client = make_app(tmp_path).test_client()
    assert client.post("/api/predict", data={},
                       content_type="multipart/form-data").status_code == 400

    fake = {"image": (io.BytesIO(b"this is not an image"), "evil.png")}
    res = client.post("/api/predict", data=fake,
                      content_type="multipart/form-data")
    assert res.status_code == 400

    wrong_ext = {"image": (io.BytesIO(b"MZ"), "photo.gif")}
    res = client.post("/api/predict", data=wrong_ext,
                      content_type="multipart/form-data")
    assert res.status_code == 400


def test_security_headers_present(tmp_path):
    client = make_app(tmp_path).test_client()
    page = client.get("/")
    assert page.headers["X-Content-Type-Options"] == "nosniff"
    assert page.headers["X-Frame-Options"] == "DENY"
    assert "Content-Security-Policy" in page.headers


def test_quality_warnings_field_present(tmp_path):
    client = make_app(tmp_path).test_client()
    res = client.post("/api/predict", data=image_upload(),
                      content_type="multipart/form-data")
    assert res.status_code == 200
    body = res.get_json()
    assert "quality_warnings" in body
    assert isinstance(body["quality_warnings"], list)


def test_blurry_or_dark_image_produces_warning(tmp_path):
    client = make_app(tmp_path).test_client()
    # Very small and dark image (10x10, black)
    buf = io.BytesIO()
    Image.new("RGB", (10, 10), (5, 5, 5)).save(buf, "PNG")
    buf.seek(0)
    data = {"image": (buf, "dark_small.png")}

    res = client.post("/api/predict", data=data,
                      content_type="multipart/form-data")
    assert res.status_code == 200
    warnings = res.get_json()["quality_warnings"]
    assert len(warnings) > 0
    assert any("small" in w.lower() or "dark" in w.lower() for w in warnings)


def test_abcde_count_stored_in_history(tmp_path, monkeypatch):
    monkeypatch.setattr(
        model_service, "predict",
        lambda _data: (model_results(), "model", []),
    )
    client = make_app(tmp_path).test_client()
    upload = image_upload()
    upload["abcde_count"] = "3"
    res = client.post("/api/predict", data=upload,
                      content_type="multipart/form-data")
    assert res.status_code == 200
    assert res.get_json()["abcde_count"] == 3

    scans = client.get("/api/history").get_json()["scans"]
    assert len(scans) == 1
    assert scans[0]["abcde_count"] == 3



def test_history_is_scoped_per_browser(tmp_path, monkeypatch):
    monkeypatch.setattr(
        model_service, "predict",
        lambda _data: (model_results(), "model", []),
    )
    app = make_app(tmp_path)
    alice, bob = app.test_client(), app.test_client()
    alice.post("/api/predict", data=image_upload(),
               content_type="multipart/form-data")
    assert len(alice.get("/api/history").get_json()["scans"]) == 1
    # Another browser sees nothing and cannot clear Alice's history.
    assert bob.get("/api/history").get_json()["scans"] == []
    bob.delete("/api/history")
    assert len(alice.get("/api/history").get_json()["scans"]) == 1
    alice.delete("/api/history")
    assert alice.get("/api/history").get_json()["scans"] == []


def test_developer_info_and_demo_sample_present(tmp_path):
    page = make_app(tmp_path).test_client().get("/").data
    assert b"Gazi Shaharabi Anwar Tuhin" in page
    assert b"stuhin.tech" in page
    assert b'id="btn-demo-sample"' in page


def test_oversized_dimensions_rejected(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (9000, 5000), (10, 10, 10)).save(buf, "PNG")
    buf.seek(0)
    res = make_app(tmp_path).test_client().post(
        "/api/predict", data={"image": (buf, "huge.png")},
        content_type="multipart/form-data")
    assert res.status_code == 400


def test_health_does_not_leak_model_id(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_ID", "secret-ish/model-name")
    data = make_app(tmp_path).test_client().get("/health").get_json()
    assert "model_id" not in data
    assert data["model_configured"] is True


def test_history_falls_back_when_db_path_unwritable():
    # Vercel serverless: project dir is read-only, only /tmp writable.
    # History must not crash app import (500 FUNCTION_INVOCATION_FAILED).
    history = History("/proc/dermascan/history.sqlite3")
    assert "dermascan" in str(history.db_path)
    assert history.recent(owner_hash="nobody") == []


def test_vercel_env_uses_tmp_history_and_secure_cookie(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("HISTORY_DB", raising=False)
    app = create_app({"TESTING": True})
    assert app.config["SESSION_COOKIE_SECURE"] is True
    assert app.test_client().get("/health").status_code == 200
