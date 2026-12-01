"""End-to-end tests through the Flask test client.

They run in demo-engine mode (no ML stack needed) - which is the
point of the demo engine: the whole product is testable anywhere.
Run:  python -m pytest tests/ -q
"""

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from app import create_app


def make_app(tmp_path):
    return create_app({"TESTING": True,
                       "HISTORY_DB": str(tmp_path / "h.sqlite3")})


def image_upload(colour=(120, 60, 50), fmt="PNG", name="lesion.png"):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), colour).save(buf, fmt)
    buf.seek(0)
    return {"image": (buf, name)}


def test_home_page_loads(tmp_path):
    client = make_app(tmp_path).test_client()
    page = client.get("/")
    assert page.status_code == 200
    assert b"DermaScan" in page.data
    assert b"Preliminary screening only" in page.data


def test_health_reports_demo_engine(tmp_path):
    client = make_app(tmp_path).test_client()
    data = client.get("/health").get_json()
    assert data["status"] == "ok"
    assert data["engine"] == "demo"


def test_predict_returns_seven_ranked_results(tmp_path):
    client = make_app(tmp_path).test_client()
    res = client.post("/api/predict", data=image_upload(),
                      content_type="multipart/form-data")
    assert res.status_code == 200
    body = res.get_json()
    results = body["results"]
    assert len(results) == 7
    confidences = [r["confidence"] for r in results]
    assert confidences == sorted(confidences, reverse=True)
    assert abs(sum(confidences) - 1.0) < 0.01
    assert body["engine"] == "demo"
    assert "not a diagnosis" in body["disclaimer"]


def test_same_image_same_answer(tmp_path):
    client = make_app(tmp_path).test_client()
    first = client.post("/api/predict", data=image_upload(),
                        content_type="multipart/form-data").get_json()
    second = client.post("/api/predict", data=image_upload(),
                         content_type="multipart/form-data").get_json()
    assert first["results"][0]["code"] == second["results"][0]["code"]


def test_scan_is_recorded_in_history(tmp_path):
    client = make_app(tmp_path).test_client()
    client.post("/api/predict", data=image_upload(),
                content_type="multipart/form-data")
    scans = client.get("/api/history").get_json()["scans"]
    assert len(scans) == 1
    assert scans[0]["top_name"]
    client.delete("/api/history")
    assert client.get("/api/history").get_json()["scans"] == []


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


def test_abcde_count_stored_in_history(tmp_path):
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

