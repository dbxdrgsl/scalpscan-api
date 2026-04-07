from __future__ import annotations

from fastapi.testclient import TestClient

from apps.api.app.main import app


def test_analyze_rejects_capture_view_mismatch():
    client = TestClient(app)

    response = client.post(
        "/v1/analyze",
        files=[
            ("image", ("one.jpg", b"image-one", "image/jpeg")),
            ("image", ("two.jpg", b"image-two", "image/jpeg")),
        ],
        data={"capture_view": "TH"},
    )

    assert response.status_code == 400
    assert "provided once per uploaded image" in response.json()["detail"]
