from __future__ import annotations

import json
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from apps.api.app.main import app


def _make_image_bytes(color: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (128, 128), color=color)
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def test_analyze_supports_existing_single_image_field():
    client = TestClient(app)
    response = client.post(
        "/v1/analyze",
        files={
            "image": ("single.jpg", _make_image_bytes((220, 180, 140)), "image/jpeg"),
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["analytics"]["image_count"] == 1
    assert payload["analytics"]["fusion_method"] == "single_image"
    assert len(payload["per_view"]) == 1
    assert payload["per_view"][0]["file_name"] == "single.jpg"


def test_analyze_and_recommend_supports_multiple_images():
    client = TestClient(app)
    response = client.post(
        "/v1/analyze-and-recommend",
        files=[
            ("images", ("top.jpg", _make_image_bytes((255, 220, 220)), "image/jpeg")),
            ("images", ("back.jpg", _make_image_bytes((220, 220, 255)), "image/jpeg")),
        ],
        data={
            "capture_views_json": json.dumps(["TH", "BH"]),
            "questionnaire_json": json.dumps({"age_band": "30s", "gender": "female"}),
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["analysis"]["analytics"]["image_count"] == 2
    assert payload["analysis"]["analytics"]["fusion_method"] == "confidence_aware_multi_view_v1"
    assert payload["analysis"]["analytics"]["questionnaire_provided"] is True
    assert len(payload["analysis"]["per_view"]) == 2
    assert payload["analysis"]["per_view"][0]["capture_view"] == "TH"
    assert payload["analysis"]["per_view"][1]["capture_view"] == "BH"
    assert payload["recommendation"]["recommendations"]
