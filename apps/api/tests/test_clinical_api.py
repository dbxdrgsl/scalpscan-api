from __future__ import annotations

import json
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from apps.api.app.main import app


def _make_image_bytes(color: tuple[int, int, int], noisy: bool = False) -> bytes:
    image = Image.new("RGB", (160, 160), color=color)
    if noisy:
        pixels = image.load()
        for x in range(0, 160, 8):
            for y in range(0, 160, 8):
                pixels[x, y] = (255 - color[0], 255 - color[1], 255 - color[2])
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def test_clinical_analyze_supports_images_only():
    client = TestClient(app)
    response = client.post(
        "/v2/clinical/analyze",
        files=[("images", ("scan.jpg", _make_image_bytes((190, 150, 120), noisy=True), "image/jpeg"))],
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["version"] == "v2"
    assert payload["trace"]["artifact_mode"] in {"consumer_fallback", "clinical_artifact"}
    assert payload["quality"]["per_image"][0]["file_name"] == "scan.jpg"
    assert "recommendations" not in payload


def test_clinical_model_info_endpoint_is_available():
    client = TestClient(app)
    response = client.get("/v2/clinical/model-info")

    assert response.status_code == 200
    payload = response.json()
    assert payload["artifact_mode"] in {"consumer_fallback", "clinical_artifact", "unavailable"}


def test_clinical_analyze_supports_context_and_longitudinal():
    client = TestClient(app)
    response = client.post(
        "/v2/clinical/analyze",
        files=[
            ("images", ("top.jpg", _make_image_bytes((210, 180, 160), noisy=True), "image/jpeg")),
            ("images", ("scope.jpg", _make_image_bytes((120, 160, 210), noisy=True), "image/jpeg")),
        ],
        data={
            "image_descriptors_json": json.dumps(
                [
                    {"capture_view": "TH", "modality": "macro", "body_site": "scalp"},
                    {"capture_view": "TH", "modality": "trichoscopy", "body_site": "scalp"},
                ]
            ),
            "patient_context_json": json.dumps(
                {
                    "age_band": "40s",
                    "sex_at_birth": "female",
                    "known_conditions": ["sensitive scalp"],
                    "current_products": ["shampoo"],
                }
            ),
            "symptoms_json": json.dumps({"itch": 4, "shedding_change": "increase"}),
            "longitudinal_json": json.dumps(
                {
                    "prior_scores": [{"hair_loss": 2, "dandruff": 1}],
                    "recent_treatment_changes": ["switched shampoo"],
                }
            ),
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert "metadata" in payload["trace"]["modalities_used"]
    assert "longitudinal" in payload["trace"]["modalities_used"]
    assert payload["review_recommendation"]["level"] in {
        "routine_followup",
        "clinician_review",
        "priority_review",
    }
    assert payload["clinical_findings"]


def test_clinical_analyze_rejects_descriptor_mismatch():
    client = TestClient(app)
    response = client.post(
        "/v2/clinical/analyze",
        files=[
            ("images", ("one.jpg", _make_image_bytes((20, 20, 20)), "image/jpeg")),
            ("images", ("two.jpg", _make_image_bytes((40, 40, 40)), "image/jpeg")),
        ],
        data={"image_descriptors_json": json.dumps([{"modality": "macro"}])},
    )

    assert response.status_code == 400
    assert "align with the number of uploaded images" in response.json()["detail"]


def test_clinical_analyze_flags_low_quality_inputs():
    client = TestClient(app)
    response = client.post(
        "/v2/clinical/analyze",
        files=[("images", ("dark.jpg", _make_image_bytes((0, 0, 0)), "image/jpeg"))],
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["quality"]["low_quality"] is True
    assert any(item["code"] == "low_image_quality" for item in payload["red_flags"])


def test_clinical_response_language_stays_non_diagnostic():
    client = TestClient(app)
    response = client.post(
        "/v2/clinical/analyze",
        files=[("images", ("safe.jpg", _make_image_bytes((180, 160, 140), noisy=True), "image/jpeg"))],
    )

    assert response.status_code == 200
    payload = response.json()
    combined_text = " ".join(
        [
            payload["quality"]["summary"],
            payload["review_recommendation"]["summary"],
            *[finding["summary"] for finding in payload["clinical_findings"]],
            *[flag["message"] for flag in payload["red_flags"]],
        ]
    ).lower()
    assert "diagnosis" not in combined_text
    assert "prescription" not in combined_text
