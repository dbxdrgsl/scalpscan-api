from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from apps.api.app.schemas.clinical import ClinicalAnalysisResponse
from apps.api.app.services.clinical_analyzer import ClinicalImageInput, get_clinical_analysis_service
from ml.inference.predictor import ModelNotReadyError

router = APIRouter(tags=["clinical"])


def _parse_json_object(name: str, raw_value: str | None) -> dict[str, Any] | None:
    if not raw_value:
        return None
    try:
        payload = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"{name} must be valid JSON.") from exc
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail=f"{name} must be a JSON object.")
    return payload


def _parse_image_descriptors(raw_value: str | None, image_count: int) -> list[dict[str, Any]]:
    if not raw_value:
        return [{"modality": "macro"} for _ in range(image_count)]
    try:
        payload = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="image_descriptors_json must be valid JSON.") from exc
    if not isinstance(payload, list):
        raise HTTPException(status_code=400, detail="image_descriptors_json must be a JSON array.")
    if len(payload) != image_count:
        raise HTTPException(status_code=400, detail="image_descriptors_json must align with the number of uploaded images.")
    descriptors: list[dict[str, Any]] = []
    for item in payload:
        if item is None:
            descriptors.append({"modality": "macro"})
            continue
        if not isinstance(item, dict):
            raise HTTPException(status_code=400, detail="Each image descriptor must be a JSON object or null.")
        descriptors.append({"modality": "macro", **item})
    return descriptors


@router.get("/model-info")
def clinical_model_info() -> dict[str, object]:
    return get_clinical_analysis_service().model_info()


@router.post("/analyze", response_model=ClinicalAnalysisResponse)
async def analyze(
    images: list[UploadFile] = File(...),
    image_descriptors_json: str | None = Form(default=None),
    patient_context_json: str | None = Form(default=None),
    symptoms_json: str | None = Form(default=None),
    longitudinal_json: str | None = Form(default=None),
):
    descriptors = _parse_image_descriptors(image_descriptors_json, len(images))
    patient_context = _parse_json_object("patient_context_json", patient_context_json)
    symptoms = _parse_json_object("symptoms_json", symptoms_json)
    longitudinal = _parse_json_object("longitudinal_json", longitudinal_json)

    payloads: list[ClinicalImageInput] = []
    for index, upload in enumerate(images):
        payloads.append(
            ClinicalImageInput(
                image_bytes=await upload.read(),
                file_name=upload.filename or f"image_{index}.jpg",
                descriptor=descriptors[index],
            )
        )

    try:
        return get_clinical_analysis_service().analyze_images(
            payloads,
            patient_context=patient_context,
            symptoms=symptoms,
            longitudinal=longitudinal,
        )
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
