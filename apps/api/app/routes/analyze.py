from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from apps.api.app.schemas.analyze import AnalysisResponse
from apps.api.app.schemas.recommend import AnalyzeAndRecommendResponse
from apps.api.app.services.analyzer import ImageInput, get_analysis_service
from apps.api.app.services.recommender import get_recommendation_service
from ml.inference.predictor import ModelNotReadyError

router = APIRouter(tags=["analysis"])


def _parse_questionnaire_json(questionnaire_json: str | None) -> dict[str, Any] | None:
    if not questionnaire_json:
        return None
    try:
        payload = json.loads(questionnaire_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="questionnaire_json must be valid JSON.") from exc
    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="questionnaire_json must be a JSON object.")
    return payload


def _collect_uploads(image: list[UploadFile] | None, images: list[UploadFile] | None) -> list[UploadFile]:
    uploads = [*(image or []), *(images or [])]
    if not uploads:
        raise HTTPException(status_code=400, detail="At least one image is required.")
    return uploads


def _parse_capture_views(
    capture_view: list[str] | None,
    capture_views_json: str | None,
    image_count: int,
) -> list[str | None]:
    if capture_views_json:
        try:
            payload = json.loads(capture_views_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="capture_views_json must be valid JSON.") from exc
        if not isinstance(payload, list):
            raise HTTPException(status_code=400, detail="capture_views_json must be a JSON array.")
        if len(payload) != image_count:
            raise HTTPException(status_code=400, detail="capture_views_json must match the number of uploaded images.")
        normalized: list[str | None] = []
        for item in payload:
            if item is None:
                normalized.append(None)
            elif isinstance(item, str):
                normalized.append(item)
            else:
                raise HTTPException(status_code=400, detail="capture_views_json entries must be strings or null.")
        return normalized

    if not capture_view:
        return [None] * image_count
    if len(capture_view) != image_count:
        raise HTTPException(
            status_code=400,
            detail="capture_view must be provided once per uploaded image or use capture_views_json.",
        )
    return capture_view


async def _read_payloads(uploads: list[UploadFile], capture_views: list[str | None]) -> list[ImageInput]:
    payloads: list[ImageInput] = []
    for index, upload in enumerate(uploads):
        payloads.append(
            ImageInput(
                image_bytes=await upload.read(),
                file_name=upload.filename or f"image_{index}.jpg",
                capture_view=capture_views[index],
            )
        )
    return payloads


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze(
    image: list[UploadFile] | None = File(default=None),
    images: list[UploadFile] | None = File(default=None),
    questionnaire_json: str | None = Form(default=None),
    capture_view: list[str] | None = Form(default=None),
    capture_views_json: str | None = Form(default=None),
):
    uploads = _collect_uploads(image=image, images=images)
    questionnaire = _parse_questionnaire_json(questionnaire_json)
    capture_views = _parse_capture_views(capture_view, capture_views_json, len(uploads))
    payloads = await _read_payloads(uploads, capture_views)

    try:
        response = get_analysis_service().analyze_images(payloads)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if questionnaire is not None:
        response.analytics["questionnaire_provided"] = True
    return response


@router.post("/analyze-and-recommend", response_model=AnalyzeAndRecommendResponse)
async def analyze_and_recommend(
    image: list[UploadFile] | None = File(default=None),
    images: list[UploadFile] | None = File(default=None),
    questionnaire_json: str | None = Form(default=None),
    capture_view: list[str] | None = Form(default=None),
    capture_views_json: str | None = Form(default=None),
):
    uploads = _collect_uploads(image=image, images=images)
    questionnaire = _parse_questionnaire_json(questionnaire_json)
    capture_views = _parse_capture_views(capture_view, capture_views_json, len(uploads))
    payloads = await _read_payloads(uploads, capture_views)

    try:
        analysis = get_analysis_service().analyze_images(payloads)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if questionnaire is not None:
        analysis.analytics["questionnaire_provided"] = True

    recommendation = get_recommendation_service().recommend(
        profile=analysis.profile.model_dump(),
        questionnaire=questionnaire,
    )
    return AnalyzeAndRecommendResponse(analysis=analysis, recommendation=recommendation)
