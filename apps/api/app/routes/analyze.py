from __future__ import annotations

import json

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from apps.api.app.services.analyzer import get_analysis_service
from apps.api.app.services.recommender import get_recommendation_service
from apps.api.app.schemas.recommend import AnalyzeAndRecommendResponse
from ml.inference.predictor import ModelNotReadyError

router = APIRouter(tags=["analysis"])


@router.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    questionnaire_json: str | None = Form(default=None),
    capture_view: str | None = Form(default=None),
):
    try:
        image_bytes = await image.read()
        response = get_analysis_service().analyze_image(image_bytes)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if questionnaire_json:
        try:
            _ = json.loads(questionnaire_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="questionnaire_json must be valid JSON.") from exc
    if capture_view:
        response.analytics["capture_view"] = capture_view
    return response


@router.post("/analyze-and-recommend", response_model=AnalyzeAndRecommendResponse)
async def analyze_and_recommend(
    image: UploadFile = File(...),
    questionnaire_json: str | None = Form(default=None),
    capture_view: str | None = Form(default=None),
):
    try:
        image_bytes = await image.read()
        analysis = get_analysis_service().analyze_image(image_bytes)
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if questionnaire_json:
        try:
            _ = json.loads(questionnaire_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="questionnaire_json must be valid JSON.") from exc
    if capture_view:
        analysis.analytics["capture_view"] = capture_view
    recommendation = get_recommendation_service().recommend(
        profile=analysis.profile.model_dump(),
    )
    return AnalyzeAndRecommendResponse(analysis=analysis, recommendation=recommendation)
