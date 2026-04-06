from __future__ import annotations

from fastapi import APIRouter

from apps.api.app.services.analyzer import get_analysis_service
from apps.api.app.services.recommender import get_recommendation_service

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, object]:
    analysis_service = get_analysis_service()
    recommendation_service = get_recommendation_service()
    return {
        "status": "ok",
        "model_ready": analysis_service.predictor.available,
        "catalog_loaded": bool(recommendation_service.catalog),
    }


@router.get("/model-info")
def model_info() -> dict[str, object]:
    return get_analysis_service().model_info()
