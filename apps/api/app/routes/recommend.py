from __future__ import annotations

from fastapi import APIRouter

from apps.api.app.schemas.recommend import RecommendationRequest, RecommendationResponse
from apps.api.app.services.recommender import get_recommendation_service

router = APIRouter(tags=["recommendations"])


@router.post("/recommend", response_model=RecommendationResponse)
def recommend(request: RecommendationRequest) -> RecommendationResponse:
    return get_recommendation_service().recommend(
        profile=request.profile.model_dump(),
        questionnaire=request.questionnaire,
        top_k=request.top_k,
        max_price=request.max_price,
    )
