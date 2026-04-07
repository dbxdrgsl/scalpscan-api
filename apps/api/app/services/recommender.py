from __future__ import annotations

from functools import lru_cache
from typing import Any

from apps.api.app.config import get_settings
from apps.api.app.safety.policy import build_routine_guidance, build_warnings
from apps.api.app.schemas.common import ProductRecommendation
from apps.api.app.schemas.recommend import RecommendationResponse
from catalog.loaders.notino import load_notino_catalog
from catalog.ranking.ranker import ProductRanker


class RecommendationService:
    def __init__(self) -> None:
        settings = get_settings()
        self.catalog_path = settings.catalog_path
        self.default_top_k = settings.default_top_k_products
        self.catalog = load_notino_catalog(self.catalog_path) if self.catalog_path.exists() else []
        self.ranker = ProductRanker(self.catalog)

    def recommend(
        self,
        profile: dict[str, int],
        questionnaire: dict[str, Any] | None = None,
        top_k: int | None = None,
        max_price: float | None = None,
    ) -> RecommendationResponse:
        chosen_top_k = top_k or self.default_top_k
        ranked = self.ranker.rank(profile=profile, top_k=chosen_top_k, max_price=max_price)
        recommendations = [
            ProductRecommendation(
                brand=item.product.brand,
                product_name=item.product.product_name,
                full_title=item.product.full_title,
                score=item.score,
                reasons=item.reasons,
                current_price=item.product.current_price,
                currency=item.product.currency,
                availability=item.product.availability,
                product_url=item.product.product_url,
                image_url=item.product.image_url,
            )
            for item in ranked
        ]
        return RecommendationResponse(
            catalog_version=self.catalog_path.name,
            recommendations=recommendations,
            routine_guidance=build_routine_guidance(profile),
            warnings=build_warnings(profile),
        )


@lru_cache(maxsize=1)
def get_recommendation_service() -> RecommendationService:
    return RecommendationService()
