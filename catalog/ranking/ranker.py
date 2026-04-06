from __future__ import annotations

from dataclasses import dataclass

from catalog.schemas.product import CatalogProduct


CONCERN_TAGS = {
    "micro_flaking": {"dandruff", "dryness", "mătreață", "scalp uscat"},
    "excess_sebum": {"oily_scalp", "scalp gras", "deep_cleansing"},
    "interfollicular_erythema": {"sensitive_scalp", "scalp sensibil", "scalp pruriginos"},
    "follicular_pustules": {"sensitive_scalp", "scalp sensibil", "scalp pruriginos"},
    "dandruff": {"dandruff", "mătreață"},
    "hair_loss": {"hair_loss"},
}

INGREDIENT_HINTS = {
    "interfollicular_erythema": {"ginger", "ghimbir", "oak", "stejar"},
    "hair_loss": {"ginger", "ghimbir", "caffeine", "cafeină"},
}


@dataclass
class RankedRecommendation:
    product: CatalogProduct
    score: float
    reasons: list[str]


class ProductRanker:
    def __init__(self, products: list[CatalogProduct]) -> None:
        self.products = products

    def _score_product(
        self,
        product: CatalogProduct,
        profile: dict[str, int],
        max_price: float | None = None,
    ) -> RankedRecommendation:
        score = 0.0
        reasons: list[str] = []

        product_tags = {item.lower() for item in product.concerns + product.scalp_types}
        ingredient_text = " ".join(product.active_ingredients).lower()

        for target_name, severity in profile.items():
            if severity <= 0:
                continue
            desired_tags = CONCERN_TAGS.get(target_name, set())
            matched = desired_tags & product_tags
            if matched:
                score += float(severity) * 3.0
                reasons.append(f"Matches {target_name.replace('_', ' ')} concern tags.")
            ingredient_hints = INGREDIENT_HINTS.get(target_name, set())
            if any(hint in ingredient_text for hint in ingredient_hints):
                score += float(severity) * 0.5
                reasons.append(f"Contains ingredients relevant to {target_name.replace('_', ' ')}.")

        if max_price is not None and product.current_price is not None and product.current_price > max_price:
            score -= 2.0
            reasons.append("Above the requested price cap.")

        if product.availability and "stoc" in product.availability.lower():
            score += 0.25
        elif product.availability:
            score -= 0.5

        if not reasons:
            reasons.append("General scalp-care match based on catalog metadata.")

        return RankedRecommendation(product=product, score=score, reasons=reasons)

    def rank(
        self,
        profile: dict[str, int],
        top_k: int = 5,
        max_price: float | None = None,
    ) -> list[RankedRecommendation]:
        ranked = [self._score_product(product, profile, max_price=max_price) for product in self.products]
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]
