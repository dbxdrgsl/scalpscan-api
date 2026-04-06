from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CatalogProduct:
    brand: str
    product_name: str
    full_title: str
    retailer: str
    market: str
    language: str
    scalp_types: list[str] = field(default_factory=list)
    concerns: list[str] = field(default_factory=list)
    effects: list[str] = field(default_factory=list)
    active_ingredients: list[str] = field(default_factory=list)
    current_price: float | None = None
    currency: str | None = None
    availability: str | None = None
    product_url: str | None = None
    image_url: str | None = None
    text_for_embedding: str | None = None
