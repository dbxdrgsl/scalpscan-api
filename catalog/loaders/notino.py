from __future__ import annotations

import json
from pathlib import Path

from catalog.schemas.product import CatalogProduct


def load_notino_catalog(path: Path) -> list[CatalogProduct]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    records = payload.get("records", [])
    products: list[CatalogProduct] = []

    for record in records:
        identity = record.get("identity", {})
        taxonomy = record.get("taxonomy", {})
        composition = record.get("composition", {})
        pricing = record.get("pricing", {})
        source = record.get("source", {})
        media = record.get("media", {})

        products.append(
            CatalogProduct(
                brand=identity.get("brand", ""),
                product_name=identity.get("productName", ""),
                full_title=identity.get("fullTitle", ""),
                retailer=record.get("retailer", ""),
                market=record.get("market", ""),
                language=record.get("language", ""),
                scalp_types=taxonomy.get("scalpTypes") or [],
                concerns=taxonomy.get("concerns") or [],
                effects=taxonomy.get("effects") or [],
                active_ingredients=composition.get("activeIngredients") or [],
                current_price=pricing.get("current"),
                currency=pricing.get("currency"),
                availability=pricing.get("availability"),
                product_url=source.get("productUrl"),
                image_url=media.get("primaryImageUrl"),
                text_for_embedding=record.get("textForEmbedding"),
            )
        )
    return products
