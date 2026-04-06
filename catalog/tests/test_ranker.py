from __future__ import annotations

import unittest

from catalog.ranking.ranker import ProductRanker
from catalog.schemas.product import CatalogProduct


class ProductRankerTests(unittest.TestCase):
    def test_ranker_prefers_matching_oily_dandruff_product(self) -> None:
        products = [
            CatalogProduct(
                brand="Brand A",
                product_name="Oil Control Shampoo",
                full_title="Brand A Oil Control Shampoo",
                retailer="demo",
                market="ro",
                language="ro",
                scalp_types=["scalp gras"],
                concerns=["dandruff", "oily_scalp"],
                active_ingredients=["ghimbir"],
            ),
            CatalogProduct(
                brand="Brand B",
                product_name="Dry Hair Shampoo",
                full_title="Brand B Dry Hair Shampoo",
                retailer="demo",
                market="ro",
                language="ro",
                scalp_types=["scalp uscat"],
                concerns=["dryness"],
            ),
        ]
        ranker = ProductRanker(products)
        ranked = ranker.rank({"micro_flaking": 1, "excess_sebum": 3, "interfollicular_erythema": 0, "follicular_pustules": 0, "dandruff": 2, "hair_loss": 0}, top_k=2)
        self.assertEqual(ranked[0].product.brand, "Brand A")


if __name__ == "__main__":
    unittest.main()
