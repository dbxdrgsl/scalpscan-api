from __future__ import annotations

import unittest

from apps.api.app.safety.policy import build_warnings


class SafetyPolicyTests(unittest.TestCase):
    def test_severe_profile_triggers_escalation(self) -> None:
        warnings = build_warnings(
            {
                "micro_flaking": 0,
                "excess_sebum": 1,
                "interfollicular_erythema": 3,
                "follicular_pustules": 2,
                "dandruff": 1,
                "hair_loss": 3,
            }
        )
        codes = {warning.code for warning in warnings}
        self.assertIn("severe_redness", codes)
        self.assertIn("pustule_escalation", codes)
        self.assertIn("severe_hair_loss", codes)


if __name__ == "__main__":
    unittest.main()
