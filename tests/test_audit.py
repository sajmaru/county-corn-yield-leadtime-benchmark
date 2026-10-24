"""Tests for output-level leakage and availability audits."""

from __future__ import annotations

import unittest

import pandas as pd

from reproducible_benchmark.scripts.audit_no_leakage import assert_leadtime_rules


class LeakageAuditTests(unittest.TestCase):
    def test_selected_weekly_weather_is_rejected(self) -> None:
        selection = pd.DataFrame(
            {
                "selected": [True],
                "variant": ["with_nass"],
                "feature": ["tmax_w01"],
                "date_order": [1],
                "date_label": ["Jun 1"],
            }
        )
        with self.assertRaisesRegex(AssertionError, "Weekly weather feature selected"):
            assert_leadtime_rules(selection)


if __name__ == "__main__":
    unittest.main()
