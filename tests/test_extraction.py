"""Tests for Earth Engine date windows, heat indices, and spatial support."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from data_pipeline.date_windows import calendar_year_week_ranges, month_window
from data_pipeline.extended_monthly import compute_daily_heat_values, corn_mask_year
from data_pipeline.gee_utils import modis_completed_within
from data_pipeline.scripts.apply_corrected_gee_features import apply_corrected_features


class _FakeDate:
    def __init__(self, value: str) -> None:
        self.value = value

    def millis(self) -> str:
        return f"millis:{self.value}"


class _FakeCollection:
    def __init__(self, asset: str) -> None:
        self.asset = asset
        self.filters: list[tuple[str, str, str]] = []

    def filter(self, condition):
        self.filters.append(condition)
        return self


class _FakeFilter:
    @staticmethod
    def gt(property_name: str, value: str) -> tuple[str, str, str]:
        return "gt", property_name, value

    @staticmethod
    def lte(property_name: str, value: str) -> tuple[str, str, str]:
        return "lte", property_name, value


class _FakeEE:
    Filter = _FakeFilter

    @staticmethod
    def Date(value: str) -> _FakeDate:
        return _FakeDate(value)

    @staticmethod
    def ImageCollection(asset: str) -> _FakeCollection:
        return _FakeCollection(asset)


class ExtractionRuleTests(unittest.TestCase):
    def test_month_windows_are_complete_and_end_exclusive(self) -> None:
        self.assertEqual(month_window(2024, 2), ("2024-02-01", "2024-03-01"))
        self.assertEqual(month_window(2025, 2), ("2025-02-01", "2025-03-01"))
        self.assertEqual(month_window(2025, 12), ("2025-12-01", "2026-01-01"))

        leap_days = date.fromisoformat(month_window(2024, 2)[1]) - date.fromisoformat(
            month_window(2024, 2)[0]
        )
        regular_days = date.fromisoformat(month_window(2025, 2)[1]) - date.fromisoformat(
            month_window(2025, 2)[0]
        )
        self.assertEqual(leap_days.days, 29)
        self.assertEqual(regular_days.days, 28)

    def test_week_windows_cover_every_day_once(self) -> None:
        for year, expected_days in ((2024, 366), (2025, 365)):
            with self.subTest(year=year):
                windows = calendar_year_week_ranges(year)
                self.assertEqual(len(windows), 52)
                self.assertEqual(windows[0][1], f"{year}-01-01")
                self.assertEqual(windows[-1][2], f"{year + 1}-01-01")

                total_days = 0
                previous_end = None
                lengths = []
                for _, start_text, end_text in windows:
                    start = date.fromisoformat(start_text)
                    end = date.fromisoformat(end_text)
                    if previous_end is not None:
                        self.assertEqual(start, previous_end)
                    length = (end - start).days
                    lengths.append(length)
                    total_days += length
                    previous_end = end

                self.assertEqual(lengths[:51], [7] * 51)
                self.assertEqual(lengths[-1], expected_days - 51 * 7)
                self.assertEqual(total_days, expected_days)

    def test_modis_assignment_uses_completion_date_bounds(self) -> None:
        collection = modis_completed_within(
            _FakeEE, "MODIS/example", "2025-07-01", "2025-08-01"
        )
        self.assertEqual(collection.asset, "MODIS/example")
        self.assertEqual(
            collection.filters,
            [
                ("gt", "system:time_end", "millis:2025-07-01"),
                ("lte", "system:time_end", "millis:2025-08-01"),
            ],
        )

    def test_heat_index_definitions_include_gdd_cap(self) -> None:
        self.assertEqual(compute_daily_heat_values(5, 8), (0, 0, 0))
        self.assertEqual(compute_daily_heat_values(25, 15), (10, 0, 0))
        self.assertEqual(compute_daily_heat_values(35, 5), (10, 6, 1))

    def test_cdl_mask_year_policy_is_explicit(self) -> None:
        self.assertEqual(corn_mask_year(2000), 2008)
        self.assertEqual(corn_mask_year(2008), 2008)
        self.assertEqual(corn_mask_year(2009), 2008)
        self.assertEqual(corn_mask_year(2025), 2024)

    def test_corrected_matrix_preserves_unmatched_reporting_units(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            base = pd.DataFrame(
                {
                    "FIPS": ["17001", "17998"],
                    "year": [2025, 2025],
                    "yield_bu_acre": [200.0, 180.0],
                    "precip_07": [1.0, 9.0],
                    "ndwi_07": [0.1, 0.9],
                }
            )
            wide = pd.DataFrame({"FIPS": ["17001"], "year": [2025], "precip_07": [2.0]})
            veg = pd.DataFrame({"FIPS": ["17001"], "year": [2025], "ndwi_07": [0.2]})
            base.to_csv(root / "base.csv", index=False)
            wide.to_csv(data_dir / "wide_extended_features.csv", index=False)
            veg.to_csv(data_dir / "gee_veg_indices.csv", index=False)

            summary = apply_corrected_features(
                root / "base.csv", root / "corrected.csv", data_dir
            )
            result = pd.read_csv(root / "corrected.csv", dtype={"FIPS": str})

            self.assertEqual(result.columns.tolist(), base.columns.tolist())
            self.assertEqual(result.loc[0, "precip_07"], 2.0)
            self.assertEqual(result.loc[0, "ndwi_07"], 0.2)
            self.assertEqual(result.loc[1, "precip_07"], 9.0)
            self.assertEqual(result.loc[1, "ndwi_07"], 0.9)
            self.assertEqual(summary["unmatched_rows_preserved"], 1)


if __name__ == "__main__":
    unittest.main()
