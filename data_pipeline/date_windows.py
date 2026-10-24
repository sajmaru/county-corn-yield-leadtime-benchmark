"""Inclusive-start, exclusive-end windows for Earth Engine extraction."""

from __future__ import annotations

from datetime import date, timedelta


def month_window(year: int, month: int) -> tuple[str, str]:
    """Return the full calendar month as Earth Engine ``[start, end)`` dates."""
    start = date(year, month, 1)
    end = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    return start.isoformat(), end.isoformat()


def calendar_year_week_ranges(year: int) -> list[tuple[int, str, str]]:
    """Return 52 contiguous ``[start, end)`` windows covering the entire year.

    Weeks 1--51 contain seven days. Week 52 contains the remaining eight days,
    or nine in leap years, preserving the released 52-column feature contract.
    """
    year_start = date(year, 1, 1)
    next_year = date(year + 1, 1, 1)
    windows = []
    for week in range(1, 53):
        start = year_start + timedelta(days=(week - 1) * 7)
        end = next_year if week == 52 else start + timedelta(days=7)
        windows.append((week, start.isoformat(), end.isoformat()))
    return windows
