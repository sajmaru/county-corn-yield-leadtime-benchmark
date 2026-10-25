"""Canonical row-level out-of-fold prediction records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import TARGET

IDENTITY_COLUMNS = ("FIPS", "year", "state_fips")


def prediction_rows(
    test: pd.DataFrame,
    predicted: Sequence[float],
    *,
    protocol: str,
    fold: str | int,
    model: str,
    target: str = TARGET,
    metadata: Mapping[str, object] | None = None,
) -> list[dict[str, object]]:
    """Return canonical OOF records in the exact order of ``test``.

    The function rejects duplicate row identities and non-finite predictions so
    corrupt caches fail loudly rather than becoming suspiciously attractive
    figures six months later.
    """
    required = {"FIPS", "year", target}
    missing = required - set(test.columns)
    if missing:
        raise ValueError(f"Cannot record predictions; missing columns: {sorted(missing)}")
    if test.duplicated(["FIPS", "year"]).any():
        raise ValueError("OOF records require unique FIPS-year test rows")

    values = np.asarray(predicted, dtype=float)
    if len(values) != len(test):
        raise ValueError("Prediction length does not match test rows")
    if not np.isfinite(values).all():
        raise ValueError("Predictions must all be finite")

    extra = dict(metadata or {})
    reserved = {
        "FIPS",
        "year",
        "state_fips",
        "target",
        "observed",
        "predicted",
        "residual",
        "absolute_error",
        "protocol",
        "fold",
        "model",
    }
    overlap = reserved & set(extra)
    if overlap:
        raise ValueError(f"Metadata cannot replace canonical fields: {sorted(overlap)}")
    rows: list[dict[str, object]] = []
    for position, (_, row) in enumerate(test.iterrows()):
        observed = float(row[target])
        predicted_value = float(values[position])
        item: dict[str, object] = {
            "FIPS": str(row["FIPS"]).zfill(5),
            "year": int(row["year"]),
            "state_fips": str(row.get("state_fips", str(row["FIPS"])[:2])).zfill(2),
            "target": target,
            "observed": observed,
            "predicted": predicted_value,
            "residual": predicted_value - observed,
            "absolute_error": abs(predicted_value - observed),
            "protocol": protocol,
            "fold": str(fold),
            "model": model,
        }
        item.update(extra)
        rows.append(item)
    return rows


def validate_oof_frame(data: pd.DataFrame) -> None:
    """Validate required fields and uniqueness within an experiment slice."""
    required = {
        "FIPS",
        "year",
        "observed",
        "predicted",
        "protocol",
        "fold",
        "model",
        "experiment",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"OOF frame is missing columns: {sorted(missing)}")
    if data[list(required)].isna().any().any():
        raise ValueError("OOF frame contains missing required values")

    identity = [
        column
        for column in (
            "experiment",
            "date_order",
            "variant",
            "feature_cap",
            "model",
            "protocol",
            "FIPS",
            "year",
        )
        if column in data.columns
    ]
    if data.duplicated(identity).any():
        raise ValueError(f"Duplicate OOF identities for columns {identity}")
    if not np.isfinite(data["predicted"].to_numpy(dtype=float)).all():
        raise ValueError("OOF frame contains non-finite predictions")

    fips = data["FIPS"].astype(str).str.zfill(5)
    state = data["state_fips"].astype(str).str.zfill(2)
    if not state.eq(fips.str[:2]).all():
        raise ValueError("OOF state_fips does not match the FIPS prefix")

    fold = data["fold"].astype(str).str.removesuffix(".0")
    year = data["year"].astype(int).astype(str)
    temporal = data["protocol"].isin(["loyo", "wf"])
    if not fold[temporal].eq(year[temporal]).all():
        raise ValueError("LOYO/WF fold does not match the test year")
    spatial = data["protocol"].eq("loso")
    if not fold[spatial].str.zfill(2).eq(state[spatial]).all():
        raise ValueError("LOSO fold does not match the held-out state")
