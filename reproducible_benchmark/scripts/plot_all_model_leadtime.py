"""Plot canonical walk-forward lead-time curves for all five tested models."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

from reproducible_benchmark.config import FIGURE_DIR, TABLE_DIR, ensure_output_dirs

MODEL_LABELS = {
    "ridge": "Ridge",
    "rf": "Random Forest",
    "hgb": "HGB",
    "gru": "GRU",
    "tcn": "TCN",
}
MODEL_COLORS = {
    "ridge": "#6A1B9A",
    "rf": "#2E7D32",
    "hgb": "#1565C0",
    "gru": "#E65100",
    "tcn": "#6D4C41",
}
TABULAR_MODELS = ("ridge", "rf", "hgb")
TEMPORAL_MODELS = ("gru", "tcn")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=FIGURE_DIR / "fig_leadtime_all_models.pdf",
        help="Output PDF path.",
    )
    return parser.parse_args()


def load_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    tabular_path = TABLE_DIR / "leadtime_main_results.csv"
    temporal_path = TABLE_DIR / "temporal_pilot_results.csv"
    tabular = pd.read_csv(tabular_path)
    temporal = pd.read_csv(temporal_path)

    tabular = tabular[
        (tabular["variant"] == "with_nass")
        & (tabular["model"].isin(TABULAR_MODELS))
    ].copy()
    temporal = temporal[
        (temporal["protocol"] == "wf")
        & (temporal["model"].isin(TEMPORAL_MODELS))
    ].copy()

    expected_tabular = len(TABULAR_MODELS) * 6
    expected_temporal = len(TEMPORAL_MODELS) * 5
    if len(tabular) != expected_tabular:
        raise ValueError(f"Expected {expected_tabular} tabular rows, found {len(tabular)}")
    if len(temporal) != expected_temporal:
        raise ValueError(f"Expected {expected_temporal} temporal rows, found {len(temporal)}")
    return tabular, temporal


def plot(tabular: pd.DataFrame, temporal: pd.DataFrame, output: Path) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )
    labels = (
        tabular[["date_order", "date_label"]]
        .drop_duplicates()
        .sort_values("date_order")
    )
    fig, axis = plt.subplots(figsize=(10, 6))

    for model in TABULAR_MODELS:
        rows = tabular[tabular["model"] == model].sort_values("date_order")
        axis.plot(
            rows["date_order"],
            rows["wf_r2"],
            marker="o",
            linewidth=2.2,
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
        )
    for model in TEMPORAL_MODELS:
        rows = temporal[temporal["model"] == model].sort_values("date_order")
        axis.plot(
            rows["date_order"],
            rows["r2"],
            marker="o",
            linewidth=2.2,
            linestyle="--",
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
        )

    axis.set_xticks(labels["date_order"])
    axis.set_xticklabels(labels["date_label"])
    axis.set_ylabel(r"Walk-forward $R^2$")
    axis.set_xlabel("Forecast issue date")
    axis.set_title("Walk-forward accuracy across five model families")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf")
    plt.close(fig)
    print(f"Wrote {output}")


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    tabular, temporal = load_results()
    plot(tabular, temporal, args.output)


if __name__ == "__main__":
    main()
