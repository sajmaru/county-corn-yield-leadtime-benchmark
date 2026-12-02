"""Appendix material for the V3 revision (plan Section 15.7 step 4). Derived from finished runs; no new fitting.

Writes to ``outputs/tables`` and ``outputs/figures``:

* ``v3_hyperparameter_summary.csv``: chosen depth / rounds / epochs, boundary hits, how often trial 0 (V2) won;
* ``v3_saturation.csv`` + ``fig_v3_saturation``: best inner RMSE vs number of random configurations;
* ``fig_v3_learning_curves``: inner-validation curves of the winning configurations (R3-Q2b/Q3c);
* ``v3_screening_table.csv``: pooled R2 with tuned depth vs paper depth (k=81) vs no screening (R3-Q1/Q7a);
* ``v3_hgb_cap_sensitivity.csv``: HGB with the 5,000- vs 10,000-round cap (plan 15.10);
* ``v3_fold_level_distribution.csv``: per-fold R2 spread for tuned depth vs k=81 (where the Ridge/SCAD instability sits).

HGB comes from the cap-10,000 rerun; the other tabular models from the first run.

    python -m reproducible_benchmark.scripts.make_v3_appendix
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from reproducible_benchmark.config import TABLE_DIR  # noqa: E402

FIG_DIR = TABLE_DIR.parent / "figures"
TABULAR = TABLE_DIR / "tabular_tuned" / "final"
HGB_RERUN = TABLE_DIR / "tabular_tuned" / "hgb_cap10k"
NEURAL = TABLE_DIR / "neural_tuned" / "final"
CURVE_CELL = "End of season"  # one representative date for the curve figure
N_PERMUTATIONS = 500


def tabular_csv(name: str, **kwargs) -> pd.DataFrame:
    """First-run tabular output, with the HGB rows taken from the cap-10,000 rerun."""
    first, rerun = (pd.read_csv(d / f"tabular_tuned_{name}.csv", **kwargs) for d in (TABULAR, HGB_RERUN))
    return pd.concat([first[first["model"] != "hgb"], rerun[rerun["model"] == "hgb"]], ignore_index=True)


def load_neural_folds() -> list[dict]:
    folds = []
    for path in sorted((NEURAL / "folds").glob("*.pkl")):
        with open(path, "rb") as handle:
            r = pickle.load(handle)
        folds.append({"task": r["task"], "trials": r["trials"], "finalists": r["finalists"],
                      "epochs": r["epochs"], "config_trial": r["config_trial"]})
    return folds


def hyperparameter_summary(neural_tuning: pd.DataFrame) -> pd.DataFrame:
    tab = tabular_csv("tuning")
    tab = tab[tab["pipeline"] == "tuned"].assign(
        paper_depth=lambda d: np.minimum(81, d["pool_size"]), boundary_hit=lambda d: d["boundary"] != "none")
    rows = []
    for model, g in tab.groupby("model"):
        rows.append({"model": model, "n_folds": len(g), "share_depth_all": g["k_is_all"].mean(),
                     "share_depth_81": (g["k"] == g["paper_depth"]).mean(), "median_depth": g["k"].median(),
                     # boundaries exist for the grid models only; random-search models have none to hit
                     "share_boundary_hit": g["boundary_hit"].mean() if model in ("ridge", "l0", "scad") else np.nan,
                     "boundary_detail": g.loc[g["boundary_hit"], "boundary"].value_counts().to_dict() or "",
                     "median_rounds_or_epochs": g["rounds"].median() if model == "hgb" else np.nan,
                     "share_cap_hit": g["hit_max_rounds"].mean() if model == "hgb" else np.nan,
                     "share_trial0_wins": (g["trial"] == 0).mean() if model in ("hgb", "rf") else np.nan})
    for model, g in neural_tuning.groupby("model"):
        rows.append({"model": model, "n_folds": len(g), "median_rounds_or_epochs": g["epochs"].median(),
                     "share_cap_hit": g["hit_max_epochs"].mean(), "share_trial0_wins": (g["config_trial"] == 0).mean(),
                     "share_epochs_le_5": (g["epochs"] <= 5).mean()})
    return pd.DataFrame(rows)


def expected_best(scores: np.ndarray, rng) -> np.ndarray:
    """Mean over random orderings of the best-so-far score after n configurations."""
    orders = np.argsort(rng.random((N_PERMUTATIONS, len(scores))), axis=1)
    return np.minimum.accumulate(scores[orders], axis=1).mean(axis=0)


def saturation(neural: list[dict]) -> pd.DataFrame:
    trials = tabular_csv("trials", usecols=["model", "experiment", "date_label", "protocol",
                                                                        "fold", "trial", "score_rmse"])
    groups = [(m, g["score_rmse"].to_numpy()) for (m, *_), g in
              trials.groupby(["model", "experiment", "date_label", "protocol", "fold"])]
    groups += [(f["task"][0], np.sqrt([t["score_mse"] for t in f["trials"]])) for f in neural]
    rng = np.random.default_rng(0)
    rows = []
    for model in ("hgb", "rf", "gru", "tcn"):
        folds = [(expected_best(s, rng), s.min()) for m, s in groups if m == model]
        best = np.array([b for b, _ in folds])
        gains = 100 * (1 - best / best[:, :1])  # improvement over a single configuration
        marginal = 100 * (1 - best[:, -1:] / best)  # what the remaining configurations still add
        for n in range(best.shape[1]):
            rows.append({"model": model, "n_configs": n + 1, "mean_gain_vs_1_pct": gains[:, n].mean(),
                         "mean_still_to_gain_pct": marginal[:, n].mean(),
                         "p90_still_to_gain_pct": np.percentile(marginal[:, n], 90), "n_folds": len(best)})
    return pd.DataFrame(rows)


def plot_saturation(sat: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for model, g in sat.groupby("model"):
        ax.plot(g["n_configs"], g["mean_gain_vs_1_pct"], label=model.upper())
    ax.set(xlabel="Random configurations evaluated",
           ylabel="Expected best inner RMSE:\nimprovement over 1 configuration (%)")
    ax.axvline(24, color="grey", ls=":", lw=1)
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    save(fig, "fig_v3_saturation")


def plot_learning_curves(neural: list[dict]) -> None:
    curves: dict[str, list[np.ndarray]] = {"gru": [], "tcn": [], "hgb": []}
    for f in neural:
        if f["task"][1] == CURVE_CELL:
            best = min(f["finalists"], key=lambda x: x["score_mse"])
            curves[f["task"][0]].append(np.sqrt(best["pooled_curve"]))
    for path in (HGB_RERUN / "folds").glob(f"hgb__leadtime__{CURVE_CELL.replace(' ', '_')}__*.pkl"):
        with open(path, "rb") as handle:
            curves["hgb"].append(np.sqrt(pickle.load(handle)["winner_curve"]))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (model, items) in zip(axes, curves.items()):
        relative = [c / c.min() for c in items]  # 1.0 = the chosen epoch / round
        length = max(len(c) for c in relative)
        for c in relative:
            ax.plot(np.arange(1, len(c) + 1), c, color="grey", alpha=0.25, lw=0.7)
        padded = [np.pad(c, (0, length - len(c)), constant_values=np.nan) for c in relative]
        # Folds stop at different lengths (patience): show the median only while most folds are still running.
        enough = (~np.isnan(padded)).sum(axis=0) >= len(padded) / 2
        ax.plot(np.arange(1, length + 1)[enough], np.nanmedian(padded, axis=0)[enough], color="C3", lw=2)
        ax.set(title=f"{model.upper()} ({len(items)} outer folds)", ylim=(0.98, 1.3),
               xlabel="Boosting round" if model == "hgb" else "Epoch")
    axes[0].set_ylabel("Inner validation RMSE / its minimum")
    fig.suptitle(f"Winning configurations, {CURVE_CELL}: inner validation curves (all protocols)", y=1.02)
    save(fig, "fig_v3_learning_curves")


def screening_table() -> pd.DataFrame:
    res = tabular_csv("results")
    wide = res.pivot_table(index=["experiment", "date_order", "date_label", "protocol", "model"], columns="pipeline",
                           values="r2_mean").reset_index().sort_values(["experiment", "date_order", "protocol", "model"])
    return wide.rename(columns={"tuned": "r2_tuned_depth", "k81": "r2_paper_depth_81", "all": "r2_no_screening"}) \
        .drop(columns="date_order")


def hgb_cap_sensitivity() -> pd.DataFrame:
    keys = ["experiment", "date_label", "protocol", "pipeline"]
    runs = {"cap5000": TABULAR, "cap10000": HGB_RERUN}
    r2 = {f"r2_{tag}": pd.read_csv(d / "tabular_tuned_results.csv").query("model == 'hgb'").set_index(keys)["r2_mean"]
          for tag, d in runs.items()}
    hit = {f"share_folds_at_cap_{tag}": pd.read_csv(d / "tabular_tuned_tuning.csv").query("model == 'hgb'")
           .groupby(keys)["hit_max_rounds"].mean() for tag, d in runs.items()}
    out = pd.DataFrame({**r2, **hit})
    out["delta_r2"] = out["r2_cap10000"] - out["r2_cap5000"]
    return out.reset_index()


def fold_level_distribution() -> pd.DataFrame:
    """Lead-time outer folds (seed-mean R2 per fold): median, tail and the single worst fold per model and pipeline."""
    per_fold = tabular_csv("per_fold", dtype={"fold": str, "seed": str})
    per_fold = per_fold[(per_fold["experiment"] == "leadtime") & per_fold["pipeline"].isin(["tuned", "k81"])]
    folds = per_fold.groupby(["model", "pipeline", "date_label", "protocol", "fold"], as_index=False)["r2"].mean()
    rows = []
    for (model, pipeline), g in folds.groupby(["model", "pipeline"]):
        worst = g.loc[g["r2"].idxmin()]
        rows.append({"model": model, "pipeline": pipeline, "n_folds": len(g), "median_r2": g["r2"].median(),
                     "p05_r2": g["r2"].quantile(0.05), "share_below_0": (g["r2"] < 0).mean(),
                     "share_below_minus_1": (g["r2"] < -1).mean(), "worst_r2": worst["r2"],
                     "worst_fold": f"{worst['protocol']} {worst['date_label']} fold {worst['fold']}"})
    return pd.DataFrame(rows)


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    neural = load_neural_folds()
    neural_tuning = pd.read_csv(NEURAL / "neural_tuned_tuning.csv")
    outputs = {"v3_hyperparameter_summary": hyperparameter_summary(neural_tuning),
               "v3_saturation": saturation(neural), "v3_screening_table": screening_table(),
               "v3_hgb_cap_sensitivity": hgb_cap_sensitivity(), "v3_fold_level_distribution": fold_level_distribution()}
    for name, frame in outputs.items():
        frame.to_csv(TABLE_DIR / f"{name}.csv", index=False)
        print(f"Wrote {name}.csv ({len(frame)} rows)")
    plot_saturation(outputs["v3_saturation"])
    plot_learning_curves(neural)
    print(outputs["v3_hyperparameter_summary"].round(3).to_string(index=False))
    sat = outputs["v3_saturation"]
    print(sat[sat["n_configs"].isin([8, 16, 24, 32])].round(2).to_string(index=False))  # 'still_to_gain' = value of the rest


if __name__ == "__main__":
    main()
