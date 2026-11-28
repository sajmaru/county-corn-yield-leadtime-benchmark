"""Live progress bar for ``run_sparse_linear`` (run in a second terminal).

Usage::

    python -m reproducible_benchmark.scripts.watch_sparse_linear
    python -m reproducible_benchmark.scripts.watch_sparse_linear --interval 10 --cells

Progress is counted in tuned outer folds; the default full run has
14 cells x 59 folds = 826. The bar refreshes every ``--interval`` seconds and
exits once every cell has been written. Pass the same ``--models``,
``--experiments``, and ``--dates`` as the run if you launched a subset.
"""

from __future__ import annotations

import argparse
import time

from tqdm import tqdm

from reproducible_benchmark.sparse_linear import SPARSE_MODELS
from reproducible_benchmark.sparse_linear_benchmark import (
    EXPERIMENTS,
    build_jobs,
    progress_snapshot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=list(SPARSE_MODELS), choices=SPARSE_MODELS)
    parser.add_argument(
        "--experiments", nargs="+", default=list(EXPERIMENTS), choices=EXPERIMENTS
    )
    parser.add_argument("--dates", nargs="+", default=None, help="Lead-time date labels.")
    parser.add_argument("--interval", type=float, default=5.0, help="Refresh seconds.")
    parser.add_argument("--cells", action="store_true", help="Also print per-cell status.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jobs = build_jobs(args.models, args.experiments, args.dates)
    snapshot = progress_snapshot(jobs)
    total = int(snapshot["expected"].sum())
    bar = tqdm(
        total=total,
        initial=int(snapshot["done"].sum()),
        desc="Sparse linear folds",
        unit="fold",
        dynamic_ncols=True,
    )
    while True:
        snapshot = progress_snapshot(jobs)
        bar.update(int(snapshot["done"].sum()) - bar.n)
        status = snapshot["status"].value_counts()
        by_model = snapshot.groupby("model")["done"].sum()
        bar.set_postfix_str(
            f"cells done {status.get('done', 0)}/{len(jobs)}, "
            f"running {status.get('running', 0)} | "
            + ", ".join(f"{model} {count}" for model, count in by_model.items())
        )
        if args.cells:
            bar.write(snapshot.to_string(index=False))
        if (snapshot["status"] == "done").all():
            bar.close()
            print("All cells finished. Final tables are written once the run exits.")
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
