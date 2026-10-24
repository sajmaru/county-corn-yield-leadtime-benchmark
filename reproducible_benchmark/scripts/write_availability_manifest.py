"""Write the explicit forecast issue-date and observation-window rules."""

from __future__ import annotations

from reproducible_benchmark.config import TABLE_DIR, ensure_output_dirs
from reproducible_benchmark.features import availability_manifest


def main() -> None:
    ensure_output_dirs()
    output = TABLE_DIR / "forecast_availability_manifest.csv"
    availability_manifest().to_csv(output, index=False)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
