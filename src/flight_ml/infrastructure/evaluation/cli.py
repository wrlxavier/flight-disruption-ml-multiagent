"""Dedicated CLI entrypoint for offline ML evaluation studies (``make lag-sensitivity``).

Kept separate from :mod:`flight_ml.infrastructure.data.cli` so lightweight raw
data acquisition, manifest verification, and sanitization commands never import
``lightgbm`` or ``numpy``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from flight_ml.domain import DomainError
from flight_ml.infrastructure.evaluation.lag_sensitivity import (
    DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND,
    DEFAULT_UNTUNED_LGBM_SEED,
    DEFAULT_UNTUNED_LGBM_THREADS,
    LAG_SENSITIVITY_REPORT_FILENAME,
    run_2025_lag_sensitivity_from_interim,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flight-eval",
        description="Run holdout-isolated 2025 model and feature evaluation studies.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (defaults to current working directory).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    lag_parser = subparsers.add_parser(
        "lag-sensitivity",
        help=(
            "Measure on 2025 (12 rolling-origin folds, zero 2026 rows) how "
            "Step 0 and Step 1 performance changes under the 27-day ANAC VRA lag."
        ),
    )
    lag_parser.add_argument(
        "--interim-dir",
        type=Path,
        default=None,
        help="Directory containing interim Parquet files (default: <repo-root>/data/interim).",
    )
    lag_parser.add_argument(
        "--num-boost-round",
        type=int,
        default=DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND,
        help=(
            "Untuned LightGBM boosting iterations "
            f"(default: {DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND})."
        ),
    )
    lag_parser.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_UNTUNED_LGBM_THREADS,
        help=f"CPU thread count for LightGBM (default: {DEFAULT_UNTUNED_LGBM_THREADS}).",
    )
    lag_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_UNTUNED_LGBM_SEED,
        help=f"Fixed RNG seed (default: {DEFAULT_UNTUNED_LGBM_SEED}).",
    )
    lag_parser.add_argument(
        "--write-json",
        action="store_true",
        help=(f"Persist the report JSON to <interim-dir>/{LAG_SENSITIVITY_REPORT_FILENAME}."),
    )
    lag_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the lag-sensitivity report as formatted JSON instead of human-readable text.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested evaluation subcommand and return a POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    repo_root: Path = args.repo_root.resolve()

    try:
        if args.command == "lag-sensitivity":
            interim_dir = (
                args.interim_dir.resolve()
                if args.interim_dir is not None
                else repo_root / "data" / "interim"
            )
            report = run_2025_lag_sensitivity_from_interim(
                interim_dir,
                num_boost_round=int(args.num_boost_round),
                num_threads=int(args.num_threads),
                seed=int(args.seed),
                write_json=bool(args.write_json),
            )
            if args.as_json:
                print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
            else:
                print(report.format_text())
                if args.write_json:
                    print(
                        f"\nWrote lag-sensitivity report JSON: "
                        f"{interim_dir / LAG_SENSITIVITY_REPORT_FILENAME}"
                    )
            return 0
    except (DomainError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
