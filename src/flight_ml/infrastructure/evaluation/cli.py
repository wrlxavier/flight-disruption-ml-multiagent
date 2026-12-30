"""Dedicated CLI entrypoint for offline ML evaluation studies and rolling-origin runs.

Kept separate from :mod:`flight_ml.infrastructure.data.cli` and
:mod:`flight_ml.infrastructure.features.cli` so lightweight raw data and feature
materialization commands never import ``lightgbm``, ``numpy``, or ``mlflow``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from flight_ml.domain import DomainError, FeatureStep, TargetName
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH, DataManifestError
from flight_ml.infrastructure.evaluation.lag_sensitivity import (
    DEFAULT_UNTUNED_LGBM_NUM_BOOST_ROUND,
    DEFAULT_UNTUNED_LGBM_SEED,
    DEFAULT_UNTUNED_LGBM_THREADS,
    LAG_SENSITIVITY_REPORT_FILENAME,
    run_2025_lag_sensitivity_from_interim,
)
from flight_ml.infrastructure.evaluation.rolling_origin import (
    DEFAULT_HARNESS_EXPERIMENT_NAME,
    DEFAULT_ROLLING_ORIGIN_BOOST_ROUNDS,
    DEFAULT_ROLLING_ORIGIN_SEED,
    DEFAULT_ROLLING_ORIGIN_THREADS,
    RollingOriginConfig,
    run_rolling_origin_from_processed,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import resolve_default_tracking_uri

_STEP_CHOICES: dict[str, FeatureStep] = {
    "step1": FeatureStep.STEP_1_SCHEDULE_HISTORY,
    "step2": FeatureStep.STEP_2_NETWORK_CASCADE,
    "step3": FeatureStep.STEP_3_WEATHER_METAR,
}


def _parse_key_value_tags(raw_tags: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for entry in raw_tags:
        if "=" not in entry:
            raise ValueError(f"Invalid --tag {entry!r}; expected KEY=VALUE format.")
        key, value = entry.split("=", 1)
        clean_key = key.strip()
        clean_val = value.strip()
        if not clean_key or not clean_val:
            raise ValueError(f"Invalid --tag {entry!r}; key and value must be non-empty.")
        parsed[clean_key] = clean_val
    return parsed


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

    ro_parser = subparsers.add_parser(
        "rolling-origin",
        help=(
            "Run deterministic 12-fold 2025 CPU LightGBM rolling-origin validation "
            "over data/processed/ (zero 2026 rows) and log to MLflow 3 SQLite."
        ),
    )
    ro_parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Directory containing processed feature Parquet matrices "
        "(default: <repo-root>/data/processed).",
    )
    ro_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to data/manifest.json (default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )
    ro_parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help=(
            "MLflow 3 SQLite tracking URI (default: MLFLOW_TRACKING_URI from env/.env "
            "or sqlite:///mlflow.db)."
        ),
    )
    ro_parser.add_argument(
        "--artifact-root",
        type=Path,
        default=None,
        help="Optional MLflow local artifact root directory (default: <db-dir>/mlartifacts).",
    )
    ro_parser.add_argument(
        "--experiment",
        type=str,
        default=DEFAULT_HARNESS_EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {DEFAULT_HARNESS_EXPERIMENT_NAME}).",
    )
    ro_parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional explicit MLflow run name.",
    )
    ro_parser.add_argument(
        "--step",
        choices=tuple(_STEP_CHOICES.keys()),
        default="step3",
        help="Feature step from FEATURE_REGISTRY_V1 (default: step3).",
    )
    ro_parser.add_argument(
        "--target",
        choices=tuple(t.value for t in TargetName),
        default=TargetName.Y_SEV60.value,
        help=f"Binary arrival-delay target (default: {TargetName.Y_SEV60.value}).",
    )
    ro_parser.add_argument(
        "--num-boost-round",
        type=int,
        default=DEFAULT_ROLLING_ORIGIN_BOOST_ROUNDS,
        help=f"Fixed LightGBM boosting rounds (default: {DEFAULT_ROLLING_ORIGIN_BOOST_ROUNDS}).",
    )
    ro_parser.add_argument(
        "--num-threads",
        type=int,
        default=DEFAULT_ROLLING_ORIGIN_THREADS,
        help=f"Fixed positive CPU thread count (default: {DEFAULT_ROLLING_ORIGIN_THREADS}).",
    )
    ro_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_ROLLING_ORIGIN_SEED,
        help=f"Fixed RNG seed (default: {DEFAULT_ROLLING_ORIGIN_SEED}).",
    )
    ro_parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Additional MLflow run tag in KEY=VALUE format (repeatable).",
    )
    ro_parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Run validation without writing to MLflow (diagnostics only).",
    )
    ro_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the run summary as formatted JSON instead of human-readable text.",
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

        if args.command == "rolling-origin":
            processed_dir = (
                args.processed_dir.resolve()
                if args.processed_dir is not None
                else repo_root / "data" / "processed"
            )
            manifest_path = (
                args.manifest.resolve()
                if args.manifest is not None
                else repo_root / DEFAULT_MANIFEST_REL_PATH
            )
            tracking_uri: str | None = None
            if not args.no_mlflow:
                tracking_uri = (
                    str(args.tracking_uri)
                    if args.tracking_uri is not None
                    else resolve_default_tracking_uri(repo_root=repo_root)
                )
            extra_tags = _parse_key_value_tags(args.tag)

            config = RollingOriginConfig(
                target_column=TargetName(args.target),
                step=_STEP_CHOICES[args.step],
                seed=int(args.seed),
                num_threads=int(args.num_threads),
                num_boost_round=int(args.num_boost_round),
                experiment_name=str(args.experiment),
                run_name=args.run_name,
                tracking_uri=tracking_uri,
                artifact_root=(
                    args.artifact_root.resolve() if args.artifact_root is not None else None
                ),
                manifest_path=manifest_path,
                extra_tags=extra_tags,
            )
            result = run_rolling_origin_from_processed(
                processed_dir,
                config=config,
                repo_root=repo_root,
            )
            if args.as_json:
                print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
            else:
                print(result.format_text())
            return 0
    except (DataManifestError, DomainError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
