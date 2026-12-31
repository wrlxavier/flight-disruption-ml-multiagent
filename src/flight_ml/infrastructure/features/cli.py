"""Dedicated lightweight CLI for causal feature matrix generation (``make features``).

Kept strictly independent of ``lightgbm`` and ``numpy`` (like ``data/cli.py``)
so feature materialization and registry verification remain fast, deterministic,
and decoupled from model training dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

from flight_ml.domain import (
    CANCELLATION_RESOLUTION_BUFFER,
    FEATURE_REGISTRY_V1,
    LIVE_FEED_LAG,
    METAR_ASOF_TOLERANCE,
    DomainError,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.features.materializer import (
    FEATURE_MATRIX_MANIFEST_FILENAME,
    materialize_development_feature_matrices,
)

DEFAULT_REGISTRY_JSON_REL_PATH = Path("config/feature_registry_v1.json")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flight-features",
        description="Build holdout-free causal T-2 h feature matrices and verify feature registry.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (defaults to current working directory).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser(
        "build",
        help=(
            "Materialize 2023-2025 development feature matrices and separate targets "
            "into data/processed/ (zero 2026 holdout rows accessed)."
        ),
    )
    build_parser.add_argument(
        "--interim-dir",
        type=Path,
        default=None,
        help="Directory containing interim Parquet files (default: <repo-root>/data/interim).",
    )
    build_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Target output directory (default: <repo-root>/data/processed).",
    )
    build_parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Optional path to data/manifest.json for lineage digest "
            f"(default: <repo-root>/{DEFAULT_MANIFEST_REL_PATH})."
        ),
    )
    build_parser.add_argument(
        "--history-lag-days",
        type=int,
        default=int(LIVE_FEED_LAG.days),
        help="Causal historical delay/cancellation availability lag in days (default: 0).",
    )
    build_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the materialization report as formatted JSON instead of human-readable text.",
    )

    reg_parser = subparsers.add_parser(
        "verify-registry",
        help="Verify committed config/feature_registry_v1.json matches FEATURE_REGISTRY_V1.",
    )
    reg_parser.add_argument(
        "--registry-path",
        type=Path,
        default=None,
        help=f"Path to registry JSON (default: <repo-root>/{DEFAULT_REGISTRY_JSON_REL_PATH}).",
    )
    reg_parser.add_argument(
        "--write",
        action="store_true",
        help="Write/update the registry JSON file from FEATURE_REGISTRY_V1.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the requested feature-pipeline subcommand and return a POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    repo_root: Path = args.repo_root.resolve()

    try:
        if args.command == "build":
            interim_dir = (
                args.interim_dir.resolve()
                if args.interim_dir is not None
                else repo_root / "data" / "interim"
            )
            output_dir = (
                args.output_dir.resolve()
                if args.output_dir is not None
                else repo_root / "data" / "processed"
            )
            manifest_path = (
                args.manifest.resolve()
                if args.manifest is not None
                else repo_root / DEFAULT_MANIFEST_REL_PATH
            )
            history_lag = timedelta(days=int(args.history_lag_days))

            report = materialize_development_feature_matrices(
                interim_dir,
                output_dir,
                registry=FEATURE_REGISTRY_V1,
                history_lag=history_lag,
                min_cancel_buffer=CANCELLATION_RESOLUTION_BUFFER,
                metar_tolerance=METAR_ASOF_TOLERANCE,
                manifest_path=manifest_path,
                write_outputs=True,
            )
            if args.as_json:
                print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
            else:
                print(report.format_text())
                print(f"\nWrote manifest JSON: {output_dir / FEATURE_MATRIX_MANIFEST_FILENAME}")
            return 0

        if args.command == "verify-registry":
            registry_path = (
                args.registry_path.resolve()
                if args.registry_path is not None
                else repo_root / DEFAULT_REGISTRY_JSON_REL_PATH
            )
            expected_json = FEATURE_REGISTRY_V1.to_json()
            if args.write:
                registry_path.parent.mkdir(parents=True, exist_ok=True)
                registry_path.write_text(expected_json, encoding="utf-8")
                print(
                    f"Wrote {registry_path} ({FEATURE_REGISTRY_V1.version}, "
                    f"{FEATURE_REGISTRY_V1.total_feature_count} features, "
                    f"schema_hash={FEATURE_REGISTRY_V1.schema_hash[:16]}...)"
                )
                return 0

            if not registry_path.is_file():
                print(f"ERROR: Registry file not found: {registry_path}", file=sys.stderr)
                return 1
            actual_json = registry_path.read_text(encoding="utf-8")
            if actual_json != expected_json:
                print(
                    f"ERROR: Registry drift detected in {registry_path}. "
                    "Re-export with `verify-registry --write` after reviewing changes.",
                    file=sys.stderr,
                )
                return 1
            print(
                f"Feature registry OK: {FEATURE_REGISTRY_V1.version} "
                f"({FEATURE_REGISTRY_V1.total_feature_count} features, "
                f"schema_hash={FEATURE_REGISTRY_V1.schema_hash[:16]}...)"
            )
            return 0
    except (DomainError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
