"""CLI entrypoint for ``make data``, ``make manifest``, ``make verify-data``, and ``make audit``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from flight_ml.infrastructure.data.acquisition import HashConflictError, acquire_raw_data
from flight_ml.infrastructure.data.audit import run_raw_data_audit
from flight_ml.infrastructure.data.auxiliary_ingestion import ingest_auxiliary_datasets
from flight_ml.infrastructure.data.manifest import (
    DEFAULT_MANIFEST_REL_PATH,
    DataManifestError,
    build_manifest,
    read_manifest,
    verify_manifest,
    write_manifest,
)
from flight_ml.infrastructure.data.splits import (
    TEMPORAL_SPLIT_REPORT_FILENAME,
    summarize_temporal_splits_from_parquet,
)
from flight_ml.infrastructure.data.synthetic import (
    DEFAULT_SYNTHETIC_SEED,
    generate_synthetic_dataset,
)
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
    sanitize_vra_dataset,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flight-data",
        description="Acquire raw datasets, generate data/manifest.json, and verify SHA-256 hashes.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root directory (defaults to current working directory).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"Path to manifest file (defaults to <repo-root>/{DEFAULT_MANIFEST_REL_PATH}).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    acquire_parser = subparsers.add_parser(
        "acquire",
        help="Populate missing raw datasets idempotently without overwriting existing files.",
    )
    acquire_parser.add_argument(
        "--discover-stations",
        action="store_true",
        help="Query all Brazilian VRA stations against IEM instead of only manifest stations.",
    )

    manifest_parser = subparsers.add_parser(
        "manifest",
        help="Generate or update data/manifest.json from consumed raw inputs in data/raw/.",
    )
    manifest_parser.add_argument(
        "--allow-hash-change",
        action="store_true",
        help="Allow updating SHA-256 entries that changed relative to the existing manifest.",
    )

    subparsers.add_parser(
        "verify",
        help="Verify every file in data/manifest.json exists and matches size and SHA-256.",
    )

    audit_parser = subparsers.add_parser(
        "audit",
        help="Run the empirical raw-data audit directly over data/raw/ (no interim files).",
    )
    audit_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the audit report as formatted JSON instead of human-readable text.",
    )

    synthetic_parser = subparsers.add_parser(
        "synthetic",
        help="Generate seeded synthetic VRA, METAR, airport, and holiday fixtures.",
    )
    synthetic_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Target directory where synthetic data/raw/ fixtures will be written.",
    )
    synthetic_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SYNTHETIC_SEED,
        help=f"Deterministic RNG seed (default: {DEFAULT_SYNTHETIC_SEED}).",
    )

    sanitize_vra_parser = subparsers.add_parser(
        "sanitize-vra",
        help="Sanitize raw ANAC VRA CSVs with Polars into clean and scheduled Parquet tables.",
    )
    sanitize_vra_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for Parquet and funnel files (default: <repo-root>/data/interim).",
    )
    sanitize_vra_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the sanitization funnel as formatted JSON instead of human-readable text.",
    )

    ingest_aux_parser = subparsers.add_parser(
        "ingest-auxiliary",
        help=(
            "Ingest Brazilian METAR, OurAirports aerodromes, and holidays into "
            "data/interim/ and report scheduled-flight coverage."
        ),
    )
    ingest_aux_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for Parquet and report files (default: <repo-root>/data/interim).",
    )
    ingest_aux_parser.add_argument(
        "--scheduled-parquet",
        type=Path,
        default=None,
        help=(
            "Optional path to vra_scheduled.parquet for coverage reporting "
            "(defaults to <output-dir>/vra_scheduled.parquet if present)."
        ),
    )
    ingest_aux_parser.add_argument(
        "--holidays-csv",
        type=Path,
        default=None,
        help=(
            "Optional CSV path overriding the pinned holidays library (e.g. synthetic fixtures)."
        ),
    )
    ingest_aux_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the ingestion and coverage report as formatted JSON.",
    )

    report_splits_parser = subparsers.add_parser(
        "report-splits",
        help=(
            "Verify temporal splits, 48h + arrival-cutoff purges across all 12 "
            "2025 folds and 2025/2026 boundary, and report split row counts."
        ),
    )
    report_splits_parser.add_argument(
        "--interim-dir",
        type=Path,
        default=None,
        help="Directory containing vra_clean.parquet (default: <repo-root>/data/interim).",
    )
    report_splits_parser.add_argument(
        "--write-json",
        action="store_true",
        help=(
            "Persist the metadata-only split report JSON to "
            "<interim-dir>/temporal_split_report.json."
        ),
    )
    report_splits_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the temporal split report as formatted JSON instead of human-readable text.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested subcommand and return a POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    repo_root: Path = args.repo_root.resolve()
    manifest_path: Path = (
        args.manifest.resolve()
        if args.manifest is not None
        else repo_root / DEFAULT_MANIFEST_REL_PATH
    )

    try:
        if args.command == "acquire":
            report = acquire_raw_data(
                repo_root,
                manifest_path=manifest_path,
                discover_stations=bool(args.discover_stations),
            )
            print(
                f"Acquisition summary: downloaded={len(report.downloaded)} "
                f"skipped_verified={len(report.skipped_verified)} "
                f"skipped_existing={len(report.skipped_existing)} "
                f"unavailable_stations={len(report.unavailable_stations)} "
                f"failed={len(report.failed)}"
            )
            if report.unavailable_stations:
                print(
                    "IEM stations with no observations (sem_registros): "
                    + ", ".join(report.unavailable_stations)
                )
            if not report.ok:
                for rel_path, reason in report.failed:
                    print(f"ERROR {rel_path}: {reason}", file=sys.stderr)
                return 1
            return 0

        if args.command == "manifest":
            existing = read_manifest(manifest_path) if manifest_path.is_file() else None
            manifest = build_manifest(
                repo_root,
                existing_manifest=existing,
                allow_hash_change=bool(args.allow_hash_change),
            )
            write_manifest(manifest, manifest_path)
            display_path = (
                manifest_path.relative_to(repo_root)
                if manifest_path.is_relative_to(repo_root)
                else manifest_path
            )
            print(
                f"Wrote {display_path} "
                f"with {len(manifest.files)} consumed source files "
                f"(holidays=={manifest.holiday_calendar.version})."
            )
            return 0

        if args.command == "verify":
            manifest = read_manifest(manifest_path)
            result = verify_manifest(manifest, repo_root)
            if not result.ok:
                print(
                    f"Data verification FAILED: {len(result.failures)} of {result.checked_count} "
                    "file(s) failed integrity checks:",
                    file=sys.stderr,
                )
                for failure in result.failures:
                    print(f"  {failure.format_line()}", file=sys.stderr)
                return 1
            print(
                f"Data verification OK: {result.checked_count} consumed source files matched "
                f"byte size and SHA-256 (holidays=={manifest.holiday_calendar.version})."
            )
            return 0

        if args.command == "audit":
            audit_report = run_raw_data_audit(repo_root)
            if args.as_json:
                print(json.dumps(audit_report.to_dict(), indent=2, sort_keys=True))
            else:
                print(audit_report.format_text())
            return 0

        if args.command == "synthetic":
            summary = generate_synthetic_dataset(args.output, seed=int(args.seed))
            print(
                f"Generated synthetic dataset at {summary.output_dir} (seed={summary.seed}): "
                f"vra_files={len(summary.vra_files)} ({summary.total_vra_rows} rows), "
                f"metar_files={len(summary.metar_files)} ({summary.total_metar_rows} rows), "
                f"airports={summary.total_airports}, holidays={summary.total_holidays}"
            )
            return 0

        if args.command == "sanitize-vra":
            sanitize_result = sanitize_vra_dataset(
                repo_root,
                output_dir=args.output_dir,
                write_outputs=True,
            )
            if args.as_json:
                print(json.dumps(sanitize_result.funnel.to_dict(), indent=2, sort_keys=True))
            else:
                print(sanitize_result.funnel.format_text())
                if sanitize_result.clean_parquet_path is not None:
                    print(f"\nWrote clean table:     {sanitize_result.clean_parquet_path}")
                if sanitize_result.scheduled_parquet_path is not None:
                    print(f"Wrote scheduled table: {sanitize_result.scheduled_parquet_path}")
                if sanitize_result.funnel_json_path is not None:
                    print(f"Wrote funnel JSON:     {sanitize_result.funnel_json_path}")
            return 0

        if args.command == "ingest-auxiliary":
            aux_result = ingest_auxiliary_datasets(
                repo_root,
                output_dir=args.output_dir,
                scheduled_parquet_path=args.scheduled_parquet,
                holidays_csv=args.holidays_csv,
                write_outputs=True,
            )
            if args.as_json:
                print(json.dumps(aux_result.report.to_dict(), indent=2, sort_keys=True))
            else:
                print(aux_result.report.format_text())
                if aux_result.metar_parquet_path is not None:
                    print(f"\nWrote METAR table:      {aux_result.metar_parquet_path}")
                if aux_result.aerodromes_parquet_path is not None:
                    print(f"Wrote aerodromes table: {aux_result.aerodromes_parquet_path}")
                if aux_result.holidays_parquet_path is not None:
                    print(f"Wrote holidays table:   {aux_result.holidays_parquet_path}")
                if aux_result.coverage_report_path is not None:
                    print(f"Wrote coverage report:  {aux_result.coverage_report_path}")
            return 0

        if args.command == "report-splits":
            interim_dir = (
                args.interim_dir.resolve()
                if args.interim_dir is not None
                else repo_root / "data" / "interim"
            )
            clean_parquet = interim_dir / VRA_CLEAN_FILENAME
            sched_parquet = interim_dir / VRA_SCHEDULED_FILENAME
            out_json = interim_dir / TEMPORAL_SPLIT_REPORT_FILENAME if args.write_json else None
            split_report = summarize_temporal_splits_from_parquet(
                clean_parquet,
                scheduled_parquet_path=sched_parquet if sched_parquet.is_file() else None,
                output_json_path=out_json,
            )
            if args.as_json:
                print(json.dumps(split_report.to_dict(), indent=2, sort_keys=True))
            else:
                print(split_report.format_text())
                if out_json is not None:
                    print(f"\nWrote split report JSON: {out_json}")
            return 0
    except (HashConflictError, DataManifestError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
