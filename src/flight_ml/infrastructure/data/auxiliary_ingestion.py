"""Deterministic Polars ingestion for Brazilian METAR, aerodromes, and holidays.

Produces three canonical, deterministically ordered Parquet tables plus a
station-to-aerodrome mapping and scheduled-flight coverage report from the raw
source inputs:

1. ``metar_br.parquet`` — Cleaned Brazilian NOAA/IEM ASOS-METAR bulletins:
   - Restricted to stations mapped to Brazilian aerodromes (``iso_country == 'BR'``)
     via OurAirports ``airports.csv``.
   - Applies ``.str.strip_chars()`` (and uppercasing) to every ``skyc1..4`` column
     **before** missing-token normalization and ``ceiling_ft`` computation so the
     audited trailing-space ``'VV '`` vertical-visibility records are preserved.
   - Retains all four cloud layers (``skyc1..4`` and ``skyl1..4`` in feet AGL)
     and computes ``ceiling_ft`` as the lowest valid layer among ``BKN``, ``OVC``,
     and ``VV`` via ``pl.min_horizontal``.
   - Derives visibility in explicit documented units:
     - ``visibility_sm``: prevailing horizontal visibility in **statute miles (SM)**
       (native IEM ASOS ``vsby`` unit).
     - ``visibility_m``: prevailing horizontal visibility in **meters (m)**
       (``visibility_sm * 1609.344``, exact international statute mile).
   - Derives ``has_fog_mist`` (boolean) from WMO/ICAO METAR present-weather codes
     (``wxcodes``) matching fog (``FG``, including descriptors ``BCFG``, ``VCFG``,
     ``MIFG``, ``PRFG``, ``FZFG`` and intensity prefixes) or mist (``BR``).
   - Retains unit-suffixed meteorological measurements (``temp_c``, ``dewpoint_c``,
     ``relh_pct``, ``wind_dir_deg``, ``wind_speed_kt``, ``wind_gust_kt``,
     ``precip_1h_in``, ``altimeter_inhg``) for downstream T-2 h feature joins.

2. ``aerodromes_br.parquet`` — Brazilian aerodromes from OurAirports enriched with
   ``canonical_icao``, ``has_metar_station``, ``metar_station_id``, and
   ``metar_observation_count``.

3. ``holidays_br.parquet`` — Brazilian federal statutory holidays from the pinned
   ``holidays`` Python library (or an explicit CSV fixture matching the
   ``(date, name, country)`` schema for offline synthetic tests).

4. ``metar_coverage_report.json`` — Station-to-ICAO mapping metadata, documented
   units, per-airport and aggregate scheduled-flight coverage (both station-level
   and causal T-2 h backward ``tolerance="2h"`` coverage over ``vra_scheduled``),
   and deterministic SHA-256 DataFrame content hashes.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import holidays as holidays_lib
import polars as pl

from flight_ml.infrastructure.data.manifest import (
    HOLIDAYS_COUNTRY_CODE,
    HOLIDAYS_PACKAGE_NAME,
    OURAIRPORTS_REL_PATH,
    MissingSourceFilesError,
)
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_SCHEDULED_FILENAME,
    compute_dataframe_content_hash,
)

METAR_BR_FILENAME = "metar_br.parquet"
AERODROMES_BR_FILENAME = "aerodromes_br.parquet"
HOLIDAYS_BR_FILENAME = "holidays_br.parquet"
METAR_COVERAGE_REPORT_FILENAME = "metar_coverage_report.json"

DEFAULT_HOLIDAY_YEARS: tuple[int, ...] = (2023, 2024, 2025, 2026)

# Exact international statute mile definition (1 SM = 1,609.344 meters).
STATUTE_MILE_TO_METERS = 1609.344

# Causal T-2 h cutoff and backward METAR as-of join tolerance (matching SCOPE.md & M1-06).
CAUSAL_CUTOFF_OFFSET = "-2h"
METAR_ASOF_TOLERANCE = "2h"

CEILING_SKY_CODES: tuple[str, ...] = ("BKN", "OVC", "VV")
METAR_MISSING_TOKENS: tuple[str, ...] = ("", "M")

# Boundary-safe WMO/ICAO Table 4678 regex matching fog (FG, incl. descriptors such as
# BCFG, VCFG, MIFG, PRFG, FZFG and +/- intensity prefixes) or mist (BR).
FOG_MIST_WX_REGEX = r"(?:^|\s)[+-]?(?:VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?(?:FG|BR)(?:\s|$)"

DOCUMENTED_UNITS: dict[str, str] = {
    "altimeter_inhg": "inches of mercury (inHg)",
    "ceiling_ft": "feet above ground level (ft AGL); lowest valid BKN/OVC/VV across skyc1..4",
    "dewpoint_c": "degrees Celsius (degC), converted from IEM dwpf (degF)",
    "elevation_ft": "feet above mean sea level (ft MSL)",
    "has_fog_mist": "boolean; True when wxcodes contains WMO/ICAO fog (FG) or mist (BR)",
    "precip_1h_in": "inches per hour (in); IEM trace 'T' normalized to 0.0",
    "relh_pct": "percent (%)",
    "skyl1": "feet above ground level (ft AGL)",
    "skyl2": "feet above ground level (ft AGL)",
    "skyl3": "feet above ground level (ft AGL)",
    "skyl4": "feet above ground level (ft AGL)",
    "temp_c": "degrees Celsius (degC), converted from IEM tmpf (degF)",
    "visibility_m": "meters (m), derived as visibility_sm * 1609.344",
    "visibility_sm": "statute miles (SM), native IEM ASOS vsby unit",
    "wind_dir_deg": "degrees true (deg)",
    "wind_gust_kt": "knots (kt)",
    "wind_speed_kt": "knots (kt)",
}

REQUIRED_METAR_RAW_COLUMNS: tuple[str, ...] = (
    "station",
    "valid",
    "tmpf",
    "dwpf",
    "relh",
    "drct",
    "sknt",
    "p01i",
    "alti",
    "vsby",
    "gust",
    "skyc1",
    "skyc2",
    "skyc3",
    "skyc4",
    "skyl1",
    "skyl2",
    "skyl3",
    "skyl4",
    "wxcodes",
)

REQUIRED_OURAIRPORTS_COLUMNS: tuple[str, ...] = (
    "id",
    "ident",
    "type",
    "name",
    "latitude_deg",
    "longitude_deg",
    "elevation_ft",
    "iso_country",
    "iso_region",
    "municipality",
    "scheduled_service",
    "icao_code",
    "iata_code",
    "gps_code",
)

METAR_OUTPUT_COLUMNS: tuple[str, ...] = (
    "station_id",
    "aerodrome_icao",
    "valid_utc",
    "temp_c",
    "dewpoint_c",
    "relh_pct",
    "wind_dir_deg",
    "wind_speed_kt",
    "wind_gust_kt",
    "precip_1h_in",
    "altimeter_inhg",
    "visibility_sm",
    "visibility_m",
    "skyc1",
    "skyc2",
    "skyc3",
    "skyc4",
    "skyl1",
    "skyl2",
    "skyl3",
    "skyl4",
    "ceiling_ft",
    "wxcodes",
    "has_fog_mist",
)

AERODROMES_BASE_COLUMNS: tuple[str, ...] = (
    "airport_id",
    "canonical_icao",
    "ident",
    "icao_code",
    "gps_code",
    "iata_code",
    "airport_type",
    "name",
    "latitude_deg",
    "longitude_deg",
    "elevation_ft",
    "iso_country",
    "iso_region",
    "municipality",
    "scheduled_service",
)

AERODROMES_OUTPUT_COLUMNS: tuple[str, ...] = (
    *AERODROMES_BASE_COLUMNS,
    "has_metar_station",
    "metar_station_id",
    "metar_observation_count",
)

HOLIDAYS_OUTPUT_COLUMNS: tuple[str, ...] = (
    "holiday_date",
    "holiday_name",
    "country_code",
    "year",
    "source",
)

_METAR_COMPLETENESS_COLUMNS: tuple[str, ...] = (
    "ceiling_ft",
    "visibility_sm",
    "temp_c",
    "dewpoint_c",
    "relh_pct",
    "wind_speed_kt",
    "wind_dir_deg",
    "altimeter_inhg",
    "wxcodes",
)


@dataclass(frozen=True)
class AerodromeMatch:
    """Resolved Brazilian aerodrome metadata for a station or VRA airport code."""

    airport_id: int
    canonical_icao: str
    ident: str
    name: str
    iso_region: str | None
    municipality: str | None
    matched_on: str


@dataclass(frozen=True)
class StationMappingEntry:
    """Mapping from one ingested IEM ASOS-METAR station to its canonical ICAO aerodrome."""

    station_id: str
    aerodrome_icao: str
    ourairports_ident: str
    airport_name: str
    matched_on: str
    observation_count: int
    ceiling_non_null_count: int
    vv_count: int
    fog_mist_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "aerodrome_icao": self.aerodrome_icao,
            "airport_name": self.airport_name,
            "ceiling_non_null_count": self.ceiling_non_null_count,
            "fog_mist_count": self.fog_mist_count,
            "matched_on": self.matched_on,
            "observation_count": self.observation_count,
            "ourairports_ident": self.ourairports_ident,
            "station_id": self.station_id,
            "vv_count": self.vv_count,
        }


@dataclass(frozen=True)
class MetarIngestionSummary:
    """Summary of METAR station ingestion, cloud/fog parsing, and station mapping."""

    ingested_files: tuple[str, ...]
    excluded_non_br_files: tuple[str, ...]
    raw_row_count: int
    dropped_invalid_rows: int
    deduplicated_rows: int
    final_row_count: int
    ceiling_non_null_count: int
    skyc1_vv_count: int
    fog_mist_row_count: int
    visibility_non_null_count: int
    station_mappings: tuple[StationMappingEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "ceiling_non_null_count": self.ceiling_non_null_count,
            "deduplicated_rows": self.deduplicated_rows,
            "dropped_invalid_rows": self.dropped_invalid_rows,
            "excluded_non_br_file_count": len(self.excluded_non_br_files),
            "excluded_non_br_files": list(self.excluded_non_br_files),
            "final_row_count": self.final_row_count,
            "fog_mist_row_count": self.fog_mist_row_count,
            "ingested_file_count": len(self.ingested_files),
            "ingested_files": list(self.ingested_files),
            "raw_row_count": self.raw_row_count,
            "skyc1_vv_count": self.skyc1_vv_count,
            "station_mappings": [entry.to_dict() for entry in self.station_mappings],
            "visibility_non_null_count": self.visibility_non_null_count,
        }


@dataclass(frozen=True)
class AirportCoverageEntry:
    """Scheduled-flight METAR coverage metrics for a single Brazilian airport."""

    aerodrome_icao: str
    canonical_icao: str
    ourairports_ident: str | None
    airport_name: str | None
    iso_region: str | None
    municipality: str | None
    has_metar_station: bool
    metar_station_id: str | None
    metar_observation_count: int
    scheduled_departures: int
    scheduled_arrivals: int
    total_scheduled_movements: int
    share_of_scheduled_movements_pct: float
    departures_with_metar_2h: int
    departure_metar_2h_coverage_pct: float
    arrivals_with_metar_2h: int
    arrival_metar_2h_coverage_pct: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "aerodrome_icao": self.aerodrome_icao,
            "airport_name": self.airport_name,
            "arrival_metar_2h_coverage_pct": self.arrival_metar_2h_coverage_pct,
            "arrivals_with_metar_2h": self.arrivals_with_metar_2h,
            "canonical_icao": self.canonical_icao,
            "departure_metar_2h_coverage_pct": self.departure_metar_2h_coverage_pct,
            "departures_with_metar_2h": self.departures_with_metar_2h,
            "has_metar_station": self.has_metar_station,
            "iso_region": self.iso_region,
            "metar_observation_count": self.metar_observation_count,
            "metar_station_id": self.metar_station_id,
            "municipality": self.municipality,
            "ourairports_ident": self.ourairports_ident,
            "scheduled_arrivals": self.scheduled_arrivals,
            "scheduled_departures": self.scheduled_departures,
            "share_of_scheduled_movements_pct": self.share_of_scheduled_movements_pct,
            "total_scheduled_movements": self.total_scheduled_movements,
        }


@dataclass(frozen=True)
class MetarCoverageReport:
    """Per-airport and aggregate scheduled-flight METAR coverage report."""

    total_scheduled_flights: int
    unique_scheduled_airports: int
    scheduled_airports_with_metar: int
    scheduled_airports_without_metar: int
    metar_stations_total: int
    metar_stations_mapped_to_scheduled_airports: int
    metar_stations_without_scheduled_flights: tuple[str, ...]
    origin_station_covered_flights: int
    origin_station_coverage_pct: float
    dest_station_covered_flights: int
    dest_station_coverage_pct: float
    both_station_covered_flights: int
    both_station_coverage_pct: float
    origin_metar_2h_covered_flights: int
    origin_metar_2h_coverage_pct: float
    dest_metar_2h_covered_flights: int
    dest_metar_2h_coverage_pct: float
    both_metar_2h_covered_flights: int
    both_metar_2h_coverage_pct: float
    per_airport: tuple[AirportCoverageEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "both_metar_2h_coverage_pct": self.both_metar_2h_coverage_pct,
            "both_metar_2h_covered_flights": self.both_metar_2h_covered_flights,
            "both_station_coverage_pct": self.both_station_coverage_pct,
            "both_station_covered_flights": self.both_station_covered_flights,
            "dest_metar_2h_coverage_pct": self.dest_metar_2h_coverage_pct,
            "dest_metar_2h_covered_flights": self.dest_metar_2h_covered_flights,
            "dest_station_coverage_pct": self.dest_station_coverage_pct,
            "dest_station_covered_flights": self.dest_station_covered_flights,
            "metar_stations_mapped_to_scheduled_airports": (
                self.metar_stations_mapped_to_scheduled_airports
            ),
            "metar_stations_total": self.metar_stations_total,
            "metar_stations_without_scheduled_flights": list(
                self.metar_stations_without_scheduled_flights
            ),
            "origin_metar_2h_coverage_pct": self.origin_metar_2h_coverage_pct,
            "origin_metar_2h_covered_flights": self.origin_metar_2h_covered_flights,
            "origin_station_coverage_pct": self.origin_station_coverage_pct,
            "origin_station_covered_flights": self.origin_station_covered_flights,
            "per_airport": [entry.to_dict() for entry in self.per_airport],
            "scheduled_airports_with_metar": self.scheduled_airports_with_metar,
            "scheduled_airports_without_metar": self.scheduled_airports_without_metar,
            "total_scheduled_flights": self.total_scheduled_flights,
            "unique_scheduled_airports": self.unique_scheduled_airports,
        }


@dataclass(frozen=True)
class AuxiliaryIngestionReport:
    """Combined report covering METAR, aerodromes, holidays, units, and coverage."""

    airports_file: str
    holidays_source: str
    holiday_count: int
    aerodrome_count: int
    documented_units: dict[str, str]
    metar: MetarIngestionSummary
    coverage: MetarCoverageReport | None
    metar_content_hash: str
    aerodromes_content_hash: str
    holidays_content_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "aerodrome_count": self.aerodrome_count,
            "aerodromes_content_hash": self.aerodromes_content_hash,
            "airports_file": self.airports_file,
            "coverage": self.coverage.to_dict() if self.coverage is not None else None,
            "documented_units": dict(sorted(self.documented_units.items())),
            "holiday_count": self.holiday_count,
            "holidays_content_hash": self.holidays_content_hash,
            "holidays_source": self.holidays_source,
            "metar": self.metar.to_dict(),
            "metar_content_hash": self.metar_content_hash,
        }

    def format_text(self, *, top_airports: int = 15) -> str:
        """Render a structured human-readable ingestion and coverage summary."""
        m = self.metar
        lines: list[str] = [
            "=== Auxiliary Data Ingestion: METAR, Aerodromes & Holidays ===",
            f"Aerodromes (BR): {self.aerodrome_count:,} rows (source: {self.airports_file}) "
            f"| content_hash={self.aerodromes_content_hash}",
            f"Holidays (BR):   {self.holiday_count:,} dates (source: {self.holidays_source}) "
            f"| content_hash={self.holidays_content_hash}",
            f"METAR (BR):      {m.final_row_count:,} observations from {len(m.ingested_files)} "
            f"stations (excluded {len(m.excluded_non_br_files)} non-BR CSVs, "
            f"dropped_invalid={m.dropped_invalid_rows:,}, deduped={m.deduplicated_rows:,}) "
            f"| content_hash={self.metar_content_hash}",
            f"  ceiling_ft non-null:    {m.ceiling_non_null_count:,} "
            f"(skyc1 == 'VV' after strip: {m.skyc1_vv_count:,})",
            f"  visibility_sm non-null: {m.visibility_non_null_count:,} "
            "(units: SM and m via * 1609.344)",
            f"  has_fog_mist == True:   {m.fog_mist_row_count:,}",
        ]

        if self.coverage is None:
            lines.append(
                "\nScheduled-flight coverage: skipped (vra_scheduled.parquet not provided)."
            )
            return "\n".join(lines)

        c = self.coverage
        lines.extend(
            [
                "",
                "--- Scheduled-Flight METAR Coverage (vra_scheduled, T-2 h causal window) ---",
                f"Total scheduled flights:    {c.total_scheduled_flights:,}",
                f"Scheduled BR airports:      {c.unique_scheduled_airports:,} "
                f"(with METAR: {c.scheduled_airports_with_metar:,}, "
                f"without METAR: {c.scheduled_airports_without_metar:,})",
                f"METAR stations w/ 0 sched:  {len(c.metar_stations_without_scheduled_flights)} "
                f"({', '.join(c.metar_stations_without_scheduled_flights) or 'none'})",
                f"Station-level coverage:     origin={c.origin_station_coverage_pct:.2f}% "
                f"({c.origin_station_covered_flights:,}) | "
                f"dest={c.dest_station_coverage_pct:.2f}% "
                f"({c.dest_station_covered_flights:,}) | "
                f"both={c.both_station_coverage_pct:.2f}% "
                f"({c.both_station_covered_flights:,})",
                f"T-2 h (tolerance=2h) cov:   origin={c.origin_metar_2h_coverage_pct:.2f}% "
                f"({c.origin_metar_2h_covered_flights:,}) | "
                f"dest={c.dest_metar_2h_coverage_pct:.2f}% "
                f"({c.dest_metar_2h_covered_flights:,}) | "
                f"both={c.both_metar_2h_coverage_pct:.2f}% "
                f"({c.both_metar_2h_covered_flights:,})",
                "",
                f"Top {min(top_airports, len(c.per_airport))} airports by scheduled movements:",
                f"  {'ICAO':<6} {'METAR':<6} {'Movements':>10} {'Share':>7} "
                f"{'Dep 2h%':>8} {'Arr 2h%':>8}  Airport",
            ]
        )
        for entry in c.per_airport[:top_airports]:
            station_label = entry.metar_station_id or "NONE"
            name_label = entry.airport_name or "(unmatched)"
            lines.append(
                f"  {entry.aerodrome_icao:<6} {station_label:<6} "
                f"{entry.total_scheduled_movements:>10,} "
                f"{entry.share_of_scheduled_movements_pct:>6.2f}% "
                f"{entry.departure_metar_2h_coverage_pct:>7.2f}% "
                f"{entry.arrival_metar_2h_coverage_pct:>7.2f}%  {name_label}"
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class AuxiliaryIngestionResult:
    """In-memory and optional persisted outputs of M1-02 auxiliary ingestion."""

    metar_df: pl.DataFrame
    aerodromes_df: pl.DataFrame
    holidays_df: pl.DataFrame
    report: AuxiliaryIngestionReport
    metar_parquet_path: Path | None = None
    aerodromes_parquet_path: Path | None = None
    holidays_parquet_path: Path | None = None
    coverage_report_path: Path | None = None


def _strip_bom_headers(df: pl.DataFrame) -> pl.DataFrame:
    bom_rename = {col: col.lstrip("\ufeff") for col in df.columns if col.startswith("\ufeff")}
    return df.rename(bom_rename) if bom_rename else df


def _clean_optional_str(col_name: str, *, upper: bool = False) -> pl.Expr:
    expr = pl.col(col_name).cast(pl.String).str.strip_chars()
    if upper:
        expr = expr.str.to_uppercase()
    return pl.when(expr == "").then(pl.lit(None, dtype=pl.String)).otherwise(expr)


def _clean_metar_token_str(col_name: str, *, upper: bool = True) -> pl.Expr:
    """Strip whitespace first, uppercase if requested, and map ``''`` / ``'M'`` to null."""
    expr = pl.col(col_name).cast(pl.String).str.strip_chars()
    if upper:
        expr = expr.str.to_uppercase()
    return (
        pl.when(expr.is_in(list(METAR_MISSING_TOKENS)))
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(expr)
    )


def _clean_metar_float(
    col_name: str,
    *,
    allow_trace_zero: bool = False,
    min_value: float | None = None,
) -> pl.Expr:
    cleaned = pl.col(col_name).cast(pl.String).str.strip_chars().str.to_uppercase()
    if allow_trace_zero:
        numeric = (
            pl.when(cleaned == "T")
            .then(pl.lit(0.0, dtype=pl.Float64))
            .when(cleaned.is_in(list(METAR_MISSING_TOKENS)))
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(cleaned.cast(pl.Float64, strict=False))
        )
    else:
        numeric = (
            pl.when(cleaned.is_in(list(METAR_MISSING_TOKENS)))
            .then(pl.lit(None, dtype=pl.Float64))
            .otherwise(cleaned.cast(pl.Float64, strict=False))
        )
    if min_value is not None:
        return pl.when(numeric < min_value).then(pl.lit(None, dtype=pl.Float64)).otherwise(numeric)
    return numeric


def _parse_metar_valid_utc(col_name: str) -> pl.Expr:
    cleaned = _clean_optional_str(col_name)
    parsed = pl.coalesce(
        cleaned.str.to_datetime("%Y-%m-%d %H:%M", time_unit="us", strict=False),
        cleaned.str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us", strict=False),
    )
    return parsed.dt.replace_time_zone("UTC")


def _write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    df.rechunk().write_parquet(tmp_path)
    os.replace(tmp_path, path)


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


def _pct(numerator: int, denominator: int) -> float:
    return round((numerator / denominator) * 100.0, 4) if denominator > 0 else 0.0


def ingest_aerodromes(airports_csv: Path) -> pl.DataFrame:
    """Ingest Brazilian aerodromes (``iso_country == 'BR'``) from OurAirports ``airports.csv``.

    Resolves ``canonical_icao`` deterministically as ``coalesce(icao_code, gps_code, ident)``
    and sorts rows by ``(canonical_icao, ident, airport_id)``.
    """
    if not airports_csv.is_file():
        raise MissingSourceFilesError([str(airports_csv)])

    raw = _strip_bom_headers(
        pl.read_csv(
            airports_csv,
            infer_schema_length=0,
            null_values=[""],
            encoding="utf8",
        )
    )
    missing_cols = [col for col in REQUIRED_OURAIRPORTS_COLUMNS if col not in raw.columns]
    if missing_cols:
        joined = ", ".join(missing_cols)
        raise ValueError(f"OurAirports CSV {airports_csv} is missing expected column(s): {joined}")

    cleaned = raw.with_columns(
        _clean_optional_str("id").cast(pl.Int64, strict=False).alias("airport_id"),
        _clean_optional_str("ident", upper=True).alias("ident"),
        _clean_optional_str("icao_code", upper=True).alias("icao_code"),
        _clean_optional_str("gps_code", upper=True).alias("gps_code"),
        _clean_optional_str("iata_code", upper=True).alias("iata_code"),
        _clean_optional_str("type").alias("airport_type"),
        _clean_optional_str("name").alias("name"),
        _clean_optional_str("latitude_deg").cast(pl.Float64, strict=False).alias("latitude_deg"),
        _clean_optional_str("longitude_deg").cast(pl.Float64, strict=False).alias("longitude_deg"),
        _clean_optional_str("elevation_ft").cast(pl.Float64, strict=False).alias("elevation_ft"),
        _clean_optional_str("iso_country", upper=True).alias("iso_country"),
        _clean_optional_str("iso_region", upper=True).alias("iso_region"),
        _clean_optional_str("municipality").alias("municipality"),
        (_clean_optional_str("scheduled_service").str.to_lowercase() == "yes")
        .fill_null(False)
        .alias("scheduled_service"),
    ).filter((pl.col("iso_country") == "BR") & pl.col("ident").is_not_null())

    return (
        cleaned.with_columns(
            pl.coalesce(
                pl.col("icao_code"),
                pl.col("gps_code"),
                pl.col("ident"),
            ).alias("canonical_icao")
        )
        .select(list(AERODROMES_BASE_COLUMNS))
        .sort(["canonical_icao", "ident", "airport_id"], nulls_last=True)
    )


def build_aerodrome_code_lookup(aerodromes_df: pl.DataFrame) -> dict[str, AerodromeMatch]:
    """Build a deterministic aerodrome lookup with priority ``icao_code -> gps_code -> ident``.

    This ensures both standard ICAO identifiers and OurAirports rows whose
    Brazilian ICAO appears in ``icao_code``/``gps_code`` rather than ``ident``
    (e.g., ``SBVC`` with ``ident='BR-0569'``) resolve to the exact same
    canonical aerodrome record.
    """
    lookup: dict[str, AerodromeMatch] = {}
    rows = aerodromes_df.sort(["canonical_icao", "ident", "airport_id"], nulls_last=True).iter_rows(
        named=True
    )
    materialized = list(rows)

    for priority_col in ("icao_code", "gps_code", "ident"):
        for row in materialized:
            code = row[priority_col]
            if not code or code in lookup:
                continue
            lookup[str(code)] = AerodromeMatch(
                airport_id=int(row["airport_id"]),
                canonical_icao=str(row["canonical_icao"]),
                ident=str(row["ident"]),
                name=str(row["name"] or ""),
                iso_region=str(row["iso_region"]) if row["iso_region"] is not None else None,
                municipality=str(row["municipality"]) if row["municipality"] is not None else None,
                matched_on=priority_col,
            )
    return lookup


def enrich_aerodromes_with_metar(
    aerodromes_df: pl.DataFrame,
    metar_df: pl.DataFrame,
) -> pl.DataFrame:
    """Attach METAR station availability and observation counts onto ``aerodromes_df``."""
    base_df = aerodromes_df.select(list(AERODROMES_BASE_COLUMNS))
    if metar_df.height == 0:
        return base_df.with_columns(
            pl.lit(False).alias("has_metar_station"),
            pl.lit(None, dtype=pl.String).alias("metar_station_id"),
            pl.lit(0, dtype=pl.Int64).alias("metar_observation_count"),
        ).select(list(AERODROMES_OUTPUT_COLUMNS))

    station_stats = metar_df.group_by("aerodrome_icao").agg(
        pl.col("station_id").sort().first().alias("metar_station_id"),
        pl.len().cast(pl.Int64).alias("metar_observation_count"),
    )

    return (
        base_df.join(
            station_stats,
            left_on="canonical_icao",
            right_on="aerodrome_icao",
            how="left",
        )
        .with_columns(
            pl.col("metar_station_id").is_not_null().alias("has_metar_station"),
            pl.col("metar_observation_count").fill_null(0).cast(pl.Int64),
        )
        .select(list(AERODROMES_OUTPUT_COLUMNS))
        .sort(["canonical_icao", "ident", "airport_id"], nulls_last=True)
    )


def ingest_holidays(
    *,
    years: Sequence[int] = DEFAULT_HOLIDAY_YEARS,
    holidays_csv: Path | None = None,
) -> tuple[pl.DataFrame, str]:
    """Ingest Brazilian statutory holidays from the pinned ``holidays`` library or a CSV fixture.

    Args:
        years: Calendar years to materialize when loading from the pinned
            ``holidays`` library (defaults to ``(2023, 2024, 2025, 2026)``).
        holidays_csv: Optional path to a synthetic/override CSV with columns
            ``(date, name, country)``. When ``None``, uses the pinned
            ``holidays`` package matching ``data/manifest.json``.

    Returns:
        Tuple of ``(holidays_df, source_description)``.
    """
    if holidays_csv is not None:
        if not holidays_csv.is_file():
            raise MissingSourceFilesError([str(holidays_csv)])
        raw = _strip_bom_headers(
            pl.read_csv(
                holidays_csv,
                infer_schema_length=0,
                null_values=[""],
                encoding="utf8",
            )
        )
        missing_cols = [col for col in ("date", "name", "country") if col not in raw.columns]
        if missing_cols:
            joined = ", ".join(missing_cols)
            raise ValueError(f"Holidays CSV {holidays_csv} is missing expected column(s): {joined}")

        source_label = f"csv:{holidays_csv.name}"
        parsed = raw.with_columns(
            _clean_optional_str("date").str.to_date("%Y-%m-%d", strict=False).alias("holiday_date"),
            _clean_optional_str("name").alias("holiday_name"),
            _clean_optional_str("country", upper=True).alias("country_code"),
        ).filter(
            (pl.col("country_code") == HOLIDAYS_COUNTRY_CODE)
            & pl.col("holiday_date").is_not_null()
            & pl.col("holiday_name").is_not_null()
        )
        deduped = (
            parsed.group_by(["holiday_date", "country_code"])
            .agg(pl.col("holiday_name").unique().sort().str.join("; ").alias("holiday_name"))
            .with_columns(
                pl.col("holiday_date").dt.year().cast(pl.Int32).alias("year"),
                pl.lit(source_label, dtype=pl.String).alias("source"),
            )
            .select(list(HOLIDAYS_OUTPUT_COLUMNS))
            .sort("holiday_date")
        )
        return deduped, source_label

    unique_years = sorted(set(years))
    if not unique_years:
        raise ValueError("years must contain at least one calendar year.")

    pkg_version = importlib.metadata.version(HOLIDAYS_PACKAGE_NAME)
    source_label = f"{HOLIDAYS_PACKAGE_NAME}=={pkg_version}"
    br_holidays = holidays_lib.country_holidays(HOLIDAYS_COUNTRY_CODE, years=unique_years)

    sorted_items = sorted(br_holidays.items(), key=lambda pair: pair[0])
    df = pl.DataFrame(
        {
            "holiday_date": [dt for dt, _ in sorted_items],
            "holiday_name": [str(name).strip() for _, name in sorted_items],
            "country_code": [HOLIDAYS_COUNTRY_CODE for _ in sorted_items],
            "year": [dt.year for dt, _ in sorted_items],
            "source": [source_label for _ in sorted_items],
        },
        schema={
            "holiday_date": pl.Date,
            "holiday_name": pl.String,
            "country_code": pl.String,
            "year": pl.Int32,
            "source": pl.String,
        },
    ).select(list(HOLIDAYS_OUTPUT_COLUMNS))
    return df, source_label


def _read_single_metar_csv(path: Path) -> pl.DataFrame:
    df = _strip_bom_headers(
        pl.read_csv(
            path,
            infer_schema_length=0,
            null_values=[""],
            encoding="utf8",
        )
    )
    missing_cols = [col for col in REQUIRED_METAR_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        joined = ", ".join(missing_cols)
        raise ValueError(f"METAR CSV {path} is missing expected column(s): {joined}")
    return df.select(list(REQUIRED_METAR_RAW_COLUMNS))


def _transform_metar_frame(
    raw_df: pl.DataFrame,
    station_to_icao: dict[str, str],
) -> tuple[pl.DataFrame, int, int]:
    """Normalize METAR fields, compute ``ceiling_ft``, visibility, and ``has_fog_mist``."""
    raw_count = raw_df.height
    if raw_count == 0:
        empty = pl.DataFrame(
            schema={
                "station_id": pl.String,
                "aerodrome_icao": pl.String,
                "valid_utc": pl.Datetime("us", "UTC"),
                "temp_c": pl.Float64,
                "dewpoint_c": pl.Float64,
                "relh_pct": pl.Float64,
                "wind_dir_deg": pl.Float64,
                "wind_speed_kt": pl.Float64,
                "wind_gust_kt": pl.Float64,
                "precip_1h_in": pl.Float64,
                "altimeter_inhg": pl.Float64,
                "visibility_sm": pl.Float64,
                "visibility_m": pl.Float64,
                "skyc1": pl.String,
                "skyc2": pl.String,
                "skyc3": pl.String,
                "skyc4": pl.String,
                "skyl1": pl.Float64,
                "skyl2": pl.Float64,
                "skyl3": pl.Float64,
                "skyl4": pl.Float64,
                "ceiling_ft": pl.Float64,
                "wxcodes": pl.String,
                "has_fog_mist": pl.Boolean,
            }
        )
        return empty, 0, 0

    # Step 1: Strip whitespace from every skyc1..4 column BEFORE missing-token
    # normalization or ceiling computation (critical for trailing-space 'VV ').
    stripped_skyc = [
        pl.col(f"skyc{layer}")
        .cast(pl.String)
        .str.strip_chars()
        .str.to_uppercase()
        .alias(f"skyc{layer}")
        for layer in range(1, 5)
    ]
    df = raw_df.with_columns(stripped_skyc)

    # Step 2: Normalize missing tokens ('', 'M'), map station -> canonical ICAO,
    # parse UTC timestamps, convert numeric measurements with documented units.
    df = df.with_columns(
        _clean_optional_str("station", upper=True).alias("station_id"),
        _parse_metar_valid_utc("valid").alias("valid_utc"),
        ((_clean_metar_float("tmpf") - 32.0) * (5.0 / 9.0)).alias("temp_c"),
        ((_clean_metar_float("dwpf") - 32.0) * (5.0 / 9.0)).alias("dewpoint_c"),
        _clean_metar_float("relh", min_value=0.0).alias("relh_pct"),
        _clean_metar_float("drct", min_value=0.0).alias("wind_dir_deg"),
        _clean_metar_float("sknt", min_value=0.0).alias("wind_speed_kt"),
        _clean_metar_float("gust", min_value=0.0).alias("wind_gust_kt"),
        _clean_metar_float("p01i", allow_trace_zero=True, min_value=0.0).alias("precip_1h_in"),
        _clean_metar_float("alti", min_value=0.0).alias("altimeter_inhg"),
        _clean_metar_float("vsby", min_value=0.0).alias("visibility_sm"),
        *[
            pl.when(pl.col(f"skyc{layer}").is_in(list(METAR_MISSING_TOKENS)))
            .then(pl.lit(None, dtype=pl.String))
            .otherwise(pl.col(f"skyc{layer}"))
            .alias(f"skyc{layer}")
            for layer in range(1, 5)
        ],
        *[
            _clean_metar_float(f"skyl{layer}", min_value=0.0).alias(f"skyl{layer}")
            for layer in range(1, 5)
        ],
        _clean_metar_token_str("wxcodes", upper=True).alias("wxcodes"),
    ).with_columns(
        pl.col("station_id")
        .replace_strict(station_to_icao, default=None, return_dtype=pl.String)
        .alias("aerodrome_icao"),
        (pl.col("visibility_sm") * STATUTE_MILE_TO_METERS).alias("visibility_m"),
        pl.col("wxcodes").str.contains(FOG_MIST_WX_REGEX).fill_null(False).alias("has_fog_mist"),
    )

    # Step 3: Compute ceiling_ft as the lowest valid height among BKN, OVC, and VV
    # across all four cloud layers (skyc1..4 / skyl1..4).
    ceiling_candidates = [
        pl.when(pl.col(f"skyc{layer}").is_in(list(CEILING_SKY_CODES)))
        .then(pl.col(f"skyl{layer}"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        for layer in range(1, 5)
    ]
    df = df.with_columns(pl.min_horizontal(*ceiling_candidates).alias("ceiling_ft"))

    # Filter out rows without a valid Brazilian station mapping or valid UTC timestamp.
    valid_df = df.filter(pl.col("aerodrome_icao").is_not_null() & pl.col("valid_utc").is_not_null())
    dropped_invalid = raw_count - valid_df.height

    # Deterministic deduplication on (aerodrome_icao, valid_utc).
    before_dedup = valid_df.height
    completeness_expr = pl.sum_horizontal(
        [pl.col(col).is_not_null().cast(pl.Int8) for col in _METAR_COMPLETENESS_COLUMNS]
    )
    deduped = (
        valid_df.with_columns((-completeness_expr).alias("_tie_neg_completeness"))
        .sort(
            [
                "aerodrome_icao",
                "valid_utc",
                "_tie_neg_completeness",
                "station_id",
                "ceiling_ft",
                "visibility_sm",
                "temp_c",
                "wxcodes",
            ],
            nulls_last=True,
        )
        .unique(subset=["aerodrome_icao", "valid_utc"], keep="first", maintain_order=True)
        .drop("_tie_neg_completeness")
        .sort(["aerodrome_icao", "valid_utc"], nulls_last=True)
        .select(list(METAR_OUTPUT_COLUMNS))
    )
    deduplicated_rows = before_dedup - deduped.height

    return deduped, dropped_invalid, deduplicated_rows


def ingest_metar_files(
    metar_paths: Sequence[Path],
    aerodromes_df: pl.DataFrame,
    *,
    display_root: Path | None = None,
) -> tuple[pl.DataFrame, MetarIngestionSummary]:
    """Ingest Brazilian IEM ASOS-METAR CSVs and map stations to ICAO aerodromes.

    Non-Brazilian station CSVs (whose stem is not present in the Brazilian
    OurAirports lookup) are excluded deterministically and listed in the summary.
    """
    if not metar_paths:
        raise ValueError("metar_paths must contain at least one METAR CSV file.")

    missing = [str(path) for path in metar_paths if not path.is_file()]
    if missing:
        raise MissingSourceFilesError(missing)

    lookup = build_aerodrome_code_lookup(aerodromes_df)
    station_to_icao = {code: match.canonical_icao for code, match in lookup.items()}

    def _format_path(path: Path) -> str:
        if display_root is not None:
            try:
                return path.resolve().relative_to(display_root.resolve()).as_posix()
            except ValueError:
                pass
        return path.as_posix()

    br_paths: list[Path] = []
    ingested_rel: list[str] = []
    excluded_non_br: list[str] = []

    for path in sorted(metar_paths, key=lambda p: p.name.upper()):
        station_stem = path.stem.strip().upper()
        if station_stem in lookup:
            br_paths.append(path)
            ingested_rel.append(_format_path(path))
        else:
            excluded_non_br.append(_format_path(path))

    if not br_paths:
        raise MissingSourceFilesError(["data/raw/iem_asos_metar/<BR_STATION>.csv"])

    frames = [_read_single_metar_csv(path) for path in br_paths]
    raw_df = pl.concat(frames, how="vertical")
    metar_df, dropped_invalid, deduplicated_rows = _transform_metar_frame(raw_df, station_to_icao)

    # Build per-station mapping summary.
    station_agg = (
        metar_df.group_by(["station_id", "aerodrome_icao"])
        .agg(
            pl.len().alias("observation_count"),
            pl.col("ceiling_ft").is_not_null().sum().alias("ceiling_non_null_count"),
            (pl.col("skyc1") == "VV").fill_null(False).sum().alias("vv_count"),
            pl.col("has_fog_mist").sum().alias("fog_mist_count"),
        )
        .sort(["aerodrome_icao", "station_id"])
    )

    mappings: list[StationMappingEntry] = []
    for row in station_agg.iter_rows(named=True):
        station_id = str(row["station_id"])
        aerodrome_icao = str(row["aerodrome_icao"])
        match = lookup.get(station_id) or lookup.get(aerodrome_icao)
        mappings.append(
            StationMappingEntry(
                station_id=station_id,
                aerodrome_icao=aerodrome_icao,
                ourairports_ident=match.ident if match is not None else aerodrome_icao,
                airport_name=match.name if match is not None else "",
                matched_on=match.matched_on if match is not None else "unknown",
                observation_count=int(row["observation_count"]),
                ceiling_non_null_count=int(row["ceiling_non_null_count"]),
                vv_count=int(row["vv_count"]),
                fog_mist_count=int(row["fog_mist_count"]),
            )
        )

    ceiling_non_null_count = int(metar_df["ceiling_ft"].is_not_null().sum())
    skyc1_vv_count = int((metar_df["skyc1"] == "VV").fill_null(False).sum())
    fog_mist_row_count = int(metar_df["has_fog_mist"].sum())
    visibility_non_null_count = int(metar_df["visibility_sm"].is_not_null().sum())

    summary = MetarIngestionSummary(
        ingested_files=tuple(ingested_rel),
        excluded_non_br_files=tuple(excluded_non_br),
        raw_row_count=raw_df.height,
        dropped_invalid_rows=dropped_invalid,
        deduplicated_rows=deduplicated_rows,
        final_row_count=metar_df.height,
        ceiling_non_null_count=ceiling_non_null_count,
        skyc1_vv_count=skyc1_vv_count,
        fog_mist_row_count=fog_mist_row_count,
        visibility_non_null_count=visibility_non_null_count,
        station_mappings=tuple(mappings),
    )
    return metar_df, summary


def compute_metar_scheduled_coverage(
    scheduled_df: pl.DataFrame,
    metar_df: pl.DataFrame,
    aerodromes_df: pl.DataFrame,
) -> MetarCoverageReport:
    """Compute station-level and causal T-2 h scheduled-flight METAR coverage per airport.

    Evaluates coverage strictly over ``scheduled_df`` (which includes
    ``CANCELADO`` flights and excludes post-cutoff actual outcomes) using the
    causal cutoff ``cutoff_utc = dep_sched_utc - 2h`` and backward as-of join
    ``tolerance="2h"``.
    """
    required_sched = ("origin_icao", "dest_icao", "dep_sched_utc")
    missing_sched = [col for col in required_sched if col not in scheduled_df.columns]
    if missing_sched:
        raise ValueError(f"scheduled_df is missing required column(s): {', '.join(missing_sched)}")

    lookup = build_aerodrome_code_lookup(aerodromes_df)
    code_to_canonical = {code: match.canonical_icao for code, match in lookup.items()}

    # Build canonical METAR station stats.
    metar_station_by_canonical: dict[str, tuple[str, int]] = {}
    if metar_df.height > 0:
        for row in (
            metar_df.group_by("aerodrome_icao")
            .agg(
                pl.col("station_id").sort().first().alias("station_id"),
                pl.len().alias("obs_count"),
            )
            .iter_rows(named=True)
        ):
            metar_station_by_canonical[str(row["aerodrome_icao"])] = (
                str(row["station_id"]),
                int(row["obs_count"]),
            )

    total_flights = scheduled_df.height
    if total_flights == 0:
        return MetarCoverageReport(
            total_scheduled_flights=0,
            unique_scheduled_airports=0,
            scheduled_airports_with_metar=0,
            scheduled_airports_without_metar=0,
            metar_stations_total=len(metar_station_by_canonical),
            metar_stations_mapped_to_scheduled_airports=0,
            metar_stations_without_scheduled_flights=tuple(sorted(metar_station_by_canonical)),
            origin_station_covered_flights=0,
            origin_station_coverage_pct=0.0,
            dest_station_covered_flights=0,
            dest_station_coverage_pct=0.0,
            both_station_covered_flights=0,
            both_station_coverage_pct=0.0,
            origin_metar_2h_covered_flights=0,
            origin_metar_2h_coverage_pct=0.0,
            dest_metar_2h_covered_flights=0,
            dest_metar_2h_coverage_pct=0.0,
            both_metar_2h_covered_flights=0,
            both_metar_2h_coverage_pct=0.0,
            per_airport=(),
        )

    metar_canonical_list = sorted(metar_station_by_canonical.keys())

    # Resolve scheduled origin/dest codes to canonical ICAO and compute cutoff_utc.
    flights = (
        scheduled_df.select(["origin_icao", "dest_icao", "dep_sched_utc"])
        .with_row_index("_row_id")
        .with_columns(
            pl.col("origin_icao")
            .replace_strict(
                code_to_canonical,
                default=pl.col("origin_icao"),
                return_dtype=pl.String,
            )
            .alias("origin_canonical"),
            pl.col("dest_icao")
            .replace_strict(
                code_to_canonical,
                default=pl.col("dest_icao"),
                return_dtype=pl.String,
            )
            .alias("dest_canonical"),
            pl.col("dep_sched_utc").dt.offset_by(CAUSAL_CUTOFF_OFFSET).alias("cutoff_utc"),
        )
        .with_columns(
            pl.col("origin_canonical").is_in(metar_canonical_list).alias("orig_has_station"),
            pl.col("dest_canonical").is_in(metar_canonical_list).alias("dest_has_station"),
        )
    )

    # Causal backward as-of join at cutoff_utc with tolerance="2h" for origin and destination.
    if metar_df.height > 0:
        metar_ts = metar_df.select(["aerodrome_icao", "valid_utc"]).sort(
            ["aerodrome_icao", "valid_utc"]
        )
        orig_joined = (
            flights.select(["_row_id", "origin_canonical", "cutoff_utc"])
            .sort(["origin_canonical", "cutoff_utc"])
            .join_asof(
                metar_ts,
                left_on="cutoff_utc",
                right_on="valid_utc",
                by_left="origin_canonical",
                by_right="aerodrome_icao",
                strategy="backward",
                tolerance=METAR_ASOF_TOLERANCE,
                check_sortedness=False,
            )
            .select(
                "_row_id",
                pl.col("valid_utc").is_not_null().alias("orig_has_metar_2h"),
            )
        )
        dest_joined = (
            flights.select(["_row_id", "dest_canonical", "cutoff_utc"])
            .sort(["dest_canonical", "cutoff_utc"])
            .join_asof(
                metar_ts,
                left_on="cutoff_utc",
                right_on="valid_utc",
                by_left="dest_canonical",
                by_right="aerodrome_icao",
                strategy="backward",
                tolerance=METAR_ASOF_TOLERANCE,
                check_sortedness=False,
            )
            .select(
                "_row_id",
                pl.col("valid_utc").is_not_null().alias("dest_has_metar_2h"),
            )
        )
        flights = flights.join(orig_joined, on="_row_id", how="left").join(
            dest_joined, on="_row_id", how="left"
        )
    else:
        flights = flights.with_columns(
            pl.lit(False).alias("orig_has_metar_2h"),
            pl.lit(False).alias("dest_has_metar_2h"),
        )

    # Aggregate flight-level coverage.
    orig_station_cov = int(flights["orig_has_station"].sum())
    dest_station_cov = int(flights["dest_has_station"].sum())
    both_station_cov = int((flights["orig_has_station"] & flights["dest_has_station"]).sum())

    orig_2h_cov = int(flights["orig_has_metar_2h"].sum())
    dest_2h_cov = int(flights["dest_has_metar_2h"].sum())
    both_2h_cov = int((flights["orig_has_metar_2h"] & flights["dest_has_metar_2h"]).sum())

    # Per-airport scheduled departures & arrivals breakdown.
    dep_stats = flights.group_by("origin_icao").agg(
        pl.len().alias("scheduled_departures"),
        pl.col("orig_has_metar_2h").sum().alias("departures_with_metar_2h"),
    )
    arr_stats = flights.group_by("dest_icao").agg(
        pl.len().alias("scheduled_arrivals"),
        pl.col("dest_has_metar_2h").sum().alias("arrivals_with_metar_2h"),
    )

    dep_map: dict[str, tuple[int, int]] = {
        str(r["origin_icao"]): (int(r["scheduled_departures"]), int(r["departures_with_metar_2h"]))
        for r in dep_stats.iter_rows(named=True)
    }
    arr_map: dict[str, tuple[int, int]] = {
        str(r["dest_icao"]): (int(r["scheduled_arrivals"]), int(r["arrivals_with_metar_2h"]))
        for r in arr_stats.iter_rows(named=True)
    }

    all_scheduled_icaos = sorted(set(dep_map.keys()) | set(arr_map.keys()))
    total_movements = total_flights * 2

    per_airport: list[AirportCoverageEntry] = []
    scheduled_canonical_with_metar: set[str] = set()
    airports_with_metar = 0

    for icao in all_scheduled_icaos:
        sched_dep, dep_2h = dep_map.get(icao, (0, 0))
        sched_arr, arr_2h = arr_map.get(icao, (0, 0))
        movements = sched_dep + sched_arr

        match = lookup.get(icao)
        canonical = match.canonical_icao if match is not None else icao
        metar_info = metar_station_by_canonical.get(canonical)
        has_station = metar_info is not None
        if has_station:
            airports_with_metar += 1
            scheduled_canonical_with_metar.add(canonical)

        per_airport.append(
            AirportCoverageEntry(
                aerodrome_icao=icao,
                canonical_icao=canonical,
                ourairports_ident=match.ident if match is not None else None,
                airport_name=match.name if match is not None else None,
                iso_region=match.iso_region if match is not None else None,
                municipality=match.municipality if match is not None else None,
                has_metar_station=has_station,
                metar_station_id=metar_info[0] if metar_info is not None else None,
                metar_observation_count=metar_info[1] if metar_info is not None else 0,
                scheduled_departures=sched_dep,
                scheduled_arrivals=sched_arr,
                total_scheduled_movements=movements,
                share_of_scheduled_movements_pct=_pct(movements, total_movements),
                departures_with_metar_2h=dep_2h,
                departure_metar_2h_coverage_pct=_pct(dep_2h, sched_dep),
                arrivals_with_metar_2h=arr_2h,
                arrival_metar_2h_coverage_pct=_pct(arr_2h, sched_arr),
            )
        )

    per_airport.sort(key=lambda e: (-e.total_scheduled_movements, e.aerodrome_icao))

    unused_metar_stations = tuple(
        sorted(
            station_id
            for canonical, (station_id, _) in metar_station_by_canonical.items()
            if canonical not in scheduled_canonical_with_metar
        )
    )

    return MetarCoverageReport(
        total_scheduled_flights=total_flights,
        unique_scheduled_airports=len(all_scheduled_icaos),
        scheduled_airports_with_metar=airports_with_metar,
        scheduled_airports_without_metar=len(all_scheduled_icaos) - airports_with_metar,
        metar_stations_total=len(metar_station_by_canonical),
        metar_stations_mapped_to_scheduled_airports=len(scheduled_canonical_with_metar),
        metar_stations_without_scheduled_flights=unused_metar_stations,
        origin_station_covered_flights=orig_station_cov,
        origin_station_coverage_pct=_pct(orig_station_cov, total_flights),
        dest_station_covered_flights=dest_station_cov,
        dest_station_coverage_pct=_pct(dest_station_cov, total_flights),
        both_station_covered_flights=both_station_cov,
        both_station_coverage_pct=_pct(both_station_cov, total_flights),
        origin_metar_2h_covered_flights=orig_2h_cov,
        origin_metar_2h_coverage_pct=_pct(orig_2h_cov, total_flights),
        dest_metar_2h_covered_flights=dest_2h_cov,
        dest_metar_2h_coverage_pct=_pct(dest_2h_cov, total_flights),
        both_metar_2h_covered_flights=both_2h_cov,
        both_metar_2h_coverage_pct=_pct(both_2h_cov, total_flights),
        per_airport=tuple(per_airport),
    )


def ingest_auxiliary_datasets(
    repo_root: Path,
    *,
    output_dir: Path | None = None,
    scheduled_df: pl.DataFrame | None = None,
    scheduled_parquet_path: Path | None = None,
    holidays_csv: Path | None = None,
    holiday_years: Sequence[int] = DEFAULT_HOLIDAY_YEARS,
    write_outputs: bool = True,
) -> AuxiliaryIngestionResult:
    """Ingest Brazilian METAR, OurAirports aerodromes, and holidays under ``repo_root``.

    Args:
        repo_root: Repository (or synthetic fixture) root containing ``data/raw/``.
        output_dir: Destination directory for Parquet and JSON outputs
            (defaults to ``<repo_root>/data/interim``).
        scheduled_df: Optional pre-loaded ``vra_scheduled`` DataFrame for computing
            per-airport scheduled-flight coverage.
        scheduled_parquet_path: Optional path to ``vra_scheduled.parquet``; when
            neither ``scheduled_df`` nor ``scheduled_parquet_path`` is supplied,
            automatically loads ``<target_dir>/vra_scheduled.parquet`` if present.
        holidays_csv: Optional holiday CSV path (for synthetic M0-09 fixtures);
            defaults to the pinned ``holidays`` library.
        holiday_years: Calendar years for the pinned ``holidays`` library.
        write_outputs: Whether to atomically persist all Parquet and JSON outputs.

    Returns:
        :class:`AuxiliaryIngestionResult` with DataFrames, report, and output paths.
    """
    root = repo_root.resolve()
    target_dir = output_dir.resolve() if output_dir is not None else root / "data" / "interim"

    airports_path = root / OURAIRPORTS_REL_PATH
    if not airports_path.is_file():
        raise MissingSourceFilesError([OURAIRPORTS_REL_PATH])

    metar_dir = root / "data" / "raw" / "iem_asos_metar"
    metar_paths = sorted(metar_dir.glob("*.csv")) if metar_dir.is_dir() else []
    if not metar_paths:
        raise MissingSourceFilesError(["data/raw/iem_asos_metar/<BR_STATION>.csv"])

    base_aerodromes_df = ingest_aerodromes(airports_path)
    metar_df, metar_summary = ingest_metar_files(
        metar_paths,
        base_aerodromes_df,
        display_root=root,
    )
    aerodromes_df = enrich_aerodromes_with_metar(base_aerodromes_df, metar_df)
    holidays_df, holidays_source = ingest_holidays(
        years=holiday_years,
        holidays_csv=holidays_csv,
    )

    resolved_scheduled_df = scheduled_df
    if resolved_scheduled_df is None:
        candidate_sched = (
            scheduled_parquet_path.resolve()
            if scheduled_parquet_path is not None
            else target_dir / VRA_SCHEDULED_FILENAME
        )
        if scheduled_parquet_path is not None and not candidate_sched.is_file():
            raise MissingSourceFilesError([str(scheduled_parquet_path)])
        if candidate_sched.is_file():
            resolved_scheduled_df = pl.read_parquet(candidate_sched)

    coverage_report = (
        compute_metar_scheduled_coverage(resolved_scheduled_df, metar_df, aerodromes_df)
        if resolved_scheduled_df is not None
        else None
    )

    metar_hash = compute_dataframe_content_hash(metar_df)
    aerodromes_hash = compute_dataframe_content_hash(aerodromes_df)
    holidays_hash = compute_dataframe_content_hash(holidays_df)

    report = AuxiliaryIngestionReport(
        airports_file=OURAIRPORTS_REL_PATH,
        holidays_source=holidays_source,
        holiday_count=holidays_df.height,
        aerodrome_count=aerodromes_df.height,
        documented_units=dict(DOCUMENTED_UNITS),
        metar=metar_summary,
        coverage=coverage_report,
        metar_content_hash=metar_hash,
        aerodromes_content_hash=aerodromes_hash,
        holidays_content_hash=holidays_hash,
    )

    if not write_outputs:
        return AuxiliaryIngestionResult(
            metar_df=metar_df,
            aerodromes_df=aerodromes_df,
            holidays_df=holidays_df,
            report=report,
        )

    metar_path = target_dir / METAR_BR_FILENAME
    aerodromes_path = target_dir / AERODROMES_BR_FILENAME
    holidays_path = target_dir / HOLIDAYS_BR_FILENAME
    coverage_path = target_dir / METAR_COVERAGE_REPORT_FILENAME

    _write_parquet_atomic(metar_df, metar_path)
    _write_parquet_atomic(aerodromes_df, aerodromes_path)
    _write_parquet_atomic(holidays_df, holidays_path)
    _write_json_atomic(report.to_dict(), coverage_path)

    return AuxiliaryIngestionResult(
        metar_df=metar_df,
        aerodromes_df=aerodromes_df,
        holidays_df=holidays_df,
        report=report,
        metar_parquet_path=metar_path,
        aerodromes_parquet_path=aerodromes_path,
        holidays_parquet_path=holidays_path,
        coverage_report_path=coverage_path,
    )
