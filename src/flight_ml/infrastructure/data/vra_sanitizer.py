"""Deterministic Polars sanitization for ANAC VRA monthly flight tables.

Produces two canonical, deterministically ordered Parquet tables from the raw
semicolon-delimited ANAC VRA CSVs and OurAirports ``airports.csv``:

1. ``vra_clean.parquet`` — Clean operated domestic population for ML modeling
   and target computation:
   - ``Código Tipo Linha == 'N'`` (domestic regular passenger)
   - Origin and destination in Brazil via OurAirports (``iso_country == 'BR'``)
   - ``Código DI == '0'`` (regular scheduled stage)
   - ``Situação Voo == 'REALIZADO'``
   - Non-null scheduled and actual departure/arrival timestamps and key fields
   - ``dep_delay_min`` in ``[-120, +2880]`` (inclusive)
   - ``arr_delay_min`` in ``[-120, +2880]`` (inclusive)
   - ``dur_act_min`` in ``[10, 720]`` (inclusive)
   - Deterministic deduplication on ``DEDUP_KEY_COLUMNS``

2. ``vra_scheduled.parquet`` — Full scheduled domestic population (including
   ``CANCELADO`` flights) for blind replay, backup flight search, and causal
   historical cancellation rates:
   - ``Código Tipo Linha == 'N'``
   - Origin and destination in Brazil via OurAirports (``iso_country == 'BR'``)
   - ``Código DI == '0'``
   - ``Situação Voo`` in ``{'REALIZADO', 'CANCELADO'}``
   - Non-null scheduled departure/arrival timestamps and key fields
   - Deterministic deduplication on ``DEDUP_KEY_COLUMNS`` with ``REALIZADO``
     taking precedence over ``CANCELADO`` (resolving audited collisions)
   - Intentionally excludes post-cutoff actual delay/duration filters and
     actual delay columns to prevent hindsight bias.

Timezone conversion:
    All BRT timestamps are converted to UTC uniformly with ``+3 h`` through the
    single function :func:`brt_to_utc` (Brazil abolished DST in 2019).

Deduplication key and tie-break rule:
    - **Key:** ``(airline_icao, flight_number, origin_icao, dest_icao, dep_sched_utc)``
    - **Tie-break (strictly content-based, invariant to input row order):**
      1. ``REALIZADO`` (rank 0) beats ``CANCELADO`` (rank 1).
      2. Rows whose ``dep_delay_min``, ``arr_delay_min``, and ``dur_act_min``
         fall inside all numeric sanity bounds (rank 0) beat out-of-range or
         missing-actual rows (rank 1).
      3. Higher non-null metadata completeness count across
         ``(dep_act_utc, arr_act_utc, codeshare, equipment_model, seat_count,
         justification, reference_date)``.
      4. Lexical ascending tie-break (``nulls_last=True``) on
         ``(reference_date, arr_sched_utc, dep_act_utc, arr_act_utc,
         equipment_model, seat_count, codeshare, airline_name)``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from flight_ml.infrastructure.data.manifest import (
    EXPECTED_VRA_MONTHS,
    OURAIRPORTS_REL_PATH,
    MissingSourceFilesError,
    load_brazilian_icao_codes,
    vra_relative_path,
)

VRA_CLEAN_FILENAME = "vra_clean.parquet"
VRA_SCHEDULED_FILENAME = "vra_scheduled.parquet"
VRA_FUNNEL_FILENAME = "vra_sanitization_funnel.json"

ALLOWED_LINE_TYPE = "N"
ALLOWED_DI_CODE = "0"
STATUS_REALIZADO = "REALIZADO"
STATUS_CANCELADO = "CANCELADO"
SCHEDULED_STATUSES: tuple[str, ...] = (STATUS_REALIZADO, STATUS_CANCELADO)

DEP_DELAY_MIN_BOUND = -120
DEP_DELAY_MAX_BOUND = 2880
ARR_DELAY_MIN_BOUND = -120
ARR_DELAY_MAX_BOUND = 2880
DUR_ACT_MIN_BOUND = 10
DUR_ACT_MAX_BOUND = 720

BRT_TO_UTC_OFFSET = "3h"

DEDUP_KEY_COLUMNS: tuple[str, ...] = (
    "airline_icao",
    "flight_number",
    "origin_icao",
    "dest_icao",
    "dep_sched_utc",
)

SORT_ORDER_COLUMNS: tuple[str, ...] = (
    "dep_sched_utc",
    "airline_icao",
    "flight_number",
    "origin_icao",
    "dest_icao",
)

DEDUP_TIE_BREAK_RULE = (
    "1) flight_status: REALIZADO beats CANCELADO; "
    "2) numeric range validity: in-range dep_delay/arr_delay/dur_act beats out-of-range/null; "
    "3) metadata completeness: higher non-null count across "
    "(dep_act_utc, arr_act_utc, codeshare, equipment_model, seat_count, justification, "
    "reference_date); "
    "4) lexical ascending (nulls last) on "
    "(reference_date, arr_sched_utc, dep_act_utc, arr_act_utc, equipment_model, "
    "seat_count, codeshare, airline_name)."
)

RAW_TO_CANONICAL_COLUMNS: dict[str, str] = {
    "Sigla ICAO Empresa Aérea": "airline_icao",
    "Empresa Aérea": "airline_name",
    "Número Voo": "flight_number",
    "Código DI": "di_code",
    "Código Tipo Linha": "line_type",
    "Modelo Equipamento": "equipment_model",
    "Número de Assentos": "seat_count_raw",
    "Sigla ICAO Aeroporto Origem": "origin_icao",
    "Descrição Aeroporto Origem": "origin_description",
    "Partida Prevista": "dep_sched_raw",
    "Partida Real": "dep_act_raw",
    "Sigla ICAO Aeroporto Destino": "dest_icao",
    "Descrição Aeroporto Destino": "dest_description",
    "Chegada Prevista": "arr_sched_raw",
    "Chegada Real": "arr_act_raw",
    "Situação Voo": "flight_status",
    "Justificativa": "justification",
    "Referência": "reference_raw",
    "Situação Partida": "dep_status",
    "Situação Chegada": "arr_status",
    "Codeshare": "codeshare",
}

CLEAN_OUTPUT_COLUMNS: tuple[str, ...] = (
    "flight_key",
    "airline_icao",
    "airline_name",
    "flight_number",
    "di_code",
    "line_type",
    "equipment_model",
    "seat_count",
    "origin_icao",
    "dest_icao",
    "dep_sched_utc",
    "arr_sched_utc",
    "dep_act_utc",
    "arr_act_utc",
    "dur_sched_min",
    "dur_act_min",
    "dep_delay_min",
    "arr_delay_min",
    "reference_date",
    "codeshare",
)

SCHEDULED_OUTPUT_COLUMNS: tuple[str, ...] = (
    "flight_key",
    "airline_icao",
    "airline_name",
    "flight_number",
    "di_code",
    "line_type",
    "equipment_model",
    "seat_count",
    "origin_icao",
    "dest_icao",
    "dep_sched_utc",
    "arr_sched_utc",
    "dur_sched_min",
    "flight_status",
    "is_cancelled",
    "reference_date",
    "codeshare",
)

_METADATA_COMPLETENESS_COLUMNS: tuple[str, ...] = (
    "dep_act_utc",
    "arr_act_utc",
    "codeshare",
    "equipment_model",
    "seat_count",
    "justification",
    "reference_date",
)

_LEXICAL_TIE_BREAK_COLUMNS: tuple[str, ...] = (
    "reference_date",
    "arr_sched_utc",
    "dep_act_utc",
    "arr_act_utc",
    "equipment_model",
    "seat_count",
    "codeshare",
    "airline_name",
)


def brt_to_utc(expr: pl.Expr) -> pl.Expr:
    """Convert a tz-naive BRT Datetime expression to UTC uniformly with ``+3 h``.

    This is the single timezone-conversion function used across all VRA
    timestamp columns (``dep_sched_utc``, ``arr_sched_utc``, ``dep_act_utc``,
    ``arr_act_utc``). Brazil abolished DST in 2019, so BRT is uniformly
    UTC-03:00 across the entire 2023-2026 dataset.
    """
    return expr.cast(pl.Datetime("us")).dt.offset_by(BRT_TO_UTC_OFFSET).dt.replace_time_zone("UTC")


def compute_dataframe_content_hash(df: pl.DataFrame) -> str:
    """Compute a deterministic SHA-256 content hash over a Polars DataFrame.

    Hashes the exact ordered column schema (names and dtypes) together with an
    uncompressed, rechunked Parquet byte stream (with statistics disabled) so
    the digest is invariant to in-memory Arrow chunking and Parquet disk
    round-trips while changing on any schema, row-order, null, or value diff.
    """
    hasher = hashlib.sha256()
    schema_repr = ";".join(f"{name}:{dtype}" for name, dtype in df.schema.items())
    hasher.update(schema_repr.encode("utf-8"))
    hasher.update(b"\n")
    buffer = io.BytesIO()
    df.rechunk().write_parquet(buffer, compression="uncompressed", statistics=False)
    hasher.update(buffer.getvalue())
    return hasher.hexdigest()


@dataclass(frozen=True)
class FunnelStep:
    """Row-count accounting for a single sequential sanitization rule."""

    rule: str
    description: str
    rows_before: int
    rows_after: int
    rows_excluded: int
    pct_excluded_of_before: float
    pct_remaining_of_raw: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "description": self.description,
            "pct_excluded_of_before": self.pct_excluded_of_before,
            "pct_remaining_of_raw": self.pct_remaining_of_raw,
            "rows_after": self.rows_after,
            "rows_before": self.rows_before,
            "rows_excluded": self.rows_excluded,
            "rule": self.rule,
        }


@dataclass(frozen=True)
class VraSanitizationFunnel:
    """Complete per-rule exclusion funnel and content hashes for VRA sanitization."""

    input_files: tuple[str, ...]
    airports_file: str
    brazilian_icao_code_count: int
    dedup_key: tuple[str, ...]
    dedup_tie_break_rule: str
    clean_funnel: tuple[FunnelStep, ...]
    scheduled_funnel: tuple[FunnelStep, ...]
    clean_row_count: int
    scheduled_row_count: int
    scheduled_realized_count: int
    scheduled_cancelled_count: int
    clean_content_hash: str
    scheduled_content_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "airports_file": self.airports_file,
            "brazilian_icao_code_count": self.brazilian_icao_code_count,
            "clean_content_hash": self.clean_content_hash,
            "clean_funnel": [step.to_dict() for step in self.clean_funnel],
            "clean_row_count": self.clean_row_count,
            "dedup_key": list(self.dedup_key),
            "dedup_tie_break_rule": self.dedup_tie_break_rule,
            "input_file_count": len(self.input_files),
            "input_files": list(self.input_files),
            "scheduled_cancelled_count": self.scheduled_cancelled_count,
            "scheduled_content_hash": self.scheduled_content_hash,
            "scheduled_funnel": [step.to_dict() for step in self.scheduled_funnel],
            "scheduled_realized_count": self.scheduled_realized_count,
            "scheduled_row_count": self.scheduled_row_count,
        }

    def format_text(self) -> str:
        """Render a structured human-readable funnel report."""
        lines: list[str] = [
            "=== ANAC VRA Sanitization Funnel (Polars) ===",
            f"Input VRA files: {len(self.input_files)} | Airports file: {self.airports_file} "
            f"({self.brazilian_icao_code_count:,} BR ICAO/ident/GPS codes)",
            f"Dedup key: {', '.join(self.dedup_key)}",
            f"Tie-break rule: {self.dedup_tie_break_rule}",
            "",
            "--- Clean Operated Population (vra_clean) ---",
        ]
        for step in self.clean_funnel:
            lines.append(
                f"  {step.rule:<28} before={step.rows_before:>10,}  "
                f"excluded={step.rows_excluded:>10,} ({step.pct_excluded_of_before:6.2f}%)  "
                f"after={step.rows_after:>10,} ({step.pct_remaining_of_raw:6.2f}% of raw)"
            )
        lines.extend(
            [
                f"  Clean rows: {self.clean_row_count:,} | content_hash={self.clean_content_hash}",
                "",
                "--- Scheduled Population incl. Cancellations (vra_scheduled) ---",
            ]
        )
        for step in self.scheduled_funnel:
            lines.append(
                f"  {step.rule:<28} before={step.rows_before:>10,}  "
                f"excluded={step.rows_excluded:>10,} ({step.pct_excluded_of_before:6.2f}%)  "
                f"after={step.rows_after:>10,} ({step.pct_remaining_of_raw:6.2f}% of raw)"
            )
        lines.append(
            f"  Scheduled rows: {self.scheduled_row_count:,} "
            f"(REALIZADO={self.scheduled_realized_count:,}, "
            f"CANCELADO={self.scheduled_cancelled_count:,}) | "
            f"content_hash={self.scheduled_content_hash}"
        )
        return "\n".join(lines)


@dataclass(frozen=True)
class VraSanitizationResult:
    """In-memory and optional persisted outputs of VRA sanitization."""

    clean_df: pl.DataFrame
    scheduled_df: pl.DataFrame
    funnel: VraSanitizationFunnel
    clean_parquet_path: Path | None = None
    scheduled_parquet_path: Path | None = None
    funnel_json_path: Path | None = None


def _make_funnel_step(
    *,
    rule: str,
    description: str,
    rows_before: int,
    rows_after: int,
    raw_total: int,
) -> FunnelStep:
    excluded = rows_before - rows_after
    pct_before = round((excluded / rows_before) * 100.0, 4) if rows_before > 0 else 0.0
    pct_raw = round((rows_after / raw_total) * 100.0, 4) if raw_total > 0 else 0.0
    return FunnelStep(
        rule=rule,
        description=description,
        rows_before=rows_before,
        rows_after=rows_after,
        rows_excluded=excluded,
        pct_excluded_of_before=pct_before,
        pct_remaining_of_raw=pct_raw,
    )


def _clean_optional_str(col_name: str, *, upper: bool = False) -> pl.Expr:
    expr = pl.col(col_name).cast(pl.String).str.strip_chars()
    if upper:
        expr = expr.str.to_uppercase()
    return pl.when(expr == "").then(pl.lit(None, dtype=pl.String)).otherwise(expr)


def _parse_brt_timestamp(col_name: str) -> pl.Expr:
    cleaned = _clean_optional_str(col_name)
    return pl.coalesce(
        cleaned.str.to_datetime("%d/%m/%Y %H:%M", time_unit="us", strict=False),
        cleaned.str.to_datetime("%d/%m/%Y %H:%M:%S", time_unit="us", strict=False),
        cleaned.str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us", strict=False),
        cleaned.str.to_datetime("%Y-%m-%d %H:%M", time_unit="us", strict=False),
    )


def _parse_reference_date(col_name: str) -> pl.Expr:
    cleaned = _clean_optional_str(col_name)
    return pl.coalesce(
        cleaned.str.to_datetime("%d/%m/%Y %H:%M:%S", time_unit="us", strict=False).dt.date(),
        cleaned.str.to_datetime("%d/%m/%Y %H:%M", time_unit="us", strict=False).dt.date(),
        cleaned.str.to_date("%d/%m/%Y", strict=False),
        cleaned.str.to_date("%Y-%m-%d", strict=False),
    )


def _read_single_vra_csv(path: Path) -> pl.DataFrame:
    df = pl.read_csv(
        path,
        separator=";",
        infer_schema_length=0,
        null_values=[""],
        encoding="utf8",
    )
    # Defensively strip any leading UTF-8 BOM from the first column name.
    bom_rename = {col: col.lstrip("\ufeff") for col in df.columns if col.startswith("\ufeff")}
    if bom_rename:
        df = df.rename(bom_rename)

    missing_cols = [col for col in RAW_TO_CANONICAL_COLUMNS if col not in df.columns]
    if missing_cols:
        joined = ", ".join(missing_cols)
        raise ValueError(f"VRA CSV {path} is missing expected column(s): {joined}")

    return df.select(list(RAW_TO_CANONICAL_COLUMNS.keys())).rename(RAW_TO_CANONICAL_COLUMNS)


def _normalize_raw_vra(raw_df: pl.DataFrame) -> pl.DataFrame:
    """Normalize string fields, convert all BRT timestamps to UTC, and compute delays."""
    normalized = raw_df.with_columns(
        _clean_optional_str("airline_icao", upper=True).alias("airline_icao"),
        _clean_optional_str("airline_name").alias("airline_name"),
        _clean_optional_str("flight_number").alias("flight_number"),
        _clean_optional_str("di_code").alias("di_code"),
        _clean_optional_str("line_type", upper=True).alias("line_type"),
        _clean_optional_str("equipment_model", upper=True).alias("equipment_model"),
        _clean_optional_str("seat_count_raw").cast(pl.Int32, strict=False).alias("seat_count"),
        _clean_optional_str("origin_icao", upper=True).alias("origin_icao"),
        _clean_optional_str("dest_icao", upper=True).alias("dest_icao"),
        brt_to_utc(_parse_brt_timestamp("dep_sched_raw")).alias("dep_sched_utc"),
        brt_to_utc(_parse_brt_timestamp("arr_sched_raw")).alias("arr_sched_utc"),
        brt_to_utc(_parse_brt_timestamp("dep_act_raw")).alias("dep_act_utc"),
        brt_to_utc(_parse_brt_timestamp("arr_act_raw")).alias("arr_act_utc"),
        _clean_optional_str("flight_status", upper=True).alias("flight_status"),
        _clean_optional_str("justification").alias("justification"),
        _parse_reference_date("reference_raw").alias("reference_date"),
        _clean_optional_str("codeshare").alias("codeshare"),
    )

    return normalized.with_columns(
        (pl.col("arr_sched_utc") - pl.col("dep_sched_utc"))
        .dt.total_minutes()
        .alias("dur_sched_min"),
        (pl.col("dep_act_utc") - pl.col("dep_sched_utc")).dt.total_minutes().alias("dep_delay_min"),
        (pl.col("arr_act_utc") - pl.col("arr_sched_utc")).dt.total_minutes().alias("arr_delay_min"),
        (pl.col("arr_act_utc") - pl.col("dep_act_utc")).dt.total_minutes().alias("dur_act_min"),
    )


def _build_flight_key_expr() -> pl.Expr:
    return pl.concat_str(
        [
            pl.col("airline_icao"),
            pl.col("flight_number"),
            pl.col("origin_icao"),
            pl.col("dest_icao"),
            pl.col("dep_sched_utc").dt.strftime("%Y%m%dT%H%MZ"),
        ],
        separator="_",
    ).alias("flight_key")


def _in_numeric_ranges_expr() -> pl.Expr:
    return (
        pl.col("dep_delay_min").is_between(DEP_DELAY_MIN_BOUND, DEP_DELAY_MAX_BOUND, closed="both")
        & pl.col("arr_delay_min").is_between(
            ARR_DELAY_MIN_BOUND, ARR_DELAY_MAX_BOUND, closed="both"
        )
        & pl.col("dur_act_min").is_between(DUR_ACT_MIN_BOUND, DUR_ACT_MAX_BOUND, closed="both")
    )


def _deduplicate_flights(df: pl.DataFrame) -> pl.DataFrame:
    """Deterministically deduplicate rows on ``DEDUP_KEY_COLUMNS`` using content tie-breaks."""
    if df.height == 0:
        return df

    completeness_expr = pl.sum_horizontal(
        [pl.col(col).is_not_null().cast(pl.Int8) for col in _METADATA_COMPLETENESS_COLUMNS]
    )

    ranked = df.with_columns(
        pl.when(pl.col("flight_status") == STATUS_REALIZADO)
        .then(pl.lit(0, dtype=pl.Int8))
        .otherwise(pl.lit(1, dtype=pl.Int8))
        .alias("_tie_status_rank"),
        pl.when(_in_numeric_ranges_expr().fill_null(False))
        .then(pl.lit(0, dtype=pl.Int8))
        .otherwise(pl.lit(1, dtype=pl.Int8))
        .alias("_tie_range_valid_rank"),
        (-completeness_expr).alias("_tie_neg_completeness"),
    )

    sort_cols = [
        *DEDUP_KEY_COLUMNS,
        "_tie_status_rank",
        "_tie_range_valid_rank",
        "_tie_neg_completeness",
        *_LEXICAL_TIE_BREAK_COLUMNS,
    ]

    return (
        ranked.sort(sort_cols, nulls_last=True)
        .unique(subset=list(DEDUP_KEY_COLUMNS), keep="first", maintain_order=True)
        .drop("_tie_status_rank", "_tie_range_valid_rank", "_tie_neg_completeness")
        .sort(list(SORT_ORDER_COLUMNS), nulls_last=True)
    )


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


def sanitize_vra_files(
    vra_paths: Sequence[Path],
    airports_csv: Path,
    *,
    display_root: Path | None = None,
) -> VraSanitizationResult:
    """Sanitize an explicit sequence of raw VRA CSV files with Polars.

    Args:
        vra_paths: One or more semicolon-delimited raw ANAC VRA CSV paths.
        airports_csv: Path to OurAirports ``airports.csv`` for BR filtering.
        display_root: Optional root directory used to format relative paths in
            the emitted funnel metadata.

    Returns:
        :class:`VraSanitizationResult` containing ``clean_df``, ``scheduled_df``,
        and ``funnel`` (with deterministic SHA-256 content hashes).
    """
    if not vra_paths:
        raise ValueError("vra_paths must contain at least one VRA CSV file.")

    missing: list[str] = []
    if not airports_csv.is_file():
        missing.append(str(airports_csv))
    for path in vra_paths:
        if not path.is_file():
            missing.append(str(path))
    if missing:
        raise MissingSourceFilesError(missing)

    br_codes = load_brazilian_icao_codes(airports_csv)
    br_codes_list = sorted(br_codes)

    frames = [_read_single_vra_csv(path) for path in vra_paths]
    raw_df = pl.concat(frames, how="vertical")
    raw_total = raw_df.height

    normalized = _normalize_raw_vra(raw_df)

    # ------------------------------------------------------------------
    # Shared domestic regular-stage scope filters (rules 1..4)
    # ------------------------------------------------------------------
    shared_steps: list[FunnelStep] = [
        _make_funnel_step(
            rule="raw_input",
            description="All raw rows loaded across input VRA CSV files.",
            rows_before=raw_total,
            rows_after=raw_total,
            raw_total=raw_total,
        )
    ]

    before = normalized.height
    df_line = normalized.filter(pl.col("line_type") == ALLOWED_LINE_TYPE)
    shared_steps.append(
        _make_funnel_step(
            rule="line_type_n",
            description="Keep domestic regular passenger flights (Tipo Linha == 'N').",
            rows_before=before,
            rows_after=df_line.height,
            raw_total=raw_total,
        )
    )

    before = df_line.height
    df_br = df_line.filter(
        pl.col("origin_icao").is_in(br_codes_list) & pl.col("dest_icao").is_in(br_codes_list)
    )
    shared_steps.append(
        _make_funnel_step(
            rule="br_airports",
            description="Keep origin and destination aerodromes in Brazil (OurAirports BR).",
            rows_before=before,
            rows_after=df_br.height,
            raw_total=raw_total,
        )
    )

    before = df_br.height
    df_di = df_br.filter(pl.col("di_code") == ALLOWED_DI_CODE)
    shared_steps.append(
        _make_funnel_step(
            rule="di_code_0",
            description="Keep regular scheduled stages (Código DI == '0').",
            rows_before=before,
            rows_after=df_di.height,
            raw_total=raw_total,
        )
    )

    # ------------------------------------------------------------------
    # Branch A: Clean operated flight population (vra_clean)
    # ------------------------------------------------------------------
    clean_steps = list(shared_steps)

    before = df_di.height
    df_clean = df_di.filter(pl.col("flight_status") == STATUS_REALIZADO)
    clean_steps.append(
        _make_funnel_step(
            rule="status_realizado",
            description="Keep operated flights (Situação Voo == 'REALIZADO').",
            rows_before=before,
            rows_after=df_clean.height,
            raw_total=raw_total,
        )
    )

    before = df_clean.height
    df_clean = df_clean.filter(
        pl.col("airline_icao").is_not_null()
        & pl.col("flight_number").is_not_null()
        & pl.col("dep_sched_utc").is_not_null()
        & pl.col("arr_sched_utc").is_not_null()
        & pl.col("dep_act_utc").is_not_null()
        & pl.col("arr_act_utc").is_not_null()
    )
    clean_steps.append(
        _make_funnel_step(
            rule="valid_timestamps",
            description=(
                "Keep rows with non-null key fields and scheduled/actual departure & arrival."
            ),
            rows_before=before,
            rows_after=df_clean.height,
            raw_total=raw_total,
        )
    )

    before = df_clean.height
    df_clean = df_clean.filter(
        pl.col("dep_delay_min").is_between(DEP_DELAY_MIN_BOUND, DEP_DELAY_MAX_BOUND, closed="both")
    )
    clean_steps.append(
        _make_funnel_step(
            rule="dep_delay_range",
            description=(
                f"Keep dep_delay_min within [{DEP_DELAY_MIN_BOUND}, +{DEP_DELAY_MAX_BOUND}]."
            ),
            rows_before=before,
            rows_after=df_clean.height,
            raw_total=raw_total,
        )
    )

    before = df_clean.height
    df_clean = df_clean.filter(
        pl.col("arr_delay_min").is_between(ARR_DELAY_MIN_BOUND, ARR_DELAY_MAX_BOUND, closed="both")
    )
    clean_steps.append(
        _make_funnel_step(
            rule="arr_delay_range",
            description=(
                f"Keep arr_delay_min within [{ARR_DELAY_MIN_BOUND}, +{ARR_DELAY_MAX_BOUND}]."
            ),
            rows_before=before,
            rows_after=df_clean.height,
            raw_total=raw_total,
        )
    )

    before = df_clean.height
    df_clean = df_clean.filter(
        pl.col("dur_act_min").is_between(DUR_ACT_MIN_BOUND, DUR_ACT_MAX_BOUND, closed="both")
    )
    clean_steps.append(
        _make_funnel_step(
            rule="dur_act_range",
            description=f"Keep dur_act_min within [{DUR_ACT_MIN_BOUND}, {DUR_ACT_MAX_BOUND}].",
            rows_before=before,
            rows_after=df_clean.height,
            raw_total=raw_total,
        )
    )

    before = df_clean.height
    df_clean = _deduplicate_flights(df_clean)
    clean_steps.append(
        _make_funnel_step(
            rule="deduplicated",
            description=(
                "Deterministically deduplicate on "
                "(airline_icao, flight_number, origin_icao, dest_icao, dep_sched_utc)."
            ),
            rows_before=before,
            rows_after=df_clean.height,
            raw_total=raw_total,
        )
    )

    clean_out = df_clean.with_columns(_build_flight_key_expr()).select(list(CLEAN_OUTPUT_COLUMNS))

    # ------------------------------------------------------------------
    # Branch B: Scheduled population including cancellations (vra_scheduled)
    # ------------------------------------------------------------------
    scheduled_steps = list(shared_steps)

    before = df_di.height
    df_sched = df_di.filter(pl.col("flight_status").is_in(list(SCHEDULED_STATUSES)))
    scheduled_steps.append(
        _make_funnel_step(
            rule="status_scheduled",
            description="Keep scheduled population (Situação Voo in {'REALIZADO', 'CANCELADO'}).",
            rows_before=before,
            rows_after=df_sched.height,
            raw_total=raw_total,
        )
    )

    before = df_sched.height
    df_sched = df_sched.filter(
        pl.col("airline_icao").is_not_null()
        & pl.col("flight_number").is_not_null()
        & pl.col("dep_sched_utc").is_not_null()
        & pl.col("arr_sched_utc").is_not_null()
    )
    scheduled_steps.append(
        _make_funnel_step(
            rule="valid_scheduled_timestamps",
            description="Keep rows with non-null key fields and scheduled departure & arrival.",
            rows_before=before,
            rows_after=df_sched.height,
            raw_total=raw_total,
        )
    )

    before = df_sched.height
    df_sched = _deduplicate_flights(df_sched)
    scheduled_steps.append(
        _make_funnel_step(
            rule="deduplicated",
            description=(
                "Deterministically deduplicate on flight key (REALIZADO beats CANCELADO)."
            ),
            rows_before=before,
            rows_after=df_sched.height,
            raw_total=raw_total,
        )
    )

    scheduled_out = df_sched.with_columns(
        _build_flight_key_expr(),
        (pl.col("flight_status") == STATUS_CANCELADO).alias("is_cancelled"),
    ).select(list(SCHEDULED_OUTPUT_COLUMNS))

    scheduled_cancelled_count = int(scheduled_out.filter(pl.col("is_cancelled")).height)
    scheduled_realized_count = scheduled_out.height - scheduled_cancelled_count

    clean_hash = compute_dataframe_content_hash(clean_out)
    scheduled_hash = compute_dataframe_content_hash(scheduled_out)

    def _format_path(path: Path) -> str:
        if display_root is not None:
            try:
                return path.resolve().relative_to(display_root.resolve()).as_posix()
            except ValueError:
                pass
        return path.as_posix()

    funnel = VraSanitizationFunnel(
        input_files=tuple(_format_path(p) for p in vra_paths),
        airports_file=_format_path(airports_csv),
        brazilian_icao_code_count=len(br_codes),
        dedup_key=DEDUP_KEY_COLUMNS,
        dedup_tie_break_rule=DEDUP_TIE_BREAK_RULE,
        clean_funnel=tuple(clean_steps),
        scheduled_funnel=tuple(scheduled_steps),
        clean_row_count=clean_out.height,
        scheduled_row_count=scheduled_out.height,
        scheduled_realized_count=scheduled_realized_count,
        scheduled_cancelled_count=scheduled_cancelled_count,
        clean_content_hash=clean_hash,
        scheduled_content_hash=scheduled_hash,
    )

    return VraSanitizationResult(
        clean_df=clean_out,
        scheduled_df=scheduled_out,
        funnel=funnel,
    )


def sanitize_vra_dataset(
    repo_root: Path,
    *,
    output_dir: Path | None = None,
    write_outputs: bool = True,
    months: Sequence[tuple[int, int]] = EXPECTED_VRA_MONTHS,
) -> VraSanitizationResult:
    """Sanitize the expected ANAC VRA monthly files under ``repo_root``.

    Args:
        repo_root: Repository (or synthetic fixture) root containing ``data/raw/``.
        output_dir: Destination directory for ``vra_clean.parquet``,
            ``vra_scheduled.parquet``, and ``vra_sanitization_funnel.json``
            (defaults to ``<repo_root>/data/interim``).
        write_outputs: Whether to atomically persist the Parquet tables and
            funnel JSON report to ``output_dir``.
        months: Sequence of ``(year, month)`` tuples to read (defaults to all
            46 expected VRA months Jan/2023-Oct/2026).

    Returns:
        :class:`VraSanitizationResult` including paths to written artifacts when
        ``write_outputs=True``.
    """
    root = repo_root.resolve()
    airports_path = root / OURAIRPORTS_REL_PATH

    missing: list[str] = []
    if not airports_path.is_file():
        missing.append(OURAIRPORTS_REL_PATH)

    vra_paths: list[Path] = []
    for year, month in months:
        rel_path = vra_relative_path(year, month)
        abs_path = root / rel_path
        if not abs_path.is_file():
            missing.append(rel_path)
        else:
            vra_paths.append(abs_path)

    if missing:
        raise MissingSourceFilesError(missing)

    result = sanitize_vra_files(vra_paths, airports_path, display_root=root)

    if not write_outputs:
        return result

    target_dir = output_dir.resolve() if output_dir is not None else root / "data" / "interim"
    clean_path = target_dir / VRA_CLEAN_FILENAME
    scheduled_path = target_dir / VRA_SCHEDULED_FILENAME
    funnel_path = target_dir / VRA_FUNNEL_FILENAME

    _write_parquet_atomic(result.clean_df, clean_path)
    _write_parquet_atomic(result.scheduled_df, scheduled_path)
    _write_json_atomic(result.funnel.to_dict(), funnel_path)

    return VraSanitizationResult(
        clean_df=result.clean_df,
        scheduled_df=result.scheduled_df,
        funnel=result.funnel,
        clean_parquet_path=clean_path,
        scheduled_parquet_path=scheduled_path,
        funnel_json_path=funnel_path,
    )
