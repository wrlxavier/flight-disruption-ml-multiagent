"""Empirical raw-data audit directly over ``data/raw/`` without interim Parquet files.

Reproduces and verifies the raw-data findings cited in ``docs/SCOPE.md`` directly
from the consumed source CSVs so every downstream sanitization fix rests on an
auditable, repeatable measurement:

1. Brazilian METAR ``skyc1 == 'VV '`` trailing-space vertical-visibility records.
2. METAR ``skyc1..4`` / ``skyl1..4`` population counts and how often an operational
   ``BKN`` / ``OVC`` / ``VV`` ceiling exists only above layer 1.
3. Out-of-window scheduled departure records in ``VRA_2026_10.csv`` (including
   ``GLO 7756``, ``SBMO -> SBJP``, ``dep_sched = 2026-11-01 01:00:00``).
4. Cancelled flights across 2023-2025 (36 monthly VRA CSVs), Jan-Oct/2026 (10
   monthly VRA CSVs), and all 46 VRA CSVs combined, confirming 100% nullness of
   ``justificativa``, ``sit_partida``, ``sit_chegada``, ``dep_act``, and ``arr_act``
   and reconciling raw vs. deduplicated counts transparently.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from flight_ml.infrastructure.data.manifest import (
    EXPECTED_VRA_MONTHS,
    OURAIRPORTS_REL_PATH,
    MissingSourceFilesError,
    iem_relative_path,
    load_brazilian_icao_codes,
    vra_relative_path,
)

# v1 empirical references from docs/SCOPE.md (for transparent side-by-side reporting).
V1_REF_METAR_VV_TRAILING_SPACE = 12_843
V1_REF_CANCELLED_2023_2025 = 60_697

_CEILING_CODES: frozenset[str] = frozenset({"BKN", "OVC", "VV"})
_MISSING_METAR_TOKENS: frozenset[str] = frozenset({"", "M"})

# Canonical audit field name -> raw ANAC VRA CSV column name.
CANCELLED_NULL_CHECK_COLUMNS: tuple[tuple[str, str], ...] = (
    ("justificativa", "Justificativa"),
    ("sit_partida", "Situação Partida"),
    ("sit_chegada", "Situação Chegada"),
    ("dep_act", "Partida Real"),
    ("arr_act", "Chegada Real"),
)

FlightKey = tuple[str, str, str, str, str]  # (airline, flight_number, orig, dest, dep_sched_raw)


def _parse_vra_timestamp(raw: str) -> datetime | None:
    """Parse an ANAC VRA scheduled timestamp (BRT naive) into a ``datetime``."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(cleaned, fmt)  # noqa: DTZ007
        except ValueError:
            continue
    return None


@dataclass(frozen=True)
class MetarAuditSummary:
    """Empirical METAR cloud-layer and vertical-visibility audit over Brazilian CSVs."""

    files_scanned: tuple[str, ...]
    excluded_non_br_files: tuple[str, ...]
    total_rows: int
    skyc1_vv_trailing_space_count: int
    skyc1_vv_stripped_count: int
    skyc1_vv_raw_variants: dict[str, int]
    skyc_upper_vv_count: int
    skyc_population: dict[int, int]
    skyl_population: dict[int, int]
    ceiling_any_layer_count: int
    ceiling_layer1_count: int
    ceiling_only_above_layer1_count: int
    ceiling_only_above_layer1_by_first_layer: dict[int, int]
    ceiling_with_valid_skyl_any_count: int
    ceiling_with_valid_skyl_layer1_count: int
    ceiling_with_valid_skyl_only_above_layer1_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "ceiling_any_layer_count": self.ceiling_any_layer_count,
            "ceiling_layer1_count": self.ceiling_layer1_count,
            "ceiling_only_above_layer1_by_first_layer": {
                str(k): v for k, v in sorted(self.ceiling_only_above_layer1_by_first_layer.items())
            },
            "ceiling_only_above_layer1_count": self.ceiling_only_above_layer1_count,
            "ceiling_with_valid_skyl_any_count": self.ceiling_with_valid_skyl_any_count,
            "ceiling_with_valid_skyl_layer1_count": self.ceiling_with_valid_skyl_layer1_count,
            "ceiling_with_valid_skyl_only_above_layer1_count": (
                self.ceiling_with_valid_skyl_only_above_layer1_count
            ),
            "excluded_non_br_file_count": len(self.excluded_non_br_files),
            "excluded_non_br_files": list(self.excluded_non_br_files),
            "file_count": len(self.files_scanned),
            "files_scanned": list(self.files_scanned),
            "skyc1_vv_raw_variants": dict(sorted(self.skyc1_vv_raw_variants.items())),
            "skyc1_vv_stripped_count": self.skyc1_vv_stripped_count,
            "skyc1_vv_trailing_space_count": self.skyc1_vv_trailing_space_count,
            "skyc_population": {str(k): v for k, v in sorted(self.skyc_population.items())},
            "skyc_upper_vv_count": self.skyc_upper_vv_count,
            "skyl_population": {str(k): v for k, v in sorted(self.skyl_population.items())},
            "total_rows": self.total_rows,
            "v1_reference_vv_trailing_space": V1_REF_METAR_VV_TRAILING_SPACE,
        }


@dataclass(frozen=True)
class OutOfWindowRecord:
    """Single VRA row whose ``Partida Prevista`` falls outside its monthly file's calendar month."""

    relative_path: str
    line_number: int
    airline_icao: str
    flight_number: str
    di_code: str
    line_type: str
    origin_icao: str
    dest_icao: str
    dep_sched_raw: str
    dep_sched_iso: str
    reference_raw: str
    flight_status: str
    in_domestic_br_di0_scope: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "airline_icao": self.airline_icao,
            "dep_sched_iso": self.dep_sched_iso,
            "dep_sched_raw": self.dep_sched_raw,
            "dest_icao": self.dest_icao,
            "di_code": self.di_code,
            "flight_number": self.flight_number,
            "flight_status": self.flight_status,
            "in_domestic_br_di0_scope": self.in_domestic_br_di0_scope,
            "line_number": self.line_number,
            "line_type": self.line_type,
            "origin_icao": self.origin_icao,
            "reference_raw": self.reference_raw,
            "relative_path": self.relative_path,
        }


@dataclass(frozen=True)
class VraOutOfWindowAudit:
    """Audit of out-of-window ``Partida Prevista`` rows in ``VRA_2026_10.csv``."""

    file_scanned: str
    expected_year: int
    expected_month: int
    total_rows: int
    all_out_of_window_records: tuple[OutOfWindowRecord, ...]
    in_scope_out_of_window_records: tuple[OutOfWindowRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "all_out_of_window_count": len(self.all_out_of_window_records),
            "all_out_of_window_records": [r.to_dict() for r in self.all_out_of_window_records],
            "expected_month": self.expected_month,
            "expected_year": self.expected_year,
            "file_scanned": self.file_scanned,
            "in_scope_out_of_window_count": len(self.in_scope_out_of_window_records),
            "in_scope_out_of_window_records": [
                r.to_dict() for r in self.in_scope_out_of_window_records
            ],
            "total_rows": self.total_rows,
        }


@dataclass(frozen=True)
class RealizedCancelledCollision:
    """Domestic BR ``DI == '0'`` flight appearing as both ``CANCELADO`` and ``REALIZADO``."""

    airline_icao: str
    flight_number: str
    origin_icao: str
    dest_icao: str
    dep_sched_raw: str
    cancelled_file: str
    cancelled_line: int
    realized_file: str
    realized_line: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "airline_icao": self.airline_icao,
            "cancelled_file": self.cancelled_file,
            "cancelled_line": self.cancelled_line,
            "dep_sched_raw": self.dep_sched_raw,
            "dest_icao": self.dest_icao,
            "flight_number": self.flight_number,
            "origin_icao": self.origin_icao,
            "realized_file": self.realized_file,
            "realized_line": self.realized_line,
        }


@dataclass(frozen=True)
class CancelledNullnessBreakdown:
    """Cancelled-flight counts, deduplication collisions, and 5-field nullness check."""

    label: str
    files_scanned: tuple[str, ...]
    all_cancelled_raw_count: int
    domestic_br_di0_cancelled_raw_count: int
    same_key_cancelled_duplicate_count: int
    realized_cancelled_collisions: tuple[RealizedCancelledCollision, ...]
    domestic_br_di0_cancelled_dedup_count: int
    non_null_counts_all_cancelled: dict[str, int]
    non_null_counts_domestic_br_di0: dict[str, int]

    @property
    def all_five_fields_100pct_null(self) -> bool:
        """Return True when all five checked fields have zero non-null values."""
        return all(v == 0 for v in self.non_null_counts_all_cancelled.values()) and all(
            v == 0 for v in self.non_null_counts_domestic_br_di0.values()
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "all_cancelled_raw_count": self.all_cancelled_raw_count,
            "all_five_fields_100pct_null": self.all_five_fields_100pct_null,
            "domestic_br_di0_cancelled_dedup_count": self.domestic_br_di0_cancelled_dedup_count,
            "domestic_br_di0_cancelled_raw_count": self.domestic_br_di0_cancelled_raw_count,
            "file_count": len(self.files_scanned),
            "files_scanned": list(self.files_scanned),
            "label": self.label,
            "non_null_counts_all_cancelled": dict(
                sorted(self.non_null_counts_all_cancelled.items())
            ),
            "non_null_counts_domestic_br_di0": dict(
                sorted(self.non_null_counts_domestic_br_di0.items())
            ),
            "realized_cancelled_collision_count": len(self.realized_cancelled_collisions),
            "realized_cancelled_collisions": [
                c.to_dict() for c in self.realized_cancelled_collisions
            ],
            "same_key_cancelled_duplicate_count": self.same_key_cancelled_duplicate_count,
        }


@dataclass(frozen=True)
class EmpiricalAuditReport:
    """Complete empirical raw-data audit report over ``data/raw/``."""

    airports_file: str
    brazilian_icao_code_count: int
    metar: MetarAuditSummary
    vra_oct_2026_window: VraOutOfWindowAudit
    cancellations_2023_2025: CancelledNullnessBreakdown
    cancellations_2026: CancelledNullnessBreakdown
    cancellations_all_46: CancelledNullnessBreakdown

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete audit report to a JSON-compatible dictionary."""
        return {
            "airports_file": self.airports_file,
            "brazilian_icao_code_count": self.brazilian_icao_code_count,
            "cancellations_2023_2025": self.cancellations_2023_2025.to_dict(),
            "cancellations_2026": self.cancellations_2026.to_dict(),
            "cancellations_all_46": self.cancellations_all_46.to_dict(),
            "metar": self.metar.to_dict(),
            "vra_oct_2026_window": self.vra_oct_2026_window.to_dict(),
        }

    def format_text(self) -> str:
        """Render a structured human-readable report suitable for ``make audit``."""
        m = self.metar
        oct_w = self.vra_oct_2026_window
        c_23_25 = self.cancellations_2023_2025
        c_26 = self.cancellations_2026
        c_46 = self.cancellations_all_46

        pct_above_all = (
            (m.ceiling_only_above_layer1_count / m.total_rows * 100.0) if m.total_rows else 0.0
        )
        pct_above_ceil = (
            (m.ceiling_only_above_layer1_count / m.ceiling_any_layer_count * 100.0)
            if m.ceiling_any_layer_count
            else 0.0
        )

        lines: list[str] = [
            "=== Empirical Raw-Data Audit (directly over data/raw/) ===",
            f"Reference aerodromes: {self.airports_file} "
            f"({self.brazilian_icao_code_count:,} Brazilian ICAO/ident/GPS codes)",
            "",
            "--- 1. METAR Vertical Visibility ('VV ') & Cloud Layers (skyc1..4 / skyl1..4) ---",
            f"Files scanned: {len(m.files_scanned)} Brazilian METAR CSVs under "
            "data/raw/iem_asos_metar/ "
            f"(excluded {len(m.excluded_non_br_files)} non-Brazilian CSVs)",
            f"Total METAR rows: {m.total_rows:,}",
            f"skyc1 == 'VV ' (exact trailing space): {m.skyc1_vv_trailing_space_count:,} "
            f"(v1 reference: {V1_REF_METAR_VV_TRAILING_SPACE:,})",
            f"skyc1.strip() == 'VV': {m.skyc1_vv_stripped_count:,} "
            f"(raw variants: {dict(sorted(m.skyc1_vv_raw_variants.items()))}; "
            f"upper layers skyc2..4 == 'VV': {m.skyc_upper_vv_count:,})",
            "Population counts (non-empty and != 'M'):",
        ]
        for layer in range(1, 5):
            lines.append(
                f"  Layer {layer}: skyc{layer}={m.skyc_population[layer]:,} | "
                f"skyl{layer}={m.skyl_population[layer]:,}"
            )
        lines.extend(
            [
                "Operational ceilings (BKN / OVC / VV after stripping whitespace):",
                f"  Any layer (1..4):          {m.ceiling_any_layer_count:,} "
                f"(with valid non-M skyl: {m.ceiling_with_valid_skyl_any_count:,})",
                f"  Layer 1 present:           {m.ceiling_layer1_count:,} "
                f"(with valid non-M skyl: {m.ceiling_with_valid_skyl_layer1_count:,})",
                f"  Only above layer 1 (2..4): {m.ceiling_only_above_layer1_count:,} "
                f"({pct_above_ceil:.2f}% of ceilings, {pct_above_all:.2f}% of all rows; "
                f"with valid non-M skyl: {m.ceiling_with_valid_skyl_only_above_layer1_count:,})",
                "    By lowest ceiling layer: "
                f"layer 2={m.ceiling_only_above_layer1_by_first_layer[2]:,}, "
                f"layer 3={m.ceiling_only_above_layer1_by_first_layer[3]:,}, "
                f"layer 4={m.ceiling_only_above_layer1_by_first_layer[4]:,}",
                "",
                "--- 2. Out-of-Window Records in VRA_2026_10.csv ---",
                f"File scanned: 1 file ({oct_w.file_scanned}, {oct_w.total_rows:,} rows)",
                f"Rows with Partida Prevista outside 2026-10: "
                f"{len(oct_w.all_out_of_window_records):,} raw total | "
                f"{len(oct_w.in_scope_out_of_window_records):,} in domestic BR DI='0' scope",
            ]
        )
        for rec in oct_w.in_scope_out_of_window_records:
            lines.append(
                f"  In-scope match: line {rec.line_number:,} -> "
                f"{rec.airline_icao} {rec.flight_number} "
                f"({rec.origin_icao} -> {rec.dest_icao}), "
                f"dep_sched={rec.dep_sched_iso} (raw '{rec.dep_sched_raw}'), "
                f"DI='{rec.di_code}', Tipo Linha='{rec.line_type}', "
                f"status={rec.flight_status}, Referencia='{rec.reference_raw}'"
            )

        lines.extend(
            [
                "",
                "--- 3. Cancelled Flights & 5-Field Nullness Audit ---",
                "Checked fields: justificativa, sit_partida, sit_chegada, dep_act, arr_act",
            ]
        )
        for section in (c_23_25, c_26, c_46):
            first_file = section.files_scanned[0] if section.files_scanned else "none"
            last_file = section.files_scanned[-1] if section.files_scanned else "none"
            lines.append(
                f"  [{section.label}] Files scanned: {len(section.files_scanned)} VRA CSVs "
                f"({first_file} .. {last_file})"
            )
            lines.append(
                f"    All raw CANCELADO rows:                {section.all_cancelled_raw_count:,}"
            )
            ref_note = (
                f" (v1 reference: {V1_REF_CANCELLED_2023_2025:,})"
                if section.label == "2023-2025"
                else ""
            )
            lines.append(
                f"    Domestic BR DI='0' CANCELADO (raw):    "
                f"{section.domestic_br_di0_cancelled_raw_count:,}"
            )
            lines.append(
                f"    Domestic BR DI='0' CANCELADO (dedup):  "
                f"{section.domestic_br_di0_cancelled_dedup_count:,}{ref_note}"
            )
            lines.append(
                f"      Same-key CANCELADO duplicates:       "
                f"{section.same_key_cancelled_duplicate_count:,}"
            )
            lines.append(
                f"      REALIZADO/CANCELADO key collisions:  "
                f"{len(section.realized_cancelled_collisions):,}"
            )
            for col in section.realized_cancelled_collisions:
                lines.append(
                    f"        - {col.airline_icao} {col.flight_number} "
                    f"({col.origin_icao} -> {col.dest_icao}, {col.dep_sched_raw}): "
                    f"CANCELADO {col.cancelled_file}:{col.cancelled_line} vs "
                    f"REALIZADO {col.realized_file}:{col.realized_line}"
                )
            lines.append(
                f"    5-field 100% null confirmed:           "
                f"{'YES' if section.all_five_fields_100pct_null else 'NO'} "
                f"(non-null all={section.non_null_counts_all_cancelled}, "
                f"domestic_br_di0={section.non_null_counts_domestic_br_di0})"
            )

        return "\n".join(lines)


def _audit_metar(repo_root: Path, br_codes: frozenset[str]) -> MetarAuditSummary:
    """Stream all Brazilian METAR CSVs under ``data/raw/iem_asos_metar/``."""
    metar_dir = repo_root / "data" / "raw" / "iem_asos_metar"
    br_files: list[tuple[str, Path]] = []
    excluded_non_br: list[str] = []

    if metar_dir.is_dir():
        for csv_path in sorted(metar_dir.glob("*.csv")):
            station = csv_path.stem.upper()
            rel_path = iem_relative_path(station)
            if station in br_codes:
                br_files.append((rel_path, csv_path))
            else:
                excluded_non_br.append(f"data/raw/iem_asos_metar/{csv_path.name}")

    if not br_files:
        raise MissingSourceFilesError(["data/raw/iem_asos_metar/<BR_STATION>.csv"])

    total_rows = 0
    vv_trailing_space = 0
    vv_stripped = 0
    vv_variants: dict[str, int] = {}
    upper_vv = 0
    skyc_pop = {1: 0, 2: 0, 3: 0, 4: 0}
    skyl_pop = {1: 0, 2: 0, 3: 0, 4: 0}
    ceil_any = 0
    ceil_l1 = 0
    ceil_only_above_l1 = 0
    ceil_only_above_by_layer = {2: 0, 3: 0, 4: 0}
    ceil_valid_any = 0
    ceil_valid_l1 = 0
    ceil_valid_only_above_l1 = 0

    for _, csv_path in br_files:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                continue
            col_idx = {name: i for i, name in enumerate(header)}
            skyc_idx = (col_idx["skyc1"], col_idx["skyc2"], col_idx["skyc3"], col_idx["skyc4"])
            skyl_idx = (col_idx["skyl1"], col_idx["skyl2"], col_idx["skyl3"], col_idx["skyl4"])
            max_idx = max(*skyc_idx, *skyl_idx)

            for row in reader:
                if len(row) <= max_idx:
                    continue
                total_rows += 1

                c1_raw = row[skyc_idx[0]]
                c2_raw = row[skyc_idx[1]]
                c3_raw = row[skyc_idx[2]]
                c4_raw = row[skyc_idx[3]]

                l1_raw = row[skyl_idx[0]]
                l2_raw = row[skyl_idx[1]]
                l3_raw = row[skyl_idx[2]]
                l4_raw = row[skyl_idx[3]]

                if c1_raw == "VV ":
                    vv_trailing_space += 1

                c1 = c1_raw.strip()
                if c1 == "VV":
                    vv_stripped += 1
                    vv_variants[c1_raw] = vv_variants.get(c1_raw, 0) + 1

                c2 = c2_raw.strip()
                c3 = c3_raw.strip()
                c4 = c4_raw.strip()

                if c2 == "VV" or c3 == "VV" or c4 == "VV":
                    upper_vv += 1

                l1 = l1_raw.strip()
                l2 = l2_raw.strip()
                l3 = l3_raw.strip()
                l4 = l4_raw.strip()

                if c1 not in _MISSING_METAR_TOKENS:
                    skyc_pop[1] += 1
                if c2 not in _MISSING_METAR_TOKENS:
                    skyc_pop[2] += 1
                if c3 not in _MISSING_METAR_TOKENS:
                    skyc_pop[3] += 1
                if c4 not in _MISSING_METAR_TOKENS:
                    skyc_pop[4] += 1

                if l1 not in _MISSING_METAR_TOKENS:
                    skyl_pop[1] += 1
                if l2 not in _MISSING_METAR_TOKENS:
                    skyl_pop[2] += 1
                if l3 not in _MISSING_METAR_TOKENS:
                    skyl_pop[3] += 1
                if l4 not in _MISSING_METAR_TOKENS:
                    skyl_pop[4] += 1

                c1_is_ceil = c1 in _CEILING_CODES
                c2_is_ceil = c2 in _CEILING_CODES
                c3_is_ceil = c3 in _CEILING_CODES
                c4_is_ceil = c4 in _CEILING_CODES

                if c1_is_ceil:
                    ceil_any += 1
                    ceil_l1 += 1
                elif c2_is_ceil:
                    ceil_any += 1
                    ceil_only_above_l1 += 1
                    ceil_only_above_by_layer[2] += 1
                elif c3_is_ceil:
                    ceil_any += 1
                    ceil_only_above_l1 += 1
                    ceil_only_above_by_layer[3] += 1
                elif c4_is_ceil:
                    ceil_any += 1
                    ceil_only_above_l1 += 1
                    ceil_only_above_by_layer[4] += 1

                l1_valid_ceil = c1_is_ceil and (l1 not in _MISSING_METAR_TOKENS)
                upper_valid_ceil = (
                    (c2_is_ceil and (l2 not in _MISSING_METAR_TOKENS))
                    or (c3_is_ceil and (l3 not in _MISSING_METAR_TOKENS))
                    or (c4_is_ceil and (l4 not in _MISSING_METAR_TOKENS))
                )
                if l1_valid_ceil:
                    ceil_valid_any += 1
                    ceil_valid_l1 += 1
                elif upper_valid_ceil:
                    ceil_valid_any += 1
                    ceil_valid_only_above_l1 += 1

    return MetarAuditSummary(
        files_scanned=tuple(rel for rel, _ in br_files),
        excluded_non_br_files=tuple(excluded_non_br),
        total_rows=total_rows,
        skyc1_vv_trailing_space_count=vv_trailing_space,
        skyc1_vv_stripped_count=vv_stripped,
        skyc1_vv_raw_variants=vv_variants,
        skyc_upper_vv_count=upper_vv,
        skyc_population=skyc_pop,
        skyl_population=skyl_pop,
        ceiling_any_layer_count=ceil_any,
        ceiling_layer1_count=ceil_l1,
        ceiling_only_above_layer1_count=ceil_only_above_l1,
        ceiling_only_above_layer1_by_first_layer=ceil_only_above_by_layer,
        ceiling_with_valid_skyl_any_count=ceil_valid_any,
        ceiling_with_valid_skyl_layer1_count=ceil_valid_l1,
        ceiling_with_valid_skyl_only_above_layer1_count=ceil_valid_only_above_l1,
    )


class _CancelledPeriodAccumulator:
    """Streaming accumulator for cancelled-flight counts, nullness, and key collisions."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.files: list[str] = []
        self.all_cancelled_raw = 0
        self.domestic_br_di0_cancelled_raw = 0
        self.non_null_all: dict[str, int] = {name: 0 for name, _ in CANCELLED_NULL_CHECK_COLUMNS}
        self.non_null_dom: dict[str, int] = {name: 0 for name, _ in CANCELLED_NULL_CHECK_COLUMNS}
        self.seen_cancelled_keys: set[FlightKey] = set()
        self.same_key_cancelled_duplicates = 0
        self._prev_realized: dict[FlightKey, tuple[str, int]] = {}
        self._prev_cancelled: list[tuple[FlightKey, str, int]] = []
        self._collision_map: dict[FlightKey, RealizedCancelledCollision] = {}

    def record_month(
        self,
        rel_path: str,
        *,
        all_cancelled_raw: int,
        domestic_br_di0_cancelled_raw: int,
        non_null_all: dict[str, int],
        non_null_dom: dict[str, int],
        month_cancelled: list[tuple[FlightKey, str, int]],
        month_realized: dict[FlightKey, tuple[str, int]],
    ) -> None:
        self.files.append(rel_path)
        self.all_cancelled_raw += all_cancelled_raw
        self.domestic_br_di0_cancelled_raw += domestic_br_di0_cancelled_raw
        for name, _ in CANCELLED_NULL_CHECK_COLUMNS:
            self.non_null_all[name] += non_null_all[name]
            self.non_null_dom[name] += non_null_dom[name]

        for key, c_file, c_line in month_cancelled:
            if key in self.seen_cancelled_keys:
                self.same_key_cancelled_duplicates += 1
            else:
                self.seen_cancelled_keys.add(key)

            realized_hit = month_realized.get(key) or self._prev_realized.get(key)
            if realized_hit is not None and key not in self._collision_map:
                self._collision_map[key] = RealizedCancelledCollision(
                    airline_icao=key[0],
                    flight_number=key[1],
                    origin_icao=key[2],
                    dest_icao=key[3],
                    dep_sched_raw=key[4],
                    cancelled_file=c_file,
                    cancelled_line=c_line,
                    realized_file=realized_hit[0],
                    realized_line=realized_hit[1],
                )

        # Also check previous month's cancelled flights against this month's realized flights.
        for key, c_file, c_line in self._prev_cancelled:
            realized_hit = month_realized.get(key)
            if realized_hit is not None and key not in self._collision_map:
                self._collision_map[key] = RealizedCancelledCollision(
                    airline_icao=key[0],
                    flight_number=key[1],
                    origin_icao=key[2],
                    dest_icao=key[3],
                    dep_sched_raw=key[4],
                    cancelled_file=c_file,
                    cancelled_line=c_line,
                    realized_file=realized_hit[0],
                    realized_line=realized_hit[1],
                )

        self._prev_realized = month_realized
        self._prev_cancelled = month_cancelled

    def build(self) -> CancelledNullnessBreakdown:
        collisions = tuple(
            sorted(
                self._collision_map.values(),
                key=lambda c: (c.cancelled_file, c.cancelled_line),
            )
        )
        dedup_count = len(self.seen_cancelled_keys) - len(collisions)
        return CancelledNullnessBreakdown(
            label=self.label,
            files_scanned=tuple(self.files),
            all_cancelled_raw_count=self.all_cancelled_raw,
            domestic_br_di0_cancelled_raw_count=self.domestic_br_di0_cancelled_raw,
            same_key_cancelled_duplicate_count=self.same_key_cancelled_duplicates,
            realized_cancelled_collisions=collisions,
            domestic_br_di0_cancelled_dedup_count=dedup_count,
            non_null_counts_all_cancelled=dict(self.non_null_all),
            non_null_counts_domestic_br_di0=dict(self.non_null_dom),
        )


def _audit_vra(
    repo_root: Path,
    br_codes: frozenset[str],
) -> tuple[
    VraOutOfWindowAudit,
    CancelledNullnessBreakdown,
    CancelledNullnessBreakdown,
    CancelledNullnessBreakdown,
]:
    """Stream all 46 monthly ANAC VRA CSVs (Jan/2023-Oct/2026)."""
    acc_2023_2025 = _CancelledPeriodAccumulator("2023-2025")
    acc_2026 = _CancelledPeriodAccumulator("2026-01..2026-10")
    acc_all_46 = _CancelledPeriodAccumulator("2023-01..2026-10 (all 46 files)")

    oct_2026_rel = vra_relative_path(2026, 10)
    oct_2026_total_rows = 0
    oct_2026_oow_all: list[OutOfWindowRecord] = []
    oct_2026_oow_in_scope: list[OutOfWindowRecord] = []

    for year, month in EXPECTED_VRA_MONTHS:
        rel_path = vra_relative_path(year, month)
        csv_path = repo_root / rel_path
        is_oct_2026 = (year, month) == (2026, 10)

        month_all_cancelled = 0
        month_dom_cancelled = 0
        month_non_null_all = {name: 0 for name, _ in CANCELLED_NULL_CHECK_COLUMNS}
        month_non_null_dom = {name: 0 for name, _ in CANCELLED_NULL_CHECK_COLUMNS}
        month_cancelled: list[tuple[FlightKey, str, int]] = []
        month_realized: dict[FlightKey, tuple[str, int]] = {}

        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, delimiter=";")
            header = next(reader, None)
            if not header:
                continue
            col_idx = {name: i for i, name in enumerate(header)}

            i_airline = col_idx["Sigla ICAO Empresa Aérea"]
            i_flight = col_idx["Número Voo"]
            i_di = col_idx["Código DI"]
            i_tl = col_idx["Código Tipo Linha"]
            i_orig = col_idx["Sigla ICAO Aeroporto Origem"]
            i_dest = col_idx["Sigla ICAO Aeroporto Destino"]
            i_dep_s = col_idx["Partida Prevista"]
            i_sit = col_idx["Situação Voo"]
            i_ref = col_idx["Referência"]
            null_check_indices = tuple(
                (canonical, col_idx[raw_col]) for canonical, raw_col in CANCELLED_NULL_CHECK_COLUMNS
            )
            max_idx = max(
                i_airline,
                i_flight,
                i_di,
                i_tl,
                i_orig,
                i_dest,
                i_dep_s,
                i_sit,
                i_ref,
                *(idx for _, idx in null_check_indices),
            )

            for line_number, row in enumerate(reader, start=2):
                if len(row) <= max_idx:
                    continue

                if is_oct_2026:
                    oct_2026_total_rows += 1
                    dep_raw = row[i_dep_s].strip()
                    parsed_dep = _parse_vra_timestamp(dep_raw)
                    if parsed_dep is not None and (parsed_dep.year, parsed_dep.month) != (2026, 10):
                        airline = row[i_airline].strip().upper()
                        flight_num = row[i_flight].strip()
                        di_code = row[i_di].strip()
                        line_type = row[i_tl].strip().upper()
                        orig = row[i_orig].strip().upper()
                        dest = row[i_dest].strip().upper()
                        in_scope = (
                            line_type == "N"
                            and di_code == "0"
                            and orig in br_codes
                            and dest in br_codes
                        )
                        record = OutOfWindowRecord(
                            relative_path=rel_path,
                            line_number=line_number,
                            airline_icao=airline,
                            flight_number=flight_num,
                            di_code=di_code,
                            line_type=line_type,
                            origin_icao=orig,
                            dest_icao=dest,
                            dep_sched_raw=dep_raw,
                            dep_sched_iso=parsed_dep.strftime("%Y-%m-%d %H:%M:%S"),
                            reference_raw=row[i_ref].strip(),
                            flight_status=row[i_sit].strip().upper(),
                            in_domestic_br_di0_scope=in_scope,
                        )
                        oct_2026_oow_all.append(record)
                        if in_scope:
                            oct_2026_oow_in_scope.append(record)

                sit = row[i_sit].strip().upper()
                if sit == "CANCELADO":
                    month_all_cancelled += 1
                    di_code = row[i_di].strip()
                    line_type = row[i_tl].strip().upper()
                    orig = row[i_orig].strip().upper()
                    dest = row[i_dest].strip().upper()
                    in_dom = (
                        line_type == "N"
                        and di_code == "0"
                        and orig in br_codes
                        and dest in br_codes
                    )
                    for canonical, c_idx in null_check_indices:
                        if row[c_idx].strip():
                            month_non_null_all[canonical] += 1
                            if in_dom:
                                month_non_null_dom[canonical] += 1
                    if in_dom:
                        month_dom_cancelled += 1
                        key: FlightKey = (
                            row[i_airline].strip().upper(),
                            row[i_flight].strip(),
                            orig,
                            dest,
                            row[i_dep_s].strip(),
                        )
                        month_cancelled.append((key, rel_path, line_number))
                elif (
                    sit == "REALIZADO"
                    and row[i_tl].strip().upper() == "N"
                    and row[i_di].strip() == "0"
                ):
                    orig = row[i_orig].strip().upper()
                    dest = row[i_dest].strip().upper()
                    if orig in br_codes and dest in br_codes:
                        key = (
                            row[i_airline].strip().upper(),
                            row[i_flight].strip(),
                            orig,
                            dest,
                            row[i_dep_s].strip(),
                        )
                        if key not in month_realized:
                            month_realized[key] = (rel_path, line_number)

        target_acc = acc_2023_2025 if year <= 2025 else acc_2026
        target_acc.record_month(
            rel_path,
            all_cancelled_raw=month_all_cancelled,
            domestic_br_di0_cancelled_raw=month_dom_cancelled,
            non_null_all=month_non_null_all,
            non_null_dom=month_non_null_dom,
            month_cancelled=month_cancelled,
            month_realized=month_realized,
        )
        acc_all_46.record_month(
            rel_path,
            all_cancelled_raw=month_all_cancelled,
            domestic_br_di0_cancelled_raw=month_dom_cancelled,
            non_null_all=month_non_null_all,
            non_null_dom=month_non_null_dom,
            month_cancelled=month_cancelled,
            month_realized=month_realized,
        )

    oct_window = VraOutOfWindowAudit(
        file_scanned=oct_2026_rel,
        expected_year=2026,
        expected_month=10,
        total_rows=oct_2026_total_rows,
        all_out_of_window_records=tuple(oct_2026_oow_all),
        in_scope_out_of_window_records=tuple(oct_2026_oow_in_scope),
    )
    return (
        oct_window,
        acc_2023_2025.build(),
        acc_2026.build(),
        acc_all_46.build(),
    )


def run_raw_data_audit(repo_root: Path) -> EmpiricalAuditReport:
    """Execute the empirical raw-data audit directly over ``<repo_root>/data/raw/``.

    Raises ``MissingSourceFilesError`` if ``airports.csv``, any of the 46 expected
    monthly VRA CSVs, or Brazilian METAR CSVs are missing.
    """
    missing: list[str] = []
    airports_path = repo_root / OURAIRPORTS_REL_PATH
    if not airports_path.is_file():
        missing.append(OURAIRPORTS_REL_PATH)

    for year, month in EXPECTED_VRA_MONTHS:
        rel_path = vra_relative_path(year, month)
        if not (repo_root / rel_path).is_file():
            missing.append(rel_path)

    if missing:
        raise MissingSourceFilesError(missing)

    br_codes = load_brazilian_icao_codes(airports_path)
    metar_summary = _audit_metar(repo_root, br_codes)
    oct_window, canc_2023_2025, canc_2026, canc_all_46 = _audit_vra(repo_root, br_codes)

    return EmpiricalAuditReport(
        airports_file=OURAIRPORTS_REL_PATH,
        brazilian_icao_code_count=len(br_codes),
        metar=metar_summary,
        vra_oct_2026_window=oct_window,
        cancellations_2023_2025=canc_2023_2025,
        cancellations_2026=canc_2026,
        cancellations_all_46=canc_all_46,
    )
