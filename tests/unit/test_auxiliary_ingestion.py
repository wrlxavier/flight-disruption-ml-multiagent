"""Offline unit and regression tests for METAR, aerodromes, and holidays ingestion (M1-02).

Verifies:
1. ``.str.strip_chars()`` applied to every ``skyc1..4`` column before computing
   ``ceiling_ft`` (regression test: trailing-space ``'VV '`` yields a ceiling).
2. Retention of ``skyc1..4`` and ``skyl1..4``; ``ceiling_ft`` equals the lowest
   valid height among ``BKN``, ``OVC``, and ``VV`` (regression test: ``FEW`` in
   layer 1 with ``OVC`` in layer 2 yields the layer-2 ceiling; out-of-order
   heights yield the lowest layer).
3. Visibility derivation in documented units (``visibility_sm`` in statute miles,
   ``visibility_m`` in meters via ``* 1609.344``) and ``has_fog_mist`` across
   WMO/ICAO fog/mist codes vs. non-fog codes.
4. OurAirports Brazilian aerodrome ingestion, priority code mapping
   (``icao_code -> gps_code -> ident``), non-BR METAR station exclusion, and
   per-airport scheduled-flight coverage (station-level and causal T-2 h
   ``tolerance="2h"`` boundary checks).
5. Holiday ingestion from both the pinned ``holidays`` package and synthetic CSV.
6. Deterministic content hashes across repeated runs and CLI ``ingest-auxiliary``.
"""

from __future__ import annotations

import csv
import json
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    AERODROMES_OUTPUT_COLUMNS,
    DOCUMENTED_UNITS,
    HOLIDAYS_BR_FILENAME,
    HOLIDAYS_OUTPUT_COLUMNS,
    METAR_BR_FILENAME,
    METAR_COVERAGE_REPORT_FILENAME,
    METAR_OUTPUT_COLUMNS,
    STATUTE_MILE_TO_METERS,
    build_aerodrome_code_lookup,
    compute_metar_scheduled_coverage,
    ingest_aerodromes,
    ingest_auxiliary_datasets,
    ingest_holidays,
    ingest_metar_files,
)
from flight_ml.infrastructure.data.cli import main as cli_main
from flight_ml.infrastructure.data.manifest import (
    OURAIRPORTS_REL_PATH,
    MissingSourceFilesError,
    compute_sha256,
)
from flight_ml.infrastructure.data.synthetic import (
    HOLIDAY_COLUMNS,
    IEM_METAR_COLUMNS,
    OURAIRPORTS_COLUMNS,
    SYNTHETIC_HOLIDAYS_REL_PATH,
    SyntheticDatasetSummary,
)
from flight_ml.infrastructure.data.vra_sanitizer import (
    compute_dataframe_content_hash,
    sanitize_vra_dataset,
)


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _make_metar_row(
    *,
    station: str = "SBGR",
    valid: str = "2025-02-10 09:00",
    tmpf: str = "68.00",
    dwpf: str = "59.00",
    relh: str = "75.00",
    drct: str = "120.00",
    sknt: str = "8.00",
    p01i: str = "0.00",
    alti: str = "30.05",
    vsby: str = "6.21",
    gust: str = "M",
    skyc1: str = "CLR",
    skyc2: str = "M",
    skyc3: str = "M",
    skyc4: str = "M",
    skyl1: str = "M",
    skyl2: str = "M",
    skyl3: str = "M",
    skyl4: str = "M",
    wxcodes: str = "M",
) -> dict[str, str]:
    return {
        "station": station,
        "valid": valid,
        "tmpf": tmpf,
        "dwpf": dwpf,
        "relh": relh,
        "drct": drct,
        "sknt": sknt,
        "p01i": p01i,
        "alti": alti,
        "mslp": "M",
        "vsby": vsby,
        "gust": gust,
        "skyc1": skyc1,
        "skyc2": skyc2,
        "skyc3": skyc3,
        "skyc4": skyc4,
        "skyl1": skyl1,
        "skyl2": skyl2,
        "skyl3": skyl3,
        "skyl4": skyl4,
        "wxcodes": wxcodes,
        "ice_accretion_1hr": "M",
        "ice_accretion_3hr": "M",
        "ice_accretion_6hr": "M",
        "peak_wind_gust": "M",
        "peak_wind_drct": "M",
        "peak_wind_time": "M",
        "feel": tmpf,
        "metar": f"{station} RMK SYNTH",
        "snowdepth": "M",
    }


def _make_airport_row(
    *,
    airport_id: str,
    ident: str,
    name: str,
    iso_country: str = "BR",
    icao_code: str = "",
    gps_code: str = "",
    iata_code: str = "",
    iso_region: str = "BR-SP",
    municipality: str = "Sao Paulo",
) -> dict[str, str]:
    return {
        "id": airport_id,
        "ident": ident,
        "type": "large_airport",
        "name": name,
        "latitude_deg": "-23.50",
        "longitude_deg": "-46.50",
        "elevation_ft": "2500",
        "continent": "SA",
        "iso_country": iso_country,
        "iso_region": iso_region,
        "municipality": municipality,
        "scheduled_service": "yes",
        "icao_code": icao_code,
        "iata_code": iata_code,
        "gps_code": gps_code,
        "local_code": "",
        "home_link": "",
        "wikipedia_link": "",
        "keywords": "",
    }


@pytest.mark.unit
def test_regression_vv_trailing_space_and_upper_layer_ceilings(tmp_path: Path) -> None:
    """Regression: 'VV ' yields a ceiling; FEW L1 + OVC L2 yields L2 ceiling."""
    airports_csv = _write_csv(
        tmp_path / "airports.csv",
        OURAIRPORTS_COLUMNS,
        [
            _make_airport_row(
                airport_id="900001",
                ident="SBGR",
                name="Synthetic Guarulhos",
                icao_code="SBGR",
                gps_code="SBGR",
                iata_code="GRU",
            )
        ],
    )
    aerodromes_df = ingest_aerodromes(airports_csv)

    metar_csv = _write_csv(
        tmp_path / "SBGR.csv",
        IEM_METAR_COLUMNS,
        [
            # 1. Audited trailing-space 'VV ' in layer 1 -> ceiling_ft == 100.0
            _make_metar_row(
                valid="2025-02-10 09:00",
                skyc1="VV ",
                skyl1="100.00",
                vsby="0.12",
                wxcodes="FG",
            ),
            # 2. Trailing-space 'VV ' with missing skyl1 == 'M' -> skyc1=='VV', ceiling_ft is None
            _make_metar_row(
                valid="2025-02-10 10:00",
                skyc1="VV ",
                skyl1="M",
                vsby="0.19",
                wxcodes="FG",
            ),
            # 3. FEW in layer 1 + OVC in layer 2 -> ceiling_ft == 2200.0 (layer 2)
            _make_metar_row(
                valid="2025-02-10 11:00",
                skyc1="FEW",
                skyl1="800.00",
                skyc2="OVC",
                skyl2="2200.00",
            ),
            # 4. Padded whitespace in upper layer (' BKN ' in layer 3) -> ceiling_ft == 3100.0
            _make_metar_row(
                valid="2025-02-10 12:00",
                skyc1=" FEW ",
                skyl1="900.00",
                skyc2=" SCT ",
                skyl2="1600.00",
                skyc3=" BKN ",
                skyl3="3100.00",
            ),
            # 5. Layer-4 only ceiling ('OVC ' in layer 4) -> ceiling_ft == 4500.0
            _make_metar_row(
                valid="2025-02-10 13:00",
                skyc1="FEW",
                skyl1="800.00",
                skyc2="SCT",
                skyl2="1400.00",
                skyc3="SCT",
                skyl3="2800.00",
                skyc4="OVC ",
                skyl4="4500.00",
            ),
            # 6. Out-of-order ceiling heights: L1 BKN 3400 ft, L2 OVC 2500 ft -> lowest (2500.0)
            _make_metar_row(
                valid="2025-02-10 14:00",
                skyc1="BKN",
                skyl1="3400.00",
                skyc2="OVC",
                skyl2="2500.00",
            ),
            # 7. Non-ceiling layers only (FEW + SCT) -> ceiling_ft is None
            _make_metar_row(
                valid="2025-02-10 15:00",
                skyc1="FEW",
                skyl1="1000.00",
                skyc2="SCT",
                skyl2="2500.00",
            ),
        ],
    )

    metar_df, summary = ingest_metar_files([metar_csv], aerodromes_df)
    assert tuple(metar_df.columns) == METAR_OUTPUT_COLUMNS
    assert metar_df.height == 7
    assert summary.skyc1_vv_count == 2
    assert summary.ceiling_non_null_count == 5

    by_hour = {row["valid_utc"].hour: row for row in metar_df.iter_rows(named=True)}

    # Row 1: trailing-space 'VV ' stripped and yields ceiling 100.0 ft.
    assert by_hour[9]["skyc1"] == "VV"
    assert by_hour[9]["skyl1"] == pytest.approx(100.0)
    assert by_hour[9]["ceiling_ft"] == pytest.approx(100.0)

    # Row 2: 'VV ' with skyl1='M' keeps skyc1='VV' and leaves ceiling_ft null.
    assert by_hour[10]["skyc1"] == "VV"
    assert by_hour[10]["skyl1"] is None
    assert by_hour[10]["ceiling_ft"] is None

    # Row 3: FEW layer 1 + OVC layer 2 retains both layers and picks layer-2 ceiling.
    assert by_hour[11]["skyc1"] == "FEW"
    assert by_hour[11]["skyl1"] == pytest.approx(800.0)
    assert by_hour[11]["skyc2"] == "OVC"
    assert by_hour[11]["skyl2"] == pytest.approx(2200.0)
    assert by_hour[11]["ceiling_ft"] == pytest.approx(2200.0)

    # Row 4 & 5: layer 3 and layer 4 ceilings retained and selected.
    assert by_hour[12]["skyc3"] == "BKN"
    assert by_hour[12]["ceiling_ft"] == pytest.approx(3100.0)
    assert by_hour[13]["skyc4"] == "OVC"
    assert by_hour[13]["skyl4"] == pytest.approx(4500.0)
    assert by_hour[13]["ceiling_ft"] == pytest.approx(4500.0)

    # Row 6: lowest ceiling wins across layers (2500.0 < 3400.0).
    assert by_hour[14]["ceiling_ft"] == pytest.approx(2500.0)

    # Row 7: FEW/SCT only yields null ceiling.
    assert by_hour[15]["ceiling_ft"] is None


@pytest.mark.unit
def test_visibility_units_and_has_fog_mist_classification(tmp_path: Path) -> None:
    """Verify visibility_sm/visibility_m units and has_fog_mist across WMO codes."""
    airports_csv = _write_csv(
        tmp_path / "airports.csv",
        OURAIRPORTS_COLUMNS,
        [
            _make_airport_row(
                airport_id="900002",
                ident="SBSP",
                name="Synthetic Congonhas",
                icao_code="SBSP",
                gps_code="SBSP",
            )
        ],
    )
    aerodromes_df = ingest_aerodromes(airports_csv)

    cases: list[tuple[str, str, str, bool]] = [
        ("2025-06-24 01:00", "0.06", "FG", True),
        ("2025-06-24 02:00", "1.86", "BR", True),
        ("2025-06-24 03:00", "0.50", "BCFG", True),
        ("2025-06-24 04:00", "3.11", "VCFG", True),
        ("2025-06-24 05:00", "1.24", "MIFG", True),
        ("2025-06-24 06:00", "0.62", "PRFG", True),
        ("2025-06-24 07:00", "0.31", "FZFG", True),
        ("2025-06-24 08:00", "2.49", "-RA BR", True),
        ("2025-06-24 09:00", "1.00", "+TSRA SHRA FG", True),
        ("2025-06-24 10:00", "6.21", "-RA", False),
        ("2025-06-24 11:00", "5.00", "TS HZ", False),
        ("2025-06-24 12:00", "M", "M", False),
        ("2025-06-24 13:00", "-1.00", "FU", False),
    ]
    rows = [
        _make_metar_row(station="SBSP", valid=valid, vsby=vsby, wxcodes=wx, p01i="T")
        for valid, vsby, wx, _ in cases
    ]
    metar_csv = _write_csv(tmp_path / "SBSP.csv", IEM_METAR_COLUMNS, rows)
    metar_df, _ = ingest_metar_files([metar_csv], aerodromes_df)

    # Check documented unit metadata includes visibility, ceiling, and fog flag.
    for key in ("visibility_sm", "visibility_m", "ceiling_ft", "has_fog_mist", "skyl1"):
        assert key in DOCUMENTED_UNITS

    by_hour = {row["valid_utc"].hour: row for row in metar_df.iter_rows(named=True)}
    for idx, (_, vsby_str, _, expected_fog) in enumerate(cases, start=1):
        row = by_hour[idx]
        assert row["has_fog_mist"] is expected_fog
        assert row["precip_1h_in"] == pytest.approx(0.0)  # Trace 'T' normalized to 0.0
        if vsby_str in {"M", "-1.00"}:
            assert row["visibility_sm"] is None
            assert row["visibility_m"] is None
        else:
            expected_sm = float(vsby_str)
            assert row["visibility_sm"] == pytest.approx(expected_sm)
            assert row["visibility_m"] == pytest.approx(expected_sm * STATUTE_MILE_TO_METERS)

    # Verify temperature conversion (68.0 F -> 20.0 C, 59.0 F -> 15.0 C).
    assert by_hour[1]["temp_c"] == pytest.approx(20.0)
    assert by_hour[1]["dewpoint_c"] == pytest.approx(15.0)


@pytest.mark.unit
def test_station_mapping_alias_priority_and_causal_2h_coverage_boundaries(tmp_path: Path) -> None:
    """Verify OurAirports priority (icao_code -> gps_code -> ident) and T-2h boundaries."""
    airports_csv = _write_csv(
        tmp_path / "airports.csv",
        OURAIRPORTS_COLUMNS,
        [
            # Standard hub matching on icao_code
            _make_airport_row(
                airport_id="1",
                ident="SBGR",
                name="Guarulhos",
                icao_code="SBGR",
                gps_code="SBGR",
            ),
            # Alias case like real SBVC (ident='BR-0569', icao_code='SBVC', gps_code='SBVC')
            _make_airport_row(
                airport_id="2",
                ident="BR-0569",
                name="Vitoria da Conquista",
                icao_code="SBVC",
                gps_code="SBVC",
                iso_region="BR-BA",
            ),
            # Station without icao_code like real SBCO (ident='SBCO', gps_code='SBCO')
            _make_airport_row(
                airport_id="3",
                ident="SBCO",
                name="Canoas",
                icao_code="",
                gps_code="SBCO",
                iso_region="BR-RS",
            ),
            # BR airport without METAR CSV
            _make_airport_row(
                airport_id="4",
                ident="SBAC",
                name="Aracati",
                icao_code="SBAC",
                gps_code="SBAC",
                iso_region="BR-CE",
            ),
            # Non-BR airport (must be excluded)
            _make_airport_row(
                airport_id="5",
                ident="LPPT",
                name="Lisbon",
                iso_country="PT",
                icao_code="LPPT",
                gps_code="LPPT",
                iso_region="PT-11",
            ),
        ],
    )
    aerodromes_df = ingest_aerodromes(airports_csv)
    assert "LPPT" not in set(aerodromes_df["canonical_icao"].to_list())

    lookup = build_aerodrome_code_lookup(aerodromes_df)
    assert lookup["SBVC"].canonical_icao == "SBVC"
    assert lookup["SBVC"].matched_on == "icao_code"
    assert lookup["BR-0569"].canonical_icao == "SBVC"
    assert lookup["BR-0569"].matched_on == "ident"
    assert lookup["SBCO"].canonical_icao == "SBCO"
    assert lookup["SBCO"].matched_on == "gps_code"

    # Single SBGR observation at 2025-05-01 10:00 UTC; SBCO has 1 obs but 0 scheduled flights;
    # LPPT is non-BR and must be excluded.
    sbgr_csv = _write_csv(
        tmp_path / "SBGR.csv",
        IEM_METAR_COLUMNS,
        [_make_metar_row(station="SBGR", valid="2025-05-01 10:00")],
    )
    sbco_csv = _write_csv(
        tmp_path / "SBCO.csv",
        IEM_METAR_COLUMNS,
        [_make_metar_row(station="SBCO", valid="2025-05-01 10:00")],
    )
    lppt_csv = _write_csv(
        tmp_path / "LPPT.csv",
        IEM_METAR_COLUMNS,
        [_make_metar_row(station="LPPT", valid="2025-05-01 10:00", skyc1="VV ", skyl1="100.00")],
    )

    metar_df, summary = ingest_metar_files([sbgr_csv, sbco_csv, lppt_csv], aerodromes_df)
    assert len(summary.ingested_files) == 2
    assert len(summary.excluded_non_br_files) == 1
    assert "LPPT.csv" in summary.excluded_non_br_files[0]

    # Scheduled flights testing exact T-2h causal cutoff + 2h backward tolerance boundaries:
    # METAR obs at SBGR is at 10:00 UTC.
    #   - dep_sched=11:59 UTC -> cutoff=09:59 UTC -> obs 10:00 is AFTER cutoff (must NOT match!)
    #   - dep_sched=12:00 UTC -> cutoff=10:00 UTC -> obs 10:00 is AT cutoff (MATCH)
    #   - dep_sched=14:00 UTC -> cutoff=12:00 UTC -> obs 10:00 is exactly cutoff - 2h (MATCH)
    #   - dep_sched=14:01 UTC -> cutoff=12:01 UTC -> obs 10:00 is cutoff - 2h01m (must NOT match!)
    scheduled_df = pl.DataFrame(
        {
            "origin_icao": ["SBGR", "SBGR", "SBGR", "SBGR", "SBAC"],
            "dest_icao": ["SBVC", "SBVC", "SBVC", "SBVC", "SBGR"],
            "dep_sched_utc": [
                datetime(2025, 5, 1, 11, 59, tzinfo=UTC),
                datetime(2025, 5, 1, 12, 0, tzinfo=UTC),
                datetime(2025, 5, 1, 14, 0, tzinfo=UTC),
                datetime(2025, 5, 1, 14, 1, tzinfo=UTC),
                datetime(2025, 5, 1, 12, 30, tzinfo=UTC),
            ],
        }
    )

    coverage = compute_metar_scheduled_coverage(scheduled_df, metar_df, aerodromes_df)
    assert coverage.total_scheduled_flights == 5
    assert coverage.unique_scheduled_airports == 3  # SBGR, SBVC, SBAC
    assert coverage.scheduled_airports_with_metar == 1  # SBGR only
    assert coverage.scheduled_airports_without_metar == 2  # SBVC, SBAC
    assert coverage.metar_stations_without_scheduled_flights == ("SBCO",)

    # Origin station coverage: 4 of 5 flights depart SBGR; 2 match within [cutoff-2h, cutoff].
    assert coverage.origin_station_covered_flights == 4
    assert coverage.origin_metar_2h_covered_flights == 2
    # Dest station coverage: 1 of 5 arrives at SBGR (dep 12:30 -> cutoff 10:30 -> matches 10:00).
    assert coverage.dest_station_covered_flights == 1
    assert coverage.dest_metar_2h_covered_flights == 1
    assert coverage.both_station_covered_flights == 0
    assert coverage.both_metar_2h_covered_flights == 0

    by_airport = {entry.aerodrome_icao: entry for entry in coverage.per_airport}
    assert by_airport["SBGR"].scheduled_departures == 4
    assert by_airport["SBGR"].departures_with_metar_2h == 2
    assert by_airport["SBGR"].departure_metar_2h_coverage_pct == pytest.approx(50.0)
    assert by_airport["SBGR"].scheduled_arrivals == 1
    assert by_airport["SBGR"].arrivals_with_metar_2h == 1
    assert by_airport["SBVC"].ourairports_ident == "BR-0569"
    assert by_airport["SBVC"].has_metar_station is False
    assert by_airport["SBAC"].has_metar_station is False


@pytest.mark.unit
def test_holidays_ingestion_library_and_csv_modes(
    synthetic_raw_dataset: SyntheticDatasetSummary,
    tmp_path: Path,
) -> None:
    """Verify Brazilian holiday ingestion from both the pinned library and CSV."""
    lib_df, lib_source = ingest_holidays(years=(2023, 2024, 2025, 2026))
    assert tuple(lib_df.columns) == HOLIDAYS_OUTPUT_COLUMNS
    assert lib_source.startswith("holidays==")
    assert lib_df["holiday_date"].n_unique() == lib_df.height
    assert lib_df.schema["holiday_date"] == pl.Date
    assert set(lib_df["country_code"].unique().to_list()) == {"BR"}
    assert set(lib_df["year"].unique().to_list()) == {2023, 2024, 2025, 2026}

    dates = set(lib_df["holiday_date"].to_list())
    assert date(2023, 1, 1) in dates
    assert date(2025, 9, 7) in dates
    assert date(2026, 12, 25) in dates
    # Law 14,759/2023 made Nov 20 a national holiday starting in 2024.
    assert date(2024, 11, 20) in dates

    # Synthetic CSV fixture mode.
    synth_csv = synthetic_raw_dataset.output_dir / SYNTHETIC_HOLIDAYS_REL_PATH
    csv_df, csv_source = ingest_holidays(holidays_csv=synth_csv)
    assert csv_source == "csv:br_holidays.csv"
    assert csv_df.height == synthetic_raw_dataset.total_holidays

    # Duplicate-date deduplication and non-BR filtering on custom CSV.
    custom_csv = _write_csv(
        tmp_path / "custom_holidays.csv",
        HOLIDAY_COLUMNS,
        [
            {"date": "2025-04-21", "name": "Holiday B", "country": "BR"},
            {"date": "2025-04-21", "name": "Holiday A", "country": "BR"},
            {"date": "2025-07-04", "name": "US Holiday", "country": "US"},
        ],
    )
    custom_df, _ = ingest_holidays(holidays_csv=custom_csv)
    assert custom_df.height == 1
    assert custom_df["holiday_date"][0] == date(2025, 4, 21)
    assert custom_df["holiday_name"][0] == "Holiday A; Holiday B"


@pytest.mark.unit
def test_end_to_end_m0_09_fixtures_determinism_and_cli(
    synthetic_raw_dataset: SyntheticDatasetSummary,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify full M1-02 pipeline on M0-09 fixtures, determinism, and CLI."""
    # First sanitize VRA so vra_scheduled.parquet is available for coverage reporting.
    out_run1 = tmp_path / "interim_1"
    out_run2 = tmp_path / "interim_2"

    vra_res1 = sanitize_vra_dataset(
        synthetic_raw_dataset.output_dir,
        output_dir=out_run1,
        write_outputs=True,
    )
    sanitize_vra_dataset(
        synthetic_raw_dataset.output_dir,
        output_dir=out_run2,
        write_outputs=True,
    )

    synth_holidays_csv = synthetic_raw_dataset.output_dir / SYNTHETIC_HOLIDAYS_REL_PATH
    res1 = ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        output_dir=out_run1,
        holidays_csv=synth_holidays_csv,
        write_outputs=True,
    )
    res2 = ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        output_dir=out_run2,
        holidays_csv=synth_holidays_csv,
        write_outputs=True,
    )

    # Exact output schemas.
    assert tuple(res1.metar_df.columns) == METAR_OUTPUT_COLUMNS
    assert tuple(res1.aerodromes_df.columns) == AERODROMES_OUTPUT_COLUMNS
    assert tuple(res1.holidays_df.columns) == HOLIDAYS_OUTPUT_COLUMNS

    # Verify M0-09 synthetic defects are correctly handled:
    # - 6 BR METAR stations ingested (SBGR, SBSP, SBKP, SBRJ, SBGL, SBCF); LPPT excluded.
    assert len(res1.report.metar.ingested_files) == 6
    assert len(res1.report.metar.excluded_non_br_files) == 1
    assert "LPPT.csv" in res1.report.metar.excluded_non_br_files[0]
    # - 4 trailing-space 'VV ' rows in M0-09 BR METAR (3 at SBGR + 1 at SBSP).
    assert res1.report.metar.skyc1_vv_count == 4
    # - Dense fog row at SBSP 2026-06-24 10:00 UTC: visibility 0.06 SM, VV ceiling 100 ft, fog=True.
    sbsp_fog = res1.metar_df.filter(
        (pl.col("aerodrome_icao") == "SBSP")
        & (pl.col("valid_utc") == datetime(2026, 6, 24, 10, 0, tzinfo=UTC))
    )
    assert sbsp_fog.height == 1
    assert sbsp_fog["skyc1"][0] == "VV"
    assert sbsp_fog["ceiling_ft"][0] == pytest.approx(100.0)
    assert sbsp_fog["visibility_sm"][0] == pytest.approx(0.06)
    assert sbsp_fog["visibility_m"][0] == pytest.approx(0.06 * STATUTE_MILE_TO_METERS)
    assert sbsp_fog["has_fog_mist"][0] is True

    # - Coverage report computed over vra_scheduled with missing-METAR SBAC/SBMO/SBJP exposed.
    assert res1.report.coverage is not None
    assert res1.report.coverage.total_scheduled_flights == vra_res1.scheduled_df.height
    cov_by_icao = {e.aerodrome_icao: e for e in res1.report.coverage.per_airport}
    assert cov_by_icao["SBGR"].has_metar_station is True
    assert cov_by_icao["SBAC"].has_metar_station is False
    assert cov_by_icao["SBMO"].has_metar_station is False
    assert cov_by_icao["SBJP"].has_metar_station is False

    # - Determinism: identical DataFrame hashes and byte-identical written artifacts.
    assert res1.report.metar_content_hash == res2.report.metar_content_hash
    assert res1.report.aerodromes_content_hash == res2.report.aerodromes_content_hash
    assert res1.report.holidays_content_hash == res2.report.holidays_content_hash
    assert res1.report.metar_content_hash == compute_dataframe_content_hash(res1.metar_df)

    for fname in (
        METAR_BR_FILENAME,
        AERODROMES_BR_FILENAME,
        HOLIDAYS_BR_FILENAME,
        METAR_COVERAGE_REPORT_FILENAME,
    ):
        assert compute_sha256(out_run1 / fname) == compute_sha256(out_run2 / fname)

    # CLI text and JSON modes.
    cli_out = tmp_path / "cli_interim"
    sanitize_vra_dataset(synthetic_raw_dataset.output_dir, output_dir=cli_out, write_outputs=True)
    rc_text = cli_main(
        [
            "--repo-root",
            str(synthetic_raw_dataset.output_dir),
            "ingest-auxiliary",
            "--output-dir",
            str(cli_out),
            "--holidays-csv",
            str(synth_holidays_csv),
        ]
    )
    assert rc_text == 0
    stdout = capsys.readouterr().out
    assert "Auxiliary Data Ingestion: METAR, Aerodromes & Holidays" in stdout
    assert "Scheduled-Flight METAR Coverage" in stdout

    rc_json = cli_main(
        [
            "--repo-root",
            str(synthetic_raw_dataset.output_dir),
            "ingest-auxiliary",
            "--output-dir",
            str(cli_out),
            "--holidays-csv",
            str(synth_holidays_csv),
            "--json",
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["metar"]["ingested_file_count"] == 6
    assert payload["coverage"]["total_scheduled_flights"] == vra_res1.scheduled_df.height
    assert "visibility_sm" in payload["documented_units"]

    # Missing OurAirports CSV fails cleanly with MissingSourceFilesError and non-zero CLI code.
    (synthetic_raw_dataset.output_dir / OURAIRPORTS_REL_PATH).unlink()
    with pytest.raises(MissingSourceFilesError):
        ingest_auxiliary_datasets(synthetic_raw_dataset.output_dir, write_outputs=False)
    rc_err = cli_main(
        [
            "--repo-root",
            str(synthetic_raw_dataset.output_dir),
            "ingest-auxiliary",
            "--output-dir",
            str(cli_out),
        ]
    )
    assert rc_err != 0
    assert "airports.csv" in capsys.readouterr().err
