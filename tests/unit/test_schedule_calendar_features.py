"""Hand-computed unit tests for Step 1 schedule, route, airport, and calendar/holiday features."""

from __future__ import annotations

import math
from datetime import date, datetime

import polars as pl
import pytest

from flight_ml.domain import brt_wall_to_utc
from flight_ml.infrastructure.features import (
    MAX_HOLIDAY_DISTANCE_DAYS,
    SCHEDULE_CALENDAR_OUTPUT_COLUMNS,
    SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN,
    STEP1_CATEGORICAL_FEATURES,
    STEP1_FEATURE_COLUMNS,
    STEP1_NUMERIC_FEATURES,
    UNKNOWN_EQUIPMENT_TOKEN,
    build_schedule_and_calendar_features,
    haversine_distance_km,
)


def _sample_aerodromes_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "airport_id": [1, 2, 3],
            "canonical_icao": ["SBSP", "SBRJ", "SBVC"],
            "ident": ["SBSP", "SBRJ", "BR-0569"],
            "icao_code": ["SBSP", "SBRJ", "SBVC"],
            "gps_code": ["SBSP", "SBRJ", "SBVC"],
            "iata_code": ["CGH", "SDU", "VDC"],
            "airport_type": ["large_airport", "medium_airport", "medium_airport"],
            "name": ["Congonhas", "Santos Dumont", "Vitoria da Conquista"],
            "latitude_deg": [-23.6261, -22.9105, -14.8628],
            "longitude_deg": [-46.6564, -43.1631, -40.8631],
            "elevation_ft": [2631.0, 11.0, 2998.0],
            "iso_country": ["BR", "BR", "BR"],
            "iso_region": ["BR-SP", "BR-RJ", "BR-BA"],
            "municipality": ["Sao Paulo", "Rio de Janeiro", "Vitoria da Conquista"],
            "scheduled_service": [True, True, True],
        }
    )


def _sample_holidays_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "holiday_date": [
                date(2024, 5, 1),
                date(2025, 1, 1),  # Wednesday
                date(2025, 6, 19),  # Thursday -> Friday 2025-06-20 is a bridge day
                date(2025, 9, 9),  # Synthetic Tuesday holiday -> Monday 2025-09-08 is a bridge day
                date(2026, 1, 1),  # Thursday -> 2025-12-31 must see cross-year holiday eve!
            ],
            "holiday_name": [
                "Workers Day",
                "New Year 2025",
                "Thursday Holiday",
                "Tuesday Holiday",
                "New Year 2026",
            ],
        }
    )


@pytest.mark.unit
def test_frozen_step1_catalog_constants() -> None:
    assert len(STEP1_CATEGORICAL_FEATURES) == 4
    assert len(STEP1_NUMERIC_FEATURES) == 34
    assert len(STEP1_FEATURE_COLUMNS) == 38
    assert len(SCHEDULE_CALENDAR_OUTPUT_COLUMNS) == 25
    assert SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN == "route_cancel_rate_30d"
    assert SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN in STEP1_FEATURE_COLUMNS
    assert "route_hist_clean_count" not in STEP1_FEATURE_COLUMNS
    assert "route_clean_count_30d" in STEP1_FEATURE_COLUMNS
    assert "airline_clean_count_30d" in STEP1_FEATURE_COLUMNS


@pytest.mark.unit
def test_brt_midnight_wrap_leap_year_and_cross_year_holiday_boundaries() -> None:
    aero = _sample_aerodromes_df()
    hols = _sample_holidays_df()

    # Deliberately unsorted / non-chronological rows to also exercise _row_idx restoration.
    flights = pl.DataFrame(
        {
            "flight_key": [
                "F_CROSS_YEAR_EVE",  # 2025-12-31 22:30 BRT == 2026-01-01 01:30 UTC!
                "F_LEAP_2024_MAR01",  # 2024-03-01 08:15 BRT (leap year, ordinal day 61 of 366)
                "F_NONLEAP_2025_MAR01",  # 2025-03-01 08:15 BRT (non-leap, ordinal day 60 of 365)
                "F_FRI_BRIDGE",  # 2025-06-20 07:00 BRT (Friday after Thursday holiday)
                "F_MON_BRIDGE",  # 2025-09-08 18:00 BRT (Monday before Tuesday holiday)
                "F_JAN01_NIGHT_BRT",  # 2025-01-01 22:30 BRT == 2025-01-02 01:30 UTC
            ],
            "airline_icao": ["azu", "GLO", "TAM", "AZU", "GLO", "TAM"],
            "origin_icao": ["SBSP", "SBSP", "SBSP", "SBRJ", "BR-0569", "SBSP"],
            "dest_icao": ["SBRJ", "SBRJ", "SBRJ", "SBSP", "SBSP", "SBRJ"],
            "equipment_model": ["a320", "B738", None, "  ", "E295", "A319"],
            "seat_count": [174, 186, 0, -10, None, 144],
            "codeshare": [None, "LA3456", "", "   ", "AD9999", None],
            "dep_sched_utc": [
                brt_wall_to_utc(2025, 12, 31, 22, 30),
                brt_wall_to_utc(2024, 3, 1, 8, 15),
                brt_wall_to_utc(2025, 3, 1, 8, 15),
                brt_wall_to_utc(2025, 6, 20, 7, 0),
                brt_wall_to_utc(2025, 9, 8, 18, 0),
                brt_wall_to_utc(2025, 1, 1, 22, 30),
            ],
            "arr_sched_utc": [
                brt_wall_to_utc(2025, 12, 31, 23, 30),
                brt_wall_to_utc(2024, 3, 1, 9, 15),
                brt_wall_to_utc(2025, 3, 1, 8, 15),  # dur_sched_min == 0 edge case!
                brt_wall_to_utc(2025, 6, 20, 8, 0),
                brt_wall_to_utc(2025, 9, 8, 20, 0),
                brt_wall_to_utc(2025, 1, 1, 23, 30),
            ],
            "dur_sched_min": [60, 60, 0, 60, 120, 60],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "equipment_model": pl.String,
            "seat_count": pl.Int32,
            "codeshare": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
            "dur_sched_min": pl.Int64,
        },
    )

    out = build_schedule_and_calendar_features(flights, aerodromes_df=aero, holidays_df=hols)

    # Exact input row ordering preserved.
    assert out["flight_key"].to_list() == flights["flight_key"].to_list()
    assert out.schema["dep_hour_brt"] == pl.Int8

    rows = {r["flight_key"]: r for r in out.iter_rows(named=True)}

    # 1. Cross-year holiday eve at 2025-12-31 22:30 BRT (01:30 UTC on 2026-01-01):
    r_eve = rows["F_CROSS_YEAR_EVE"]
    assert r_eve["airline_icao"] == "AZU"
    assert r_eve["equipment_model"] == "A320"
    assert r_eve["dep_hour_brt"] == 22
    assert math.isclose(
        r_eve["dep_tod_sin"],
        math.sin(2.0 * math.pi * (22 * 60 + 30) / 1440.0),
        abs_tol=1e-12,
    )
    assert math.isclose(
        r_eve["dep_tod_cos"],
        math.cos(2.0 * math.pi * (22 * 60 + 30) / 1440.0),
        abs_tol=1e-12,
    )
    assert r_eve["is_holiday_brt"] == 0
    assert r_eve["is_holiday_eve_brt"] == 1
    assert r_eve["is_day_after_holiday_brt"] == 0
    assert r_eve["is_bridge_day_brt"] == 0
    assert r_eve["days_to_nearest_holiday_brt"] == 1
    # 2025-12-31 is day 365 of 365 -> doy_zero_based = 364 / 365.
    assert math.isclose(
        r_eve["dep_doy_sin"],
        math.sin(2.0 * math.pi * 364.0 / 365.0),
        abs_tol=1e-12,
    )

    # 2. Leap year 2024-03-01 (day 61 of 366) vs non-leap 2025-03-01 (day 60 of 365):
    r_leap = rows["F_LEAP_2024_MAR01"]
    r_nonleap = rows["F_NONLEAP_2025_MAR01"]
    assert math.isclose(
        r_leap["dep_doy_sin"],
        math.sin(2.0 * math.pi * 60.0 / 366.0),
        abs_tol=1e-12,
    )
    assert math.isclose(
        r_leap["dep_doy_cos"],
        math.cos(2.0 * math.pi * 60.0 / 366.0),
        abs_tol=1e-12,
    )
    assert math.isclose(
        r_nonleap["dep_doy_sin"],
        math.sin(2.0 * math.pi * 59.0 / 365.0),
        abs_tol=1e-12,
    )
    assert r_nonleap["dep_dow_brt"] == 6  # Saturday
    assert r_nonleap["is_weekend_brt"] == 1

    # Zero-duration, zero/negative/null seat_count, blank/null equipment_model, codeshare:
    assert r_nonleap["equipment_model"] == UNKNOWN_EQUIPMENT_TOKEN
    assert r_nonleap["seat_count"] is None
    assert r_nonleap["sched_block_min_per_100km"] is None
    assert r_nonleap["is_codeshare"] == 0
    assert r_leap["is_codeshare"] == 1

    expected_dist = haversine_distance_km(-23.6261, -46.6564, -22.9105, -43.1631)
    assert math.isclose(r_leap["route_distance_km"], expected_dist, rel_tol=0.0, abs_tol=1e-10)
    assert math.isclose(
        r_leap["sched_block_min_per_100km"],
        60.0 / (expected_dist / 100.0),
        rel_tol=0.0,
        abs_tol=1e-10,
    )

    # 3. Friday & Monday bridge days + OurAirports ident->canonical_icao resolution:
    r_fri = rows["F_FRI_BRIDGE"]
    assert r_fri["equipment_model"] == UNKNOWN_EQUIPMENT_TOKEN
    assert r_fri["seat_count"] is None
    assert r_fri["dep_dow_brt"] == 5
    assert r_fri["is_holiday_brt"] == 0
    assert r_fri["is_day_after_holiday_brt"] == 1
    assert r_fri["is_bridge_day_brt"] == 1
    assert r_fri["days_to_nearest_holiday_brt"] == 1

    r_mon = rows["F_MON_BRIDGE"]
    assert r_mon["origin_icao"] == "SBVC"  # Resolved from ident BR-0569!
    assert r_mon["origin_is_metro_hub"] == 0
    assert r_mon["dest_is_metro_hub"] == 1
    assert r_mon["seat_count"] is None
    assert r_mon["dep_dow_brt"] == 1
    assert r_mon["is_holiday_eve_brt"] == 1
    assert r_mon["is_bridge_day_brt"] == 1

    # 4. BRT midnight wrap: 2025-01-01 22:30 BRT (01:30 UTC on Jan 2) is still Jan 1 holiday!
    r_jan1 = rows["F_JAN01_NIGHT_BRT"]
    assert r_jan1["is_holiday_brt"] == 1
    assert r_jan1["days_to_nearest_holiday_brt"] == 0
    assert r_jan1["dep_doy_sin"] == 0.0
    assert r_jan1["dep_doy_cos"] == 1.0


@pytest.mark.unit
def test_empty_holidays_and_unmapped_icao_produce_zero_nan_or_inf() -> None:
    aero = _sample_aerodromes_df()
    empty_hols = pl.DataFrame(
        {"holiday_date": [], "holiday_name": []},
        schema={"holiday_date": pl.Date, "holiday_name": pl.String},
    )

    flights = pl.DataFrame(
        {
            "flight_key": ["UNMAPPED_ORIG", "KNOWN_ROUTE"],
            "airline_icao": ["AZU", "GLO"],
            "origin_icao": ["ZZZZ", "SBSP"],
            "dest_icao": ["SBSP", "SBRJ"],
            "dep_sched_utc": [
                datetime(2025, 7, 10, 15, 0, tzinfo=brt_wall_to_utc(2025, 1, 1).tzinfo),
                brt_wall_to_utc(2025, 2, 10, 9, 0),
            ],
            "arr_sched_utc": [
                datetime(2025, 7, 10, 16, 30, tzinfo=brt_wall_to_utc(2025, 1, 1).tzinfo),
                brt_wall_to_utc(2025, 2, 10, 10, 0),
            ],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
        },
    )

    out = build_schedule_and_calendar_features(
        flights,
        aerodromes_df=aero,
        holidays_df=empty_hols,
    )
    for col, dtype in out.schema.items():
        if dtype in (pl.Float32, pl.Float64):
            assert int(out[col].is_nan().fill_null(False).sum()) == 0
            assert int(out[col].is_infinite().fill_null(False).sum()) == 0

    unmapped = out.row(0, named=True)
    assert unmapped["origin_icao"] == "ZZZZ"
    assert unmapped["origin_elevation_ft"] is None
    assert unmapped["route_distance_km"] is None
    assert unmapped["sched_block_min_per_100km"] is None
    assert unmapped["origin_is_metro_hub"] == 0
    assert unmapped["dest_is_metro_hub"] == 1
    assert unmapped["is_holiday_brt"] == 0
    assert unmapped["is_holiday_eve_brt"] == 0
    assert unmapped["is_day_after_holiday_brt"] == 0
    assert unmapped["is_bridge_day_brt"] == 0
    assert unmapped["days_to_nearest_holiday_brt"] == MAX_HOLIDAY_DISTANCE_DAYS
