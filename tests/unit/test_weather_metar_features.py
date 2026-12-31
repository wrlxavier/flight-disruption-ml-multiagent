"""Unit tests for domain METAR/window validators and causal T-2 h METAR features (`M1-06`)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl
import pytest

from flight_ml.domain import (
    METAR_ASOF_TOLERANCE,
    METAR_ASOF_TOLERANCE_HOURS,
    InvalidFeatureParameterError,
    InvalidSnapshotError,
    InvalidTimestampError,
    PostCutoffFeatureError,
    validate_causal_window,
    validate_metar_tolerance,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import ingest_auxiliary_datasets
from flight_ml.infrastructure.data.synthetic import SyntheticDatasetSummary
from flight_ml.infrastructure.data.vra_sanitizer import sanitize_vra_dataset
from flight_ml.infrastructure.features import (
    SNAPSHOT_METAR_MISSING_COLUMN,
    WEATHER_DEST_VALUE_COLUMNS,
    WEATHER_METAR_OUTPUT_COLUMNS,
    WEATHER_OBSERVATION_TIMESTAMP_COLUMNS,
    WEATHER_ORIGIN_VALUE_COLUMNS,
    build_weather_metar_features,
    build_weather_metar_index,
    query_weather_metar_features,
    validate_weather_metar_features,
)


def _make_metar(rows: list[dict[str, Any]]) -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        "aerodrome_icao": pl.String(),
        "valid_utc": pl.Datetime("us", "UTC"),
        "visibility_sm": pl.Float64(),
        "ceiling_ft": pl.Float64(),
        "has_fog_mist": pl.Boolean(),
        "wxcodes": pl.String(),
        "wind_speed_kt": pl.Float64(),
        "temp_c": pl.Float64(),
        "dewpoint_c": pl.Float64(),
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)


def _make_targets(rows: list[tuple[str, str, str, datetime]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "flight_key": [r[0] for r in rows],
            "origin_icao": [r[1] for r in rows],
            "dest_icao": [r[2] for r in rows],
            "dep_sched_utc": [r[3] for r in rows],
        },
        schema={
            "flight_key": pl.String(),
            "origin_icao": pl.String(),
            "dest_icao": pl.String(),
            "dep_sched_utc": pl.Datetime("us", "UTC"),
        },
    )


def _make_aerodromes() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "airport_id": [1, 2, 3],
            "canonical_icao": ["SBSP", "SBRJ", "SBVC"],
            "ident": ["SBSP", "SBRJ", "BR-0569"],
            "icao_code": ["SBSP", "SBRJ", "SBVC"],
            "gps_code": ["SBSP", "SBRJ", "SBVC"],
            "name": ["Congonhas", "Santos Dumont", "Vitoria da Conquista"],
            "iso_region": ["BR-SP", "BR-RJ", "BR-BA"],
            "municipality": ["Sao Paulo", "Rio de Janeiro", "Vitoria da Conquista"],
        }
    )


# ---------------------------------------------------------------------------
# 1. Domain tolerance & causal window validators
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_domain_metar_tolerance_and_causal_window_validators() -> None:
    assert METAR_ASOF_TOLERANCE_HOURS == 2
    assert METAR_ASOF_TOLERANCE.total_seconds() == 7200.0

    assert validate_metar_tolerance(timedelta(0)) == timedelta(0)
    assert validate_metar_tolerance(timedelta(hours=2)) == timedelta(hours=2)
    assert validate_causal_window(timedelta(minutes=30)) == timedelta(minutes=30)

    with pytest.raises(InvalidFeatureParameterError):
        validate_metar_tolerance(timedelta(seconds=-1))
    with pytest.raises(InvalidFeatureParameterError):
        validate_metar_tolerance(2)  # type: ignore[arg-type]

    with pytest.raises(InvalidFeatureParameterError):
        validate_causal_window(timedelta(0))
    with pytest.raises(InvalidFeatureParameterError):
        validate_causal_window(timedelta(minutes=-5))
    with pytest.raises(InvalidFeatureParameterError):
        validate_causal_window("2h")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Clear-sky wxcodes=null vs missing-METAR null encoding (Refinement #1)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_clear_sky_null_wxcodes_yields_zero_while_missing_metar_yields_null() -> None:
    dep_sched = datetime(2025, 6, 15, 14, 0, tzinfo=UTC)
    cutoff = dep_sched - timedelta(hours=2)  # 12:00 UTC

    # SBSP matched clear-sky METAR: wxcodes=None, ceiling_ft=None, has_fog_mist=False.
    # SBAC has NO METAR station at all -> dest_metar_missing == 1.
    metar_df = _make_metar(
        [
            {
                "aerodrome_icao": "SBSP",
                "valid_utc": cutoff - timedelta(minutes=15),
                "visibility_sm": 6.21,
                "ceiling_ft": None,
                "has_fog_mist": False,
                "wxcodes": None,
                "wind_speed_kt": 8.0,
                "temp_c": 22.0,
                "dewpoint_c": 14.0,
            }
        ]
    )

    targets = _make_targets([("F_CLEAR_VS_MISS", "SBSP", "SBAC", dep_sched)])
    out = build_weather_metar_features(targets, metar_df=metar_df)
    assert tuple(out.columns) == ("flight_key", *WEATHER_METAR_OUTPUT_COLUMNS)
    assert SNAPSHOT_METAR_MISSING_COLUMN == "metar_missing"

    row = out.row(0, named=True)
    # Matched clear-sky origin: indicators MUST be 0 (not null), ceiling stays None (unlimited).
    assert row["origin_metar_missing"] == 0
    assert row["origin_visibility_sm"] == pytest.approx(6.21)
    assert row["origin_ceiling_ft"] is None
    assert row["origin_has_fog_mist"] == 0
    assert row["origin_has_thunderstorm"] == 0
    assert row["origin_has_precip"] == 0
    assert row["origin_wind_speed_kt"] == pytest.approx(8.0)
    assert row["origin_temp_c"] == pytest.approx(22.0)
    assert row["origin_dewpoint_spread_c"] == pytest.approx(8.0)

    # Unmatched destination: ALL 8 weather columns MUST be None (never zero-imputed!).
    assert row["dest_metar_missing"] == 1
    for col in WEATHER_DEST_VALUE_COLUMNS:
        assert row[col] is None, f"Expected None for missing dest column {col!r}, got {row[col]!r}"

    # Composite metar_missing == origin_metar_missing | dest_metar_missing == 1.
    assert row["metar_missing"] == 1


# ---------------------------------------------------------------------------
# 3. Finiteness-only dewpoint spread validation (Refinement #2)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_negative_dewpoint_spread_sensor_noise_is_accepted_while_non_finite_rejected() -> None:
    dep_sched = datetime(2025, 7, 1, 12, 0, tzinfo=UTC)
    cutoff = dep_sched - timedelta(hours=2)

    metar_df = _make_metar(
        [
            {
                "aerodrome_icao": "SBSP",
                "valid_utc": cutoff - timedelta(minutes=10),
                "visibility_sm": 0.25,
                "ceiling_ft": 100.0,
                "has_fog_mist": True,
                "wxcodes": "FG",
                "wind_speed_kt": 3.0,
                "temp_c": 15.0,
                "dewpoint_c": 15.5,  # Small negative spread (-0.5 C) from ASOS rounding noise
            },
            {
                "aerodrome_icao": "SBRJ",
                "valid_utc": cutoff - timedelta(minutes=5),
                "visibility_sm": 6.21,
                "ceiling_ft": None,
                "has_fog_mist": False,
                "wxcodes": None,
                "wind_speed_kt": 7.0,
                "temp_c": 24.0,
                "dewpoint_c": 20.0,
            },
        ]
    )
    targets = _make_targets([("F_NEG_SPREAD", "SBSP", "SBRJ", dep_sched)])
    out = build_weather_metar_features(targets, metar_df=metar_df)
    assert out["origin_dewpoint_spread_c"][0] == pytest.approx(-0.5)
    assert out["metar_missing"][0] == 0
    validate_weather_metar_features(out, expect_flight_key=True)

    # Non-finite NaN or inf in dewpoint spread MUST fail validation.
    with pytest.raises(InvalidSnapshotError, match="non-finite"):
        validate_weather_metar_features(
            out.with_columns(pl.lit(float("nan")).alias("origin_dewpoint_spread_c"))
        )
    with pytest.raises(InvalidSnapshotError, match="non-finite"):
        validate_weather_metar_features(
            out.with_columns(pl.lit(float("-inf")).alias("origin_dewpoint_spread_c"))
        )


# ---------------------------------------------------------------------------
# 4. WMO wxcodes regexes, canonical ICAO mapping, and row-order invariance
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_wxcodes_classification_canonical_icao_and_order_preservation() -> None:
    t0 = datetime(2025, 8, 10, 14, 0, tzinfo=UTC)
    c0 = t0 - timedelta(hours=2)

    metar_df = _make_metar(
        [
            # BR-0569 resolves to canonical SBVC via aerodromes_df!
            {
                "aerodrome_icao": "BR-0569",
                "valid_utc": c0 - timedelta(minutes=20),
                "visibility_sm": 2.5,
                "ceiling_ft": 800.0,
                "has_fog_mist": False,
                "wxcodes": "-TSRA",
                "wind_speed_kt": 18.0,
                "temp_c": 25.0,
                "dewpoint_c": 23.0,
            },
            {
                "aerodrome_icao": "SBSP",
                "valid_utc": c0 - timedelta(minutes=30),
                "visibility_sm": 5.0,
                "ceiling_ft": 1500.0,
                "has_fog_mist": False,
                "wxcodes": "VCSH",
                "wind_speed_kt": 10.0,
                "temp_c": 19.0,
                "dewpoint_c": 16.0,
            },
            {
                "aerodrome_icao": "SBRJ",
                "valid_utc": c0 - timedelta(minutes=5),
                "visibility_sm": 4.0,
                "ceiling_ft": None,
                "has_fog_mist": False,
                "wxcodes": "HZ FU",  # Haze/smoke only: neither TS, precip, nor FG/BR
                "wind_speed_kt": 6.0,
                "temp_c": 28.0,
                "dewpoint_c": 18.0,
            },
            {
                "aerodrome_icao": "SBRJ",
                "valid_utc": c0 + timedelta(hours=3),
                "visibility_sm": 6.21,
                "ceiling_ft": 2000.0,
                "has_fog_mist": False,
                "wxcodes": "VCTS",  # Thunderstorm in vicinity, no RA
                "wind_speed_kt": 12.0,
                "temp_c": 27.0,
                "dewpoint_c": 22.0,
            },
        ]
    )
    aero = _make_aerodromes()
    idx = build_weather_metar_index(metar_df, aerodromes_df=aero)

    # Unsorted targets with lowercase/whitespace codes & alias BR-0569 -> SBVC.
    targets = _make_targets(
        [
            ("F_LATE", "sbrj", " sbsp ", t0 + timedelta(hours=3, minutes=10)),
            ("F_EARLY", " sbvc ", "SBRJ", t0),
        ]
    )
    out = query_weather_metar_features(targets, idx, aerodromes_df=aero)
    assert out["flight_key"].to_list() == ["F_LATE", "F_EARLY"]

    # F_LATE: SBRJ at c0+3h10m matches VCTS (TS=1, precip=0, fog=0); SBSP > 2h stale -> missing!
    r_late = out.row(0, named=True)
    assert r_late["origin_metar_missing"] == 0
    assert r_late["origin_has_thunderstorm"] == 1
    assert r_late["origin_has_precip"] == 0
    assert r_late["origin_has_fog_mist"] == 0
    assert r_late["dest_metar_missing"] == 1
    assert r_late["metar_missing"] == 1

    # F_EARLY: SBVC matched BR-0569 (-TSRA -> TS=1, precip=1); SBRJ matched HZ FU (all 0).
    r_early = out.row(1, named=True)
    assert r_early["origin_metar_missing"] == 0
    assert r_early["origin_has_thunderstorm"] == 1
    assert r_early["origin_has_precip"] == 1
    assert r_early["origin_ceiling_ft"] == pytest.approx(800.0)
    assert r_early["dest_metar_missing"] == 0
    assert r_early["dest_has_thunderstorm"] == 0
    assert r_early["dest_has_precip"] == 0
    assert r_early["dest_has_fog_mist"] == 0
    assert r_early["metar_missing"] == 0


# ---------------------------------------------------------------------------
# 5. Empty frames, input guards, and validator negative controls
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_empty_tables_input_guards_and_validator_rejections() -> None:
    empty_metar = _make_metar([])
    empty_idx = build_weather_metar_index(empty_metar)
    assert empty_idx.observation_count == 0

    empty_targets = _make_targets([])
    out_empty = query_weather_metar_features(empty_targets, empty_idx)
    assert out_empty.height == 0
    assert tuple(out_empty.columns) == ("flight_key", *WEATHER_METAR_OUTPUT_COLUMNS)

    out_empty_obs = query_weather_metar_features(
        empty_targets,
        empty_idx,
        include_observation_timestamps=True,
    )
    assert tuple(out_empty_obs.columns) == (
        "flight_key",
        *WEATHER_METAR_OUTPUT_COLUMNS,
        *WEATHER_OBSERVATION_TIMESTAMP_COLUMNS,
    )

    # Non-empty target against empty METAR -> all missing = 1, all values null.
    dep = datetime(2025, 5, 1, 12, 0, tzinfo=UTC)
    target = _make_targets([("F_NO_METAR", "SBSP", "SBRJ", dep)])
    out_miss = query_weather_metar_features(target, empty_idx, include_observation_timestamps=True)
    assert out_miss["origin_metar_missing"][0] == 1
    assert out_miss["dest_metar_missing"][0] == 1
    assert out_miss["metar_missing"][0] == 1
    assert out_miss["_origin_metar_valid_utc"][0] is None
    assert out_miss["_dest_metar_valid_utc"][0] is None

    # Validator MUST reject helper observation timestamp columns if passed as model features!
    with pytest.raises(InvalidSnapshotError, match="observation timestamp helper"):
        validate_weather_metar_features(out_miss, expect_flight_key=True)

    clean_miss = out_miss.select(["flight_key", *WEATHER_METAR_OUTPUT_COLUMNS])
    validate_weather_metar_features(clean_miss, expect_flight_key=True)

    # Validator rejects forbidden post-cutoff columns.
    with pytest.raises(PostCutoffFeatureError):
        validate_weather_metar_features(clean_miss.with_columns(pl.lit(0).alias("arr_delay_min")))

    # Validator rejects composite metar_missing disagreement.
    with pytest.raises(InvalidSnapshotError, match="disagrees"):
        validate_weather_metar_features(
            clean_miss.with_columns(pl.lit(0, dtype=pl.Int8).alias("metar_missing"))
        )

    # Validator rejects non-null weather value when origin_metar_missing == 1 (no zero-imputation).
    with pytest.raises(InvalidSnapshotError, match="must not be zero-imputed"):
        validate_weather_metar_features(
            clean_miss.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("origin_visibility_sm"))
        )

    # Validator rejects negative visibility/ceiling/wind when present.
    matched_metar = _make_metar(
        [
            {
                "aerodrome_icao": "SBSP",
                "valid_utc": dep - timedelta(hours=2),
                "visibility_sm": 5.0,
                "ceiling_ft": 500.0,
                "has_fog_mist": False,
                "wxcodes": None,
                "wind_speed_kt": 5.0,
                "temp_c": 20.0,
                "dewpoint_c": 15.0,
            },
            {
                "aerodrome_icao": "SBRJ",
                "valid_utc": dep - timedelta(hours=2),
                "visibility_sm": 5.0,
                "ceiling_ft": 500.0,
                "has_fog_mist": False,
                "wxcodes": None,
                "wind_speed_kt": 5.0,
                "temp_c": 20.0,
                "dewpoint_c": 15.0,
            },
        ]
    )
    matched_out = build_weather_metar_features(target, metar_df=matched_metar)
    with pytest.raises(InvalidSnapshotError, match="negative"):
        validate_weather_metar_features(
            matched_out.with_columns(pl.lit(-0.1).alias("origin_visibility_sm"))
        )
    with pytest.raises(InvalidSnapshotError, match="Matched weather indicator"):
        validate_weather_metar_features(
            matched_out.with_columns(pl.lit(None, dtype=pl.Int8).alias("origin_has_thunderstorm"))
        )

    # Also verify multi-row (height > 1) Polars validation branch catches identical defects.
    clean_miss_2 = pl.concat([clean_miss, clean_miss], how="vertical")
    matched_out_2 = pl.concat([matched_out, matched_out], how="vertical")
    with pytest.raises(InvalidSnapshotError, match="disagrees"):
        validate_weather_metar_features(
            clean_miss_2.with_columns(pl.lit(0, dtype=pl.Int8).alias("metar_missing"))
        )
    with pytest.raises(InvalidSnapshotError, match="must not be zero-imputed"):
        validate_weather_metar_features(
            clean_miss_2.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("origin_visibility_sm"))
        )
    with pytest.raises(InvalidSnapshotError, match="negative"):
        validate_weather_metar_features(
            matched_out_2.with_columns(pl.lit(-0.1).alias("origin_visibility_sm"))
        )
    with pytest.raises(InvalidSnapshotError, match="Matched weather indicator"):
        validate_weather_metar_features(
            matched_out_2.with_columns(pl.lit(None, dtype=pl.Int8).alias("origin_has_thunderstorm"))
        )

    # Duplicate (aerodrome_icao, valid_utc) rejected at index build time.
    dup_metar = pl.concat([matched_metar.head(1), matched_metar.head(1)])
    with pytest.raises(ValueError, match="duplicate"):
        build_weather_metar_index(dup_metar)

    # Naive datetime rejected in both METAR and targets.
    naive_metar = matched_metar.with_columns(pl.col("valid_utc").dt.replace_time_zone(None))
    with pytest.raises(InvalidTimestampError):
        build_weather_metar_index(naive_metar)

    naive_target = target.with_columns(pl.col("dep_sched_utc").dt.replace_time_zone(None))
    with pytest.raises(InvalidTimestampError):
        query_weather_metar_features(naive_target, empty_idx)

    # Source NaN float rejected at index build time.
    nan_metar = matched_metar.with_columns(pl.lit(math.nan).alias("temp_c"))
    with pytest.raises(InvalidSnapshotError, match="non-finite"):
        build_weather_metar_index(nan_metar)


# ---------------------------------------------------------------------------
# 6. End-to-end M0-09 synthetic fixtures ('VV ' + upper ceiling + SBAC missing)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_synthetic_end_to_end_vv_ceiling_and_regional_metar_missing(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    sanitized = sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)
    aux = ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        holidays_csv=synthetic_raw_dataset.output_dir / synthetic_raw_dataset.holidays_file,
        write_outputs=False,
    )

    idx = build_weather_metar_index(aux.metar_df, aerodromes_df=aux.aerodromes_df)
    out = query_weather_metar_features(
        sanitized.scheduled_df,
        idx,
        aerodromes_df=aux.aerodromes_df,
    )
    assert out.height == sanitized.scheduled_df.height
    validate_weather_metar_features(out, expect_flight_key=True)

    # Flights involving SBAC (regional airport with no METAR file) MUST have metar_missing == 1.
    sbac_joined = sanitized.scheduled_df.select(["flight_key", "origin_icao", "dest_icao"]).join(
        out, on="flight_key", how="inner"
    )
    sbac_dest = sbac_joined.filter(pl.col("dest_icao") == "SBAC")
    assert sbac_dest.height > 0
    assert sbac_dest["dest_metar_missing"].min() == 1
    assert sbac_dest["metar_missing"].min() == 1
    for col in WEATHER_DEST_VALUE_COLUMNS:
        assert sbac_dest[col].null_count() == sbac_dest.height

    # Verify matched 'VV ' record from M0-09 propagates a valid numeric ceiling_ft at T-2h.
    vv_rows = aux.metar_df.filter((pl.col("skyc1") == "VV") & pl.col("ceiling_ft").is_not_null())
    assert vv_rows.height > 0
    vv_sample = vv_rows.row(0, named=True)
    vv_target = _make_targets(
        [
            (
                "T_VV_CHECK",
                str(vv_sample["aerodrome_icao"]),
                "SBAC",
                vv_sample["valid_utc"] + timedelta(hours=2, minutes=10),
            )
        ]
    )
    vv_out = query_weather_metar_features(vv_target, idx, aerodromes_df=aux.aerodromes_df)
    assert vv_out["origin_metar_missing"][0] == 0
    assert vv_out["origin_ceiling_ft"][0] == pytest.approx(float(vv_sample["ceiling_ft"]))
    for col in WEATHER_ORIGIN_VALUE_COLUMNS:
        assert col in vv_out.columns
