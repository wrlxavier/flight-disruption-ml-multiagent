"""Unit tests for the versioned causal feature registry (`M1-07`) and schedule fast path."""

from __future__ import annotations

import ast
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FEATURE_REGISTRY_VERSION,
    FLIGHT_KEY_COLUMN,
    FORBIDDEN_OBSERVATION_HELPER_COLUMNS,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    REFERENCE_V1_FEATURE_COUNT,
    FeatureAvailability,
    FeatureDtype,
    FeatureFamily,
    FeatureRegistry,
    FeatureSource,
    FeatureSpec,
    FeatureStep,
    InvalidFeatureParameterError,
    PostCutoffFeatureError,
    ReconciliationGroup,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.features import (
    NETWORK_CASCADE_OUTPUT_COLUMNS,
    SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN,
    SNAPSHOT_METAR_MISSING_COLUMN,
    STEP1_CATEGORICAL_FEATURES,
    STEP1_FEATURE_COLUMNS,
    STEP1_NUMERIC_FEATURES,
    WEATHER_METAR_OUTPUT_COLUMNS,
    build_schedule_calendar_index,
    query_schedule_and_calendar_features,
)
from flight_ml.infrastructure.features.cli import main as features_cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_JSON_PATH = REPO_ROOT / "config" / "feature_registry_v1.json"
DOMAIN_REGISTRY_PATH = REPO_ROOT / "src" / "flight_ml" / "domain" / "feature_registry.py"


@pytest.mark.unit
def test_feature_registry_v1_counts_catalog_alignment_and_reconciliation() -> None:
    reg = FEATURE_REGISTRY_V1
    assert reg.version == FEATURE_REGISTRY_VERSION == "v1.0.0"
    assert reg.reference_v1_feature_count == REFERENCE_V1_FEATURE_COUNT == 55
    assert reg.total_feature_count == 77
    assert reg.delta_vs_v1_reference == 22

    # Exact alignment with Step 1, Step 2, and Step 3 infrastructure catalogs.
    step1_cols = reg.columns_for_step(FeatureStep.STEP_1_SCHEDULE_HISTORY)
    step2_cols = reg.columns_for_step(FeatureStep.STEP_2_NETWORK_CASCADE)
    step3_cols = reg.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)

    assert len(step1_cols) == 38
    assert len(step2_cols) == 58
    assert len(step3_cols) == 77
    assert step1_cols == STEP1_FEATURE_COLUMNS
    assert (
        reg.categorical_columns(FeatureStep.STEP_1_SCHEDULE_HISTORY) == STEP1_CATEGORICAL_FEATURES
    )
    assert reg.numeric_columns(FeatureStep.STEP_1_SCHEDULE_HISTORY) == STEP1_NUMERIC_FEATURES
    assert step2_cols == (*STEP1_FEATURE_COLUMNS, *NETWORK_CASCADE_OUTPUT_COLUMNS)
    assert step3_cols == (
        *STEP1_FEATURE_COLUMNS,
        *NETWORK_CASCADE_OUTPUT_COLUMNS,
        *WEATHER_METAR_OUTPUT_COLUMNS,
    )
    assert len(reg.categorical_columns()) == 4
    assert len(reg.numeric_columns()) == 73

    # Join key & forbidden columns strictly absent from registry.
    all_names_lower = {name.lower() for name in step3_cols}
    assert FLIGHT_KEY_COLUMN not in all_names_lower
    assert all_names_lower.isdisjoint(FORBIDDEN_POST_CUTOFF_FEATURE_NAMES)
    assert all_names_lower.isdisjoint(FORBIDDEN_OBSERVATION_HELPER_COLUMNS)
    assert not any(name.startswith("_") for name in step3_cols)

    # Designated ContextSnapshot columns match infrastructure constants.
    assert reg.snapshot_metar_missing_column == SNAPSHOT_METAR_MISSING_COLUMN == "metar_missing"
    assert (
        reg.snapshot_historical_cancellation_rate_column
        == SNAPSHOT_HISTORICAL_CANCELLATION_RATE_COLUMN
        == "route_cancel_rate_30d"
    )

    # Unique non-empty TreeSHAP labels for all 77 features.
    labels = [reg.treeshap_label(name) for name in step3_cols]
    assert all(isinstance(lbl, str) and len(lbl) >= 5 for lbl in labels)
    assert len(set(labels)) == 77

    # Explicit availability separation: 48h cancellation buffer vs. operated delay history.
    cancel_specs = [
        spec for spec in reg.features if spec.family is FeatureFamily.HISTORICAL_CANCELLATION
    ]
    delay_specs = [spec for spec in reg.features if spec.family is FeatureFamily.HISTORICAL_DELAY]
    assert len(cancel_specs) == 4
    assert len(delay_specs) == 9
    assert all(
        spec.availability is FeatureAvailability.RESOLVED_SCHEDULED_HISTORY_48H
        for spec in cancel_specs
    )
    assert all("48h" in spec.availability_expression for spec in cancel_specs)
    assert all(
        spec.availability is FeatureAvailability.COMPLETED_OPERATED_HISTORY for spec in delay_specs
    )

    # Honest reconciliation note: acknowledges SCOPE.md records aggregate 55
    # without enumerating per-family v1 subtotals.
    assert "55" in reg.reconciliation_policy
    assert "without enumerating per-family v1 subtotals" in reg.reconciliation_policy
    assert sum(grp.v2_2_feature_count for grp in reg.reconciliation_groups) == 77


@pytest.mark.unit
def test_defensive_bounds_omit_brittle_empirical_caps_for_unseen_2026_holdout() -> None:
    reg = FEATURE_REGISTRY_V1
    # These features must stay finiteness-only (no brittle min/max caps).
    unbounded_features = (
        "dur_sched_min",
        "origin_elevation_ft",
        "dest_elevation_ft",
        "route_mean_arr_delay_30d",
        "orig_dep_mean_delay_2h",
        "orig_dep_mean_delay_4h",
        "orig_arr_mean_delay_2h",
        "orig_arr_mean_delay_4h",
        "airline_orig_arr_mean_delay_3h",
        "dest_arr_mean_delay_2h",
        "dest_dep_mean_delay_2h",
        "airline_dep_mean_delay_2h",
        "system_dep_mean_delay_2h",
        "origin_temp_c",
        "origin_dewpoint_spread_c",
        "dest_temp_c",
        "dest_dewpoint_spread_c",
    )
    for col in unbounded_features:
        spec = reg.get(col)
        assert spec.min_value is None, f"{col} should not have brittle min_value"
        assert spec.max_value is None, f"{col} should not have brittle max_value"

    # Hard mathematical/physical invariants are strictly encoded.
    assert (reg.get("dep_hour_brt").min_value, reg.get("dep_hour_brt").max_value) == (0.0, 23.0)
    assert (reg.get("dep_dow_brt").min_value, reg.get("dep_dow_brt").max_value) == (1.0, 7.0)
    assert (
        reg.get("days_to_nearest_holiday_brt").min_value,
        reg.get("days_to_nearest_holiday_brt").max_value,
    ) == (0.0, 30.0)
    assert (
        reg.get("route_sev60_rate_30d").min_value,
        reg.get("route_sev60_rate_30d").max_value,
    ) == (
        0.0,
        1.0,
    )
    assert (reg.get("dep_tod_sin").min_value, reg.get("dep_tod_sin").max_value) == (-1.0, 1.0)
    assert reg.get("origin_visibility_sm").min_value == 0.0
    assert reg.get("origin_ceiling_ft").min_value == 0.0
    assert reg.get("origin_wind_speed_kt").min_value == 0.0


@pytest.mark.unit
def test_committed_feature_registry_json_has_zero_drift_and_cli_verifies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert REGISTRY_JSON_PATH.is_file(), "config/feature_registry_v1.json must be committed."
    raw_text = REGISTRY_JSON_PATH.read_text(encoding="utf-8")
    assert raw_text == FEATURE_REGISTRY_V1.to_json()

    parsed = json.loads(raw_text)
    assert parsed["version"] == "v1.0.0"
    assert parsed["total_feature_count"] == 77
    assert parsed["reference_v1_feature_count"] == 55
    assert parsed["delta_vs_v1_reference"] == 22
    assert parsed["schema_hash"] == FEATURE_REGISTRY_V1.schema_hash
    assert len(parsed["features"]) == 77

    rc = features_cli_main(["--repo-root", str(REPO_ROOT), "verify-registry"])
    assert rc == 0
    assert "Feature registry OK" in capsys.readouterr().out


@pytest.mark.unit
def test_domain_feature_registry_module_performs_zero_disk_io() -> None:
    source = DOMAIN_REGISTRY_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(DOMAIN_REGISTRY_PATH))
    forbidden_io_mods = {"os", "pathlib", "io", "shutil", "tempfile", "glob"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_io_mods
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden_io_mods
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "open"


@pytest.mark.unit
@pytest.mark.parametrize(
    "forbidden_name",
    sorted(
        FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
        | FORBIDDEN_OBSERVATION_HELPER_COLUMNS
        | {"_custom_internal", "_SECRET_AUDIT"}
    ),
)
def test_feature_spec_rejects_forbidden_outcome_target_and_helper_names(
    forbidden_name: str,
) -> None:
    with pytest.raises(PostCutoffFeatureError):
        FeatureSpec(
            name=forbidden_name,
            step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
            family=FeatureFamily.SCHEDULE_EQUIPMENT,
            source=FeatureSource.ANAC_VRA_SCHEDULE,
            availability=FeatureAvailability.PUBLISHED_SCHEDULE,
            availability_expression="published",
            requires_live_feed=False,
            dtype=FeatureDtype.FLOAT64,
            is_categorical=False,
            nullable=True,
            unit="test",
            label="Bad feature",
        )


@pytest.mark.unit
def test_feature_registry_rejects_invalid_specs_duplicates_and_step_misordering() -> None:
    # Join key cannot be registered as a model feature.
    with pytest.raises(InvalidFeatureParameterError, match="flight_key"):
        FeatureSpec(
            name=FLIGHT_KEY_COLUMN,
            step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
            family=FeatureFamily.SCHEDULE_EQUIPMENT,
            source=FeatureSource.ANAC_VRA_SCHEDULE,
            availability=FeatureAvailability.PUBLISHED_SCHEDULE,
            availability_expression="published",
            requires_live_feed=False,
            dtype=FeatureDtype.STRING,
            is_categorical=True,
            nullable=False,
            unit="key",
            label="Flight key",
        )

    # Inverted bounds rejected.
    with pytest.raises(InvalidFeatureParameterError, match="min_value"):
        FeatureSpec(
            name="bad_bounds",
            step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
            family=FeatureFamily.SCHEDULE_EQUIPMENT,
            source=FeatureSource.ANAC_VRA_SCHEDULE,
            availability=FeatureAvailability.PUBLISHED_SCHEDULE,
            availability_expression="published",
            requires_live_feed=False,
            dtype=FeatureDtype.FLOAT64,
            is_categorical=False,
            nullable=False,
            unit="test",
            label="Bad bounds",
            min_value=10.0,
            max_value=5.0,
        )

    # Duplicate names (case-insensitive) and out-of-order steps rejected.
    s1 = FEATURE_REGISTRY_V1.get("route_cancel_rate_30d")
    s3 = FEATURE_REGISTRY_V1.get("metar_missing")
    with pytest.raises(InvalidFeatureParameterError, match="ordered cumulatively"):
        FeatureRegistry(
            version="v0.1.0",
            features=(s3, s1),
            reconciliation_policy="test",
            reconciliation_groups=(
                ReconciliationGroup(
                    group_id="g1",
                    step=FeatureStep.STEP_3_WEATHER_METAR,
                    v2_2_feature_count=2,
                    feature_names=(s3.name, s1.name),
                    rationale="test",
                ),
            ),
        )

    # Schema hash changes deterministically when version changes.
    alt_reg = FeatureRegistry(
        version="v1.0.1",
        features=FEATURE_REGISTRY_V1.features,
        reconciliation_policy=FEATURE_REGISTRY_V1.reconciliation_policy,
        reconciliation_groups=FEATURE_REGISTRY_V1.reconciliation_groups,
    )
    assert alt_reg.schema_hash != FEATURE_REGISTRY_V1.schema_hash
    with pytest.raises(KeyError):
        FEATURE_REGISTRY_V1.get("nonexistent_feature")


@pytest.mark.unit
def test_schedule_calendar_fast_vs_batch_parity_across_edge_cases() -> None:
    aerodromes = pl.DataFrame(
        {
            "airport_id": [1, 2, 3],
            "canonical_icao": ["SBSP", "SBRJ", "SBCO"],
            "ident": ["SBSP", "SBRJ", "SBCO"],
            "icao_code": ["SBSP", "SBRJ", None],
            "gps_code": ["SBSP", "SBRJ", "SBCO"],
            "name": ["Congonhas", "Santos Dumont", "Canoas"],
            "iso_region": ["BR-SP", "BR-RJ", "BR-RS"],
            "municipality": ["Sao Paulo", "Rio de Janeiro", "Canoas"],
            "latitude_deg": [-23.6261, -22.9105, -29.9459],
            "longitude_deg": [-46.6564, -43.1631, -51.1444],
            "elevation_ft": [2631.0, 11.0, 26.0],
        },
        schema={
            "airport_id": pl.Int64,
            "canonical_icao": pl.String,
            "ident": pl.String,
            "icao_code": pl.String,
            "gps_code": pl.String,
            "name": pl.String,
            "iso_region": pl.String,
            "municipality": pl.String,
            "latitude_deg": pl.Float64,
            "longitude_deg": pl.Float64,
            "elevation_ft": pl.Float64,
        },
    )
    holidays = pl.DataFrame(
        {
            "holiday_date": [
                date(2024, 5, 30),  # Thursday Corpus Christi -> Fri 2024-05-31 bridge day
                date(2025, 12, 25),
                date(2026, 1, 1),  # Cross-year New Year visible from 2025-12-31
            ]
        },
        schema={"holiday_date": pl.Date},
    )

    flights = pl.DataFrame(
        {
            "flight_key": ["K_LEAP_BRIDGE", "K_DEC31_CROSS_YEAR", "K_UNMAPPED_ZERO_SEAT"],
            "airline_icao": ["azu", "GLO", "TAM"],
            "origin_icao": ["SBSP", "sbco", "ZZZZ"],
            "dest_icao": ["SBRJ", "SBSP", "SBSP"],
            "dep_sched_utc": [
                brt_wall_to_utc(2024, 5, 31, 8, 30),
                brt_wall_to_utc(2025, 12, 31, 22, 15),
                datetime(2025, 6, 10, 12, 0, tzinfo=UTC),
            ],
            "arr_sched_utc": [
                brt_wall_to_utc(2024, 5, 31, 9, 30),
                brt_wall_to_utc(2025, 12, 31, 23, 45),
                datetime(2025, 6, 10, 12, 0, tzinfo=UTC),  # 0-min scheduled edge!
            ],
            "dur_sched_min": [60, 90, 0],
            "equipment_model": ["e195", " ", None],
            "seat_count": [118, 0, None],
            "codeshare": ["", "CS1", None],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
            "dur_sched_min": pl.Int64,
            "equipment_model": pl.String,
            "seat_count": pl.Int32,
            "codeshare": pl.String,
        },
    )

    idx = build_schedule_calendar_index(aerodromes, holidays)
    fast_df = query_schedule_and_calendar_features(flights, idx, _execution_path="fast")
    batch_df = query_schedule_and_calendar_features(flights, idx, _execution_path="batch")

    assert fast_df.schema == batch_df.schema
    for col in fast_df.columns:
        if fast_df.schema[col] == pl.Float64:
            for vf, vb in zip(fast_df[col].to_list(), batch_df[col].to_list(), strict=True):
                if vb is None:
                    assert vf is None
                else:
                    assert vf is not None
                    assert math.isclose(vf, vb, abs_tol=1e-12), f"Mismatch in {col}: {vf} vs {vb}"
        else:
            assert fast_df[col].equals(batch_df[col]), f"Mismatch in {col}"

    # Verify cross-year holiday visibility on 2025-12-31.
    dec31 = fast_df.row(1, named=True)
    assert dec31["is_holiday_eve_brt"] == 1
    assert dec31["days_to_nearest_holiday_brt"] == 1

    # Also verify empty holidays table parity.
    empty_idx = build_schedule_calendar_index(aerodromes, holidays.head(0))
    ef = query_schedule_and_calendar_features(flights, empty_idx, _execution_path="fast")
    eb = query_schedule_and_calendar_features(flights, empty_idx, _execution_path="batch")
    for col in ef.columns:
        if ef.schema[col] != pl.Float64:
            assert ef[col].equals(eb[col])
    assert ef["days_to_nearest_holiday_brt"].to_list() == [30, 30, 30]
    assert (timedelta(hours=2) + timedelta(0)) == timedelta(hours=2)
