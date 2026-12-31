"""Unit tests for M1-14 blind holdout evaluation, censoring, re-run detection & ledger."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from flight_ml.domain import (
    CRITICALITY_ORDER,
    FEATURE_REGISTRY_V1,
    FeatureStep,
    HoldoutFirewallError,
    TargetName,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
    METAR_BR_FILENAME,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
)
from flight_ml.infrastructure.evaluation.cli import main as eval_cli_main
from flight_ml.infrastructure.evaluation.holdout_evaluation import (
    AIRPORT_GROUP_ORDER,
    BLIND_STATUS_FIRST_EVAL,
    BLIND_STATUS_NON_BLIND_NEW_VERSION,
    BLIND_STATUS_RERUN_SAME_VERSION,
    DEFAULT_HOLDOUT_EXPERIMENT_NAME,
    assign_origin_airport_groups,
    build_origin_airport_group_lookup,
    classify_origin_airport_group,
    compute_censoring_summary,
    encode_polars_features_for_bundle,
    run_blind_holdout_evaluation_from_interim,
    score_holdout_features_chunked,
)
from flight_ml.infrastructure.ml.champion_bundle import (
    ATOMIC_BUNDLE_SCHEMA_VERSION,
    AtomicChampionBundle,
    AtomicChampionMetadata,
    ServingCategoricalEncoder,
    ServingScoreCalibrator,
)
from flight_ml.infrastructure.ml.threshold_policy import DEFAULT_DECISION_THRESHOLDS_REL_PATH
from flight_ml.infrastructure.mlops.lineage import (
    build_feature_list_lineage,
    load_data_manifest_lineage,
    resolve_git_lineage,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker
from flight_ml.infrastructure.mlops.model_registry import (
    PromotionCheckResult,
    PromotionGateReport,
    build_model_version_lineage_tags,
    get_version_info,
    promote_challenger_to_champion,
    register_atomic_champion_candidate,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_MANIFEST_PATH = REPO_ROOT / DEFAULT_MANIFEST_REL_PATH
REAL_POLICY_PATH = REPO_ROOT / DEFAULT_DECISION_THRESHOLDS_REL_PATH


def _build_synthetic_aerodromes() -> pl.DataFrame:
    rows = [
        (
            1,
            "SBGR",
            "SBGR",
            "SBGR",
            "SBGR",
            "GRU",
            "large_airport",
            "Guarulhos",
            -23.43,
            -46.47,
            2460.0,
            "BR",
            "BR-SP",
            "Sao Paulo",
            True,
            True,
            "SBGR",
            100,
        ),
        (
            2,
            "SBSP",
            "SBSP",
            "SBSP",
            "SBSP",
            "CGH",
            "large_airport",
            "Congonhas",
            -23.63,
            -46.66,
            2630.0,
            "BR",
            "BR-SP",
            "Sao Paulo",
            True,
            True,
            "SBSP",
            100,
        ),
        (
            3,
            "SBGL",
            "SBGL",
            "SBGL",
            "SBGL",
            "GIG",
            "large_airport",
            "Galeao",
            -22.81,
            -43.25,
            30.0,
            "BR",
            "BR-RJ",
            "Rio",
            True,
            True,
            "SBGL",
            100,
        ),
        (
            4,
            "SBCF",
            "SBCF",
            "SBCF",
            "SBCF",
            "CNF",
            "large_airport",
            "Confins",
            -19.62,
            -43.97,
            2715.0,
            "BR",
            "BR-MG",
            "BH",
            True,
            True,
            "SBCF",
            100,
        ),
        (
            5,
            "SBFZ",
            "SBFZ",
            "SBFZ",
            "SBFZ",
            "FOR",
            "large_airport",
            "Fortaleza",
            -3.77,
            -38.53,
            82.0,
            "BR",
            "BR-CE",
            "Fortaleza",
            True,
            True,
            "SBFZ",
            100,
        ),
        (
            6,
            "SBVC",
            "BR-0569",
            "SBVC",
            "SBVC",
            "VDC",
            "medium_airport",
            "Vitoria da Conquista",
            -14.91,
            -40.91,
            2999.0,
            "BR",
            "BR-BA",
            "VDC",
            True,
            False,
            None,
            0,
        ),
    ]
    return pl.DataFrame(
        rows,
        schema={
            "airport_id": pl.Int64,
            "canonical_icao": pl.String,
            "ident": pl.String,
            "icao_code": pl.String,
            "gps_code": pl.String,
            "iata_code": pl.String,
            "airport_type": pl.String,
            "name": pl.String,
            "latitude_deg": pl.Float64,
            "longitude_deg": pl.Float64,
            "elevation_ft": pl.Float64,
            "iso_country": pl.String,
            "iso_region": pl.String,
            "municipality": pl.String,
            "scheduled_service": pl.Boolean,
            "has_metar_station": pl.Boolean,
            "metar_station_id": pl.String,
            "metar_observation_count": pl.Int64,
        },
        orient="row",
    )


def _build_synthetic_holidays() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "holiday_date": [
                date(2023, 1, 1),
                date(2024, 1, 1),
                date(2025, 1, 1),
                date(2026, 1, 1),
                date(2026, 4, 21),
            ],
            "holiday_name": ["New Year"] * 4 + ["Tiradentes"],
            "country_code": ["BR"] * 5,
            "year": [2023, 2024, 2025, 2026, 2026],
            "source": ["synthetic"] * 5,
        },
        schema={
            "holiday_date": pl.Date,
            "holiday_name": pl.String,
            "country_code": pl.String,
            "year": pl.Int32,
            "source": pl.String,
        },
    )


def _build_synthetic_interim_dataset(interim_dir: Path) -> dict[str, int]:
    """Create a complete synthetic 2023-2026 interim Parquet workspace (0 real rows)."""
    interim_dir.mkdir(parents=True, exist_ok=True)
    aero_df = _build_synthetic_aerodromes()
    hol_df = _build_synthetic_holidays()

    rng = np.random.default_rng(20260409)
    routes = [
        ("SBGR", "SBGL"),  # sp_metro
        ("SBSP", "SBCF"),  # sp_metro
        ("SBGL", "SBGR"),  # rj_metro
        ("SBCF", "SBGR"),  # other_major_hubs
        ("SBFZ", "SBGR"),  # other_large_airports
        ("SBVC", "SBGR"),  # medium_and_small_regional (no METAR!)
    ]
    airlines = ["SXA", "SXB", "SXC"]

    clean_rows: list[dict[str, Any]] = []
    sched_rows: list[dict[str, Any]] = []
    metar_rows: list[dict[str, Any]] = []

    def _add_flight(
        *,
        year: int,
        month: int,
        day: int,
        hour: int,
        seq: int,
        orig: str,
        dest: str,
        airline: str,
        cancelled: bool,
        sanitization_dropped: bool,
        severe_delay: bool,
    ) -> None:
        dep_utc = brt_wall_to_utc(year, month, day, hour, 0)
        arr_sched_utc = dep_utc + timedelta(minutes=90)
        fnum = f"{seq:04d}"
        fk = f"{airline}_{fnum}_{orig}_{dest}_{dep_utc.strftime('%Y%m%dT%H%MZ')}"
        sched_rows.append(
            {
                "flight_key": fk,
                "airline_icao": airline,
                "airline_name": f"SYNTH {airline}",
                "flight_number": fnum,
                "di_code": "0",
                "line_type": "N",
                "equipment_model": "S320",
                "seat_count": 180,
                "origin_icao": orig,
                "dest_icao": dest,
                "dep_sched_utc": dep_utc,
                "arr_sched_utc": arr_sched_utc,
                "dur_sched_min": 90,
                "flight_status": "CANCELADO" if cancelled else "REALIZADO",
                "is_cancelled": cancelled,
                "reference_date": date(year, month, day),
                "codeshare": None,
            }
        )
        if not cancelled and not sanitization_dropped:
            arr_delay = 85 if severe_delay else 5
            dep_delay = 70 if severe_delay else 2
            dep_act_utc = dep_utc + timedelta(minutes=dep_delay)
            arr_act_utc = arr_sched_utc + timedelta(minutes=arr_delay)
            clean_rows.append(
                {
                    "flight_key": fk,
                    "airline_icao": airline,
                    "airline_name": f"SYNTH {airline}",
                    "flight_number": fnum,
                    "di_code": "0",
                    "line_type": "N",
                    "equipment_model": "S320",
                    "seat_count": 180,
                    "origin_icao": orig,
                    "dest_icao": dest,
                    "dep_sched_utc": dep_utc,
                    "arr_sched_utc": arr_sched_utc,
                    "dep_act_utc": dep_act_utc,
                    "arr_act_utc": arr_act_utc,
                    "dur_sched_min": 90,
                    "dur_act_min": int((arr_act_utc - dep_act_utc).total_seconds() // 60),
                    "dep_delay_min": dep_delay,
                    "arr_delay_min": arr_delay,
                    "reference_date": date(year, month, day),
                    "codeshare": None,
                }
            )

    seq = 1
    # 2023-2024 training + 2025 calibration rows.
    for year, months in ((2023, (3, 9)), (2024, (4, 10)), (2025, (2, 6, 11))):
        for month in months:
            for idx in range(18):
                orig, dest = routes[idx % len(routes)]
                airline = airlines[idx % len(airlines)]
                _add_flight(
                    year=year,
                    month=month,
                    day=5 + (idx % 12),
                    hour=8 + (idx % 10),
                    seq=seq,
                    orig=orig,
                    dest=dest,
                    airline=airline,
                    cancelled=(idx % 17 == 0),
                    sanitization_dropped=False,
                    severe_delay=(idx % 4 == 0),
                )
                seq += 1

    # 2026 Jan-Oct holdout flights across multiple months, all 5 airport groups,
    # including a hand-picked replay crisis date (2026-04-09), cancellations, and
    # operated sanitization-excluded rows.
    expected_holdout_sched = 0
    expected_holdout_cancel = 0
    expected_holdout_clean = 0
    expected_holdout_excl = 0

    holdout_dates = [
        (2026, 1, 10),
        (2026, 4, 9),  # Hand-picked crisis date!
        (2026, 6, 25),  # Hand-picked crisis date!
        (2026, 9, 26),  # Hand-picked crisis date!
        (2026, 10, 15),
    ]
    for year, month, day in holdout_dates:
        for idx in range(24):
            orig, dest = routes[idx % len(routes)]
            airline = airlines[idx % len(airlines)]
            is_cancel = idx in (22, 23)
            is_excl = idx == 21
            is_severe = (idx % 4 == 0) or (month == 4 and day == 9 and idx % 2 == 0)
            _add_flight(
                year=year,
                month=month,
                day=day,
                hour=7 + (idx % 12),
                seq=seq,
                orig=orig,
                dest=dest,
                airline=airline,
                cancelled=is_cancel,
                sanitization_dropped=is_excl,
                severe_delay=is_severe,
            )
            expected_holdout_sched += 1
            if is_cancel:
                expected_holdout_cancel += 1
            elif is_excl:
                expected_holdout_excl += 1
            else:
                expected_holdout_clean += 1
            seq += 1

        # Add METAR bulletins for stations with METAR (not SBVC!) at T-3h.
        for station in ("SBGR", "SBSP", "SBGL", "SBCF", "SBFZ"):
            for hour in range(5, 19, 2):
                metar_rows.append(
                    {
                        "station_id": station,
                        "aerodrome_icao": station,
                        "valid_utc": brt_wall_to_utc(year, month, day, hour, 0),
                        "temp_c": 22.0,
                        "dewpoint_c": 18.0,
                        "relh_pct": 78.0,
                        "wind_dir_deg": 140.0,
                        "wind_speed_kt": float(rng.uniform(4.0, 14.0)),
                        "wind_gust_kt": None,
                        "precip_1h_in": 0.0,
                        "altimeter_inhg": 29.92,
                        "visibility_sm": 0.5 if (month == 6 and station == "SBSP") else 6.0,
                        "visibility_m": 804.67 if (month == 6 and station == "SBSP") else 9656.06,
                        "skyc1": "VV" if (month == 6 and station == "SBSP") else "FEW",
                        "skyc2": None,
                        "skyc3": None,
                        "skyc4": None,
                        "skyl1": 200.0 if (month == 6 and station == "SBSP") else 3000.0,
                        "skyl2": None,
                        "skyl3": None,
                        "skyl4": None,
                        "ceiling_ft": 200.0 if (month == 6 and station == "SBSP") else None,
                        "wxcodes": "FG" if (month == 6 and station == "SBSP") else None,
                        "has_fog_mist": (month == 6 and station == "SBSP"),
                    }
                )

    # Inject out-of-scope post-holdout 2026-11-01 01:00 BRT flight (must be excluded!).
    _add_flight(
        year=2026,
        month=11,
        day=1,
        hour=1,
        seq=9999,
        orig="SBGR",
        dest="SBGL",
        airline="SXA",
        cancelled=False,
        sanitization_dropped=False,
        severe_delay=True,
    )

    clean_df = pl.DataFrame(clean_rows)
    sched_df = pl.DataFrame(sched_rows)
    metar_df = pl.DataFrame(
        metar_rows,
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
        },
    )

    clean_df.write_parquet(interim_dir / VRA_CLEAN_FILENAME)
    sched_df.write_parquet(interim_dir / VRA_SCHEDULED_FILENAME)
    metar_df.write_parquet(interim_dir / METAR_BR_FILENAME)
    aero_df.write_parquet(interim_dir / AERODROMES_BR_FILENAME)
    hol_df.write_parquet(interim_dir / HOLIDAYS_BR_FILENAME)

    return {
        "holdout_clean": expected_holdout_clean,
        "holdout_scheduled": expected_holdout_sched,
        "holdout_cancelled": expected_holdout_cancel,
        "holdout_excluded": expected_holdout_excl,
    }


def _build_synthetic_champion_bundle(
    *,
    seed: int = 42,
    platt_b: float = -0.05,
) -> AtomicChampionBundle:
    """Create a fast synthetic 77-feature AtomicChampionBundle matching FEATURE_REGISTRY_V1."""
    feature_cols = FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    cat_cols = tuple(c for c in feature_cols if FEATURE_REGISTRY_V1.get(c).is_categorical)
    vocabs = {
        "airline_icao": {"SXA": 0, "SXB": 1, "SXC": 2},
        "origin_icao": {"SBCF": 0, "SBFZ": 1, "SBGL": 2, "SBGR": 3, "SBSP": 4, "SBVC": 5},
        "dest_icao": {"SBCF": 0, "SBFZ": 1, "SBGL": 2, "SBGR": 3, "SBSP": 4, "SBVC": 5},
        "equipment_model": {"S320": 0, "UNKNOWN": 1},
    }
    encoder = ServingCategoricalEncoder(
        feature_columns=feature_cols,
        categorical_columns=cat_cols,
        vocabularies=vocabs,
    )

    rng = np.random.default_rng(seed)
    n_rows = 120
    x_train = rng.normal(0.0, 1.0, size=(n_rows, len(feature_cols))).astype(np.float64)
    y_train = (x_train[:, 4] + 0.5 * rng.normal(size=n_rows) > 0.6).astype(np.int8)
    for col_idx, col_name in enumerate(feature_cols):
        if col_name in vocabs:
            x_train[:, col_idx] = rng.integers(0, len(vocabs[col_name]), size=n_rows).astype(
                np.float64
            )

    cat_indices = [feature_cols.index(c) for c in cat_cols]
    ds = lgb.Dataset(
        x_train,
        label=y_train,
        feature_name=list(feature_cols),
        categorical_feature=cat_indices,
        free_raw_data=False,
    )
    booster = lgb.train(
        {
            "objective": "binary",
            "boosting": "gbdt",
            "learning_rate": 0.1,
            "num_leaves": 7,
            "min_data_in_leaf": 8,
            "seed": seed,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": 1,
            "verbose": -1,
        },
        ds,
        num_boost_round=8,
    )
    calibrator = ServingScoreCalibrator(
        method="platt",
        platt_a=-1.0,
        platt_b=platt_b,
        sklearn_parity_max_abs_diff=0.0,
    )
    manifest_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)
    feature_lineage = build_feature_list_lineage(
        feature_cols,
        step=FeatureStep.STEP_3_WEATHER_METAR,
    )
    git_lineage = resolve_git_lineage(REPO_ROOT)

    metadata = AtomicChampionMetadata(
        schema_version=ATOMIC_BUNDLE_SCHEMA_VERSION,
        model_config_id="synthetic_step3_holdout_test",
        target_column=TargetName.Y_SEV60.value,
        feature_step=FeatureStep.STEP_3_WEATHER_METAR.value,
        feature_registry_version=FEATURE_REGISTRY_V1.version,
        feature_registry_schema_hash=FEATURE_REGISTRY_V1.schema_hash,
        feature_list_sha256=feature_lineage.feature_list_sha256,
        feature_columns=feature_cols,
        categorical_columns=cat_cols,
        calibrator_method="platt",
        num_trees=booster.num_trees(),
        num_leaves=7,
        training_window="2023-2024 synthetic",
        training_window_start_utc="2023-01-01T03:00:00+00:00",
        training_window_end_utc="2024-12-30T03:00:00+00:00",
        training_arrival_cutoff_utc="2025-01-01T01:00:00+00:00",
        training_rows=72,
        train_arrivals_in_2025_or_later=0,
        calibration_window="2025 synthetic",
        calibration_window_start_utc="2025-01-01T03:00:00+00:00",
        calibration_window_end_utc="2025-12-30T03:00:00+00:00",
        calibration_arrival_cutoff_utc="2026-01-01T01:00:00+00:00",
        calibration_rows=54,
        calibration_arrivals_in_2026_or_later=0,
        holdout_rows_accessed=0,
        data_manifest_sha256=manifest_lineage.manifest_sha256,
        git_commit=git_lineage.commit,
        git_dirty=git_lineage.dirty,
    )
    return AtomicChampionBundle(
        booster=booster,
        encoder=encoder,
        calibrator=calibrator,
        metadata=metadata,
        feature_list_artifact=feature_lineage.to_artifact_dict(),
        data_manifest_artifact=manifest_lineage.to_artifact_dict(),
    )


def _register_and_promote_synthetic_champion(
    tracker: Mlflow3SqliteTracker,
    *,
    model_name: str,
    bundle: AtomicChampionBundle,
    run_name: str,
) -> str:
    manifest_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)
    feature_lineage = build_feature_list_lineage(
        bundle.metadata.feature_columns,
        step=FeatureStep.STEP_3_WEATHER_METAR,
    )
    git_lineage = resolve_git_lineage(REPO_ROOT)
    version_tags = build_model_version_lineage_tags(
        metadata=bundle.metadata,
        data_manifest_lineage=manifest_lineage,
        feature_lineage=feature_lineage,
        git_lineage=git_lineage,
    )
    reg = register_atomic_champion_candidate(
        tracker=tracker,
        model_name=model_name,
        experiment_name="synthetic-champion-reg",
        run_name=run_name,
        bundle=bundle,
        version_tags=version_tags,
    )
    gate = PromotionGateReport(
        checks=(
            PromotionCheckResult(
                name="synthetic_ok",
                passed=True,
                summary="pass",
                details={},
            ),
        )
    )
    dec = promote_challenger_to_champion(
        tracker=tracker,
        model_name=model_name,
        candidate_version=reg.version_info.version,
        gate_report=gate,
    )
    assert dec.promoted is True
    return reg.version_info.version


@pytest.mark.unit
def test_origin_airport_group_taxonomy_and_canonical_resolution() -> None:
    assert classify_origin_airport_group("SBGR", "large_airport") == "sp_metro"
    assert classify_origin_airport_group("sbsp", "large_airport") == "sp_metro"
    assert classify_origin_airport_group("SBKP", "large_airport") == "sp_metro"
    assert classify_origin_airport_group("SBGL", "large_airport") == "rj_metro"
    assert classify_origin_airport_group("SBRJ", "medium_airport") == "rj_metro"
    assert classify_origin_airport_group("SBCF", "large_airport") == "other_major_hubs"
    assert classify_origin_airport_group("SBBR", "large_airport") == "other_major_hubs"
    assert classify_origin_airport_group("SBFZ", "large_airport") == "other_large_airports"
    assert classify_origin_airport_group("SBVC", "medium_airport") == "medium_and_small_regional"
    assert classify_origin_airport_group("SDXX", None) == "medium_and_small_regional"

    aero_df = _build_synthetic_aerodromes()
    lookup = build_origin_airport_group_lookup(aero_df)
    assigned = assign_origin_airport_groups(
        pl.Series("origin_icao", ["SBGR", "SBGL", "SBCF", "SBFZ", "BR-0569", "SBZZ"]),
        lookup,
    )
    assert assigned.tolist() == [
        "sp_metro",
        "rj_metro",
        "other_major_hubs",
        "other_large_airports",
        "medium_and_small_regional",
        "medium_and_small_regional",
    ]


@pytest.mark.unit
def test_compute_censoring_summary_exact_math_and_error_bounds() -> None:
    summary = compute_censoring_summary(
        scheduled_flights=1000,
        cancelled_flights=25,
        clean_evaluated_flights=965,
    )
    assert summary.operated_scheduled_flights == 975
    assert summary.operated_sanitization_excluded_flights == 10
    assert math.isclose(summary.cancellation_censoring_rate, 0.025)
    assert math.isclose(summary.total_censored_or_excluded_rate, 0.035)

    empty = compute_censoring_summary(
        scheduled_flights=0,
        cancelled_flights=0,
        clean_evaluated_flights=0,
    )
    assert empty.cancellation_censoring_rate == 0.0

    with pytest.raises(ValueError, match="cannot exceed"):
        compute_censoring_summary(
            scheduled_flights=10,
            cancelled_flights=11,
            clean_evaluated_flights=0,
        )


@pytest.mark.unit
def test_chunked_polars_encoding_matches_serving_encoder_bit_for_bit() -> None:
    bundle = _build_synthetic_champion_bundle(seed=99)
    feature_cols = bundle.encoder.feature_columns
    cat_cols = set(bundle.encoder.categorical_columns)
    rng = np.random.default_rng(777)

    n_rows = 30
    data: dict[str, Any] = {}
    for col in feature_cols:
        if col == "airline_icao":
            # Include an unseen category ("UNSEEN") and a None to verify NaN parity!
            data[col] = ["SXA", "SXB", "UNSEEN", None, "SXC"] * 6
        elif col in cat_cols:
            data[col] = ["SBGR", "SBSP", "UNKNOWN_ICAO", None, "SBCF"] * 6
        elif col == "metar_missing":
            data[col] = [0, 1] * 15
        else:
            vals: list[float | None] = [float(v) for v in rng.normal(0.0, 2.0, size=n_rows)]
            vals[3] = None
            data[col] = vals

    df = pl.DataFrame(data)
    x_polars = encode_polars_features_for_bundle(df, bundle.encoder)
    x_serving = bundle.encoder.transform_rows(df.to_dicts())
    assert np.array_equal(x_polars, x_serving, equal_nan=True)

    _, raw_probs, cal_probs, parity_n, parity_diff = score_holdout_features_chunked(
        df,
        bundle,
        chunk_size=7,
        num_threads=1,
        parity_sample_size=20,
    )
    assert parity_n == 20
    assert parity_diff <= 1e-12
    assert raw_probs.shape == (n_rows,)
    assert cal_probs.shape == (n_rows,)
    assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))


@pytest.mark.unit
def test_end_to_end_blind_holdout_rerun_flagging_and_new_version_disclosure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    interim_dir = tmp_path / "data" / "interim"
    processed_dir = tmp_path / "data" / "processed"
    report_path = tmp_path / "docs" / "reports" / "holdout_evaluation_2026.json"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = tmp_path / "mlartifacts"
    model_name = "flight-disruption-t2h-synth"

    counts = _build_synthetic_interim_dataset(interim_dir)
    tracker = Mlflow3SqliteTracker(tracking_uri, base_dir=tmp_path, artifact_root=artifact_root)
    bundle_v1 = _build_synthetic_champion_bundle(seed=101, platt_b=-0.05)
    v1 = _register_and_promote_synthetic_champion(
        tracker,
        model_name=model_name,
        bundle=bundle_v1,
        run_name="synth_v1",
    )
    assert v1 == "1"

    # ------------------------------------------------------------------
    # Run 1: First-ever blind evaluation of champion v1
    # ------------------------------------------------------------------
    res1 = run_blind_holdout_evaluation_from_interim(
        repo_root=REPO_ROOT,
        confirm_final_evaluation=True,
        interim_dir=interim_dir,
        processed_dir=processed_dir,
        manifest_path=REAL_MANIFEST_PATH,
        policy_path=REAL_POLICY_PATH,
        tracking_uri=tracking_uri,
        artifact_root=artifact_root,
        model_name=model_name,
        output_report_path=report_path,
        chunk_size=32,
        num_threads=1,
    )
    rep1 = res1.report
    gov1 = rep1.governance
    ov1 = rep1.overall_calibrated

    assert gov1.champion_version == "1"
    assert gov1.is_rerun is False
    assert gov1.rerun_count == 0
    assert gov1.run_sequence_for_version == 1
    assert gov1.holdout_blind_status == BLIND_STATUS_FIRST_EVAL
    assert gov1.is_holdout_still_blind is True
    assert gov1.evaluated_at_utc == gov1.first_evaluated_at_utc
    assert gov1.manifest_hashes["matches_champion_manifest"] is True
    assert gov1.mlflow_run_id is not None
    assert gov1.encoding_parity_max_abs_diff <= 1e-12
    assert len(rep1.evaluation_history) == 1

    # Exact row conservation & censoring accounting (2026-11-01 row excluded!).
    assert ov1.row_count == counts["holdout_clean"]
    assert ov1.censoring.scheduled_flights == counts["holdout_scheduled"]
    assert ov1.censoring.cancelled_flights == counts["holdout_cancelled"]
    assert ov1.censoring.operated_sanitization_excluded_flights == counts["holdout_excluded"]
    assert math.isclose(
        ov1.censoring.cancellation_censoring_rate,
        counts["holdout_cancelled"] / counts["holdout_scheduled"],
    )
    assert ov1.metrics is not None
    assert ov1.bss_cal_2025_prior is not None
    assert rep1.overall_raw_uncalibrated.metrics is not None

    # Monthly and airport-group conservation.
    assert sum(m.row_count for m in rep1.monthly) == counts["holdout_clean"]
    assert sum(m.censoring.scheduled_flights for m in rep1.monthly) == counts["holdout_scheduled"]
    assert [g.slice_id for g in rep1.airport_groups] == list(AIRPORT_GROUP_ORDER)
    assert sum(g.row_count for g in rep1.airport_groups) == counts["holdout_clean"]
    assert (
        sum(g.censoring.scheduled_flights for g in rep1.airport_groups)
        == (counts["holdout_scheduled"])
    )
    assert rep1.replay_crisis_comparison["is_representative_of_average_performance"] is False
    assert "hand-picked" in rep1.replay_crisis_comparison["disclaimer"].lower()
    assert rep1.frozen_threshold_evaluation["tuned_on_holdout"] is False
    assert set(rep1.frozen_threshold_evaluation["levels"].keys()) == {
        lvl.value for lvl in CRITICALITY_ORDER
    }

    # Verify committed JSON contains zero row-level data identifiers.
    persisted_text = report_path.read_text(encoding="utf-8")
    assert "flight_key" not in persisted_text
    assert "flight_number" not in persisted_text
    persisted = json.loads(persisted_text)
    assert persisted["overall_calibrated"]["metrics"]["calibration_curve_quantile"]["bins"]
    assert persisted["overall_calibrated"]["metrics"]["calibration_curve_uniform"]["bins"]

    # Verify MLflow 3 model version tags on v1.
    mv1_after_run1 = get_version_info(tracker, model_name, "1")
    assert mv1_after_run1.tags["holdout.evaluated_count"] == "1"
    assert mv1_after_run1.tags["holdout.is_rerun"] == "false"
    assert mv1_after_run1.tags["holdout.first_evaluated_at_utc"] == gov1.evaluated_at_utc

    # ------------------------------------------------------------------
    # Run 2: Repeat run for SAME version v1 via CLI -> flagged as re-run
    # ------------------------------------------------------------------
    rc_rerun = eval_cli_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "evaluate-holdout",
            "--confirm-final-evaluation",
            "--interim-dir",
            str(interim_dir),
            "--processed-dir",
            str(processed_dir),
            "--manifest",
            str(REAL_MANIFEST_PATH),
            "--policy",
            str(REAL_POLICY_PATH),
            "--tracking-uri",
            tracking_uri,
            "--artifact-root",
            str(artifact_root),
            "--model-name",
            model_name,
            "--output-report",
            str(report_path),
            "--chunk-size",
            "32",
            "--num-threads",
            "1",
        ]
    )
    assert rc_rerun == 0
    stdout_rerun = capsys.readouterr().out
    assert "RE-RUN DETECTED" in stdout_rerun

    persisted_run2 = json.loads(report_path.read_text(encoding="utf-8"))
    gov2 = persisted_run2["governance"]
    assert gov2["is_rerun"] is True
    assert gov2["rerun_count"] == 1  # Zero double-counting between JSON and MLflow!
    assert gov2["run_sequence_for_version"] == 2
    assert gov2["holdout_blind_status"] == BLIND_STATUS_RERUN_SAME_VERSION
    assert gov2["is_holdout_still_blind"] is False
    assert gov2["first_evaluated_at_utc"] == gov1.evaluated_at_utc
    assert len(persisted_run2["evaluation_history"]) == 2

    mv1_after_run2 = get_version_info(tracker, model_name, "1")
    assert mv1_after_run2.tags["holdout.evaluated_count"] == "2"
    assert mv1_after_run2.tags["holdout.is_rerun"] == "true"
    assert mv1_after_run2.tags["holdout.first_evaluated_at_utc"] == gov1.evaluated_at_utc

    # --fail-on-rerun exits non-zero cleanly.
    rc_blocked = eval_cli_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "evaluate-holdout",
            "--confirm-final-evaluation",
            "--fail-on-rerun",
            "--interim-dir",
            str(interim_dir),
            "--processed-dir",
            str(processed_dir),
            "--manifest",
            str(REAL_MANIFEST_PATH),
            "--policy",
            str(REAL_POLICY_PATH),
            "--tracking-uri",
            tracking_uri,
            "--artifact-root",
            str(artifact_root),
            "--model-name",
            model_name,
            "--output-report",
            str(report_path),
        ]
    )
    assert rc_blocked == 1
    assert "RE-RUN DETECTED" in capsys.readouterr().err

    # Even if the JSON ledger file is deleted, MLflow 3 STILL flags a re-run!
    report_path.unlink()
    with pytest.raises(HoldoutFirewallError, match="RE-RUN DETECTED"):
        run_blind_holdout_evaluation_from_interim(
            repo_root=REPO_ROOT,
            confirm_final_evaluation=True,
            interim_dir=interim_dir,
            processed_dir=processed_dir,
            manifest_path=REAL_MANIFEST_PATH,
            policy_path=REAL_POLICY_PATH,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            model_name=model_name,
            output_report_path=report_path,
            fail_on_rerun=True,
        )

    # ------------------------------------------------------------------
    # Run 3: New champion version v2 -> NOT a rerun of v2, but NON-BLIND!
    # ------------------------------------------------------------------
    bundle_v2 = _build_synthetic_champion_bundle(seed=202, platt_b=-0.08)
    v2 = _register_and_promote_synthetic_champion(
        tracker,
        model_name=model_name,
        bundle=bundle_v2,
        run_name="synth_v2",
    )
    assert v2 == "2"

    res3 = run_blind_holdout_evaluation_from_interim(
        repo_root=REPO_ROOT,
        confirm_final_evaluation=True,
        interim_dir=interim_dir,
        processed_dir=processed_dir,
        manifest_path=REAL_MANIFEST_PATH,
        policy_path=REAL_POLICY_PATH,
        tracking_uri=tracking_uri,
        artifact_root=artifact_root,
        model_name=model_name,
        output_report_path=report_path,
        experiment_name=DEFAULT_HOLDOUT_EXPERIMENT_NAME,
        chunk_size=32,
        num_threads=1,
    )
    gov3 = res3.report.governance
    assert gov3.champion_version == "2"
    assert gov3.is_rerun is False
    assert gov3.run_sequence_for_version == 1
    assert gov3.holdout_blind_status == BLIND_STATUS_NON_BLIND_NEW_VERSION
    assert gov3.is_holdout_still_blind is False
    assert gov3.prior_evaluated_versions == ("1",)
    assert "not blind" in gov3.blindness_disclosure.lower()


@pytest.mark.unit
def test_cli_evaluate_holdout_requires_explicit_confirmation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = eval_cli_main(["--repo-root", str(tmp_path), "evaluate-holdout"])
    assert rc == 1
    assert "confirm" in capsys.readouterr().err.lower()
