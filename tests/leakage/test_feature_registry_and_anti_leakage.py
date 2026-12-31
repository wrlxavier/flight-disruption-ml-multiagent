"""End-to-end anti-leakage, future-perturbation, parity, and `make features` suite (`M1-07`).

Proves, rather than assumes, that zero features see the future across all 77
registered features and both training and serving execution paths:
1. Target, outcome, post-cutoff, and ``_``-prefixed helper columns cannot appear
   in any feature matrix (tested on both single-row scalar and multi-row batch
   validators, plus structural input quarantine on ``vra_clean`` inputs).
2. Global AND per-flight future-perturbation & future-deletion invariance across
   all 77 features — with explicit non-triviality assertions (``> 0`` mutated
   and ``> 0`` deleted rows per source table), airborne vs. post-cutoff flight
   distinction, row-order shuffling & appended future target invariance, and
   27-day ANAC lag perturbation invariance.
3. Adversarial leaky-canary proof demonstrating that a deliberately leaky
   feature builder fails the perturbation harness loudly and identifies the
   leaking column(s).
4. Single point-in-time entrypoint train/serve parity (``<= 1e-12``) across
   ``batch``, ``fast``, 1-row serving, and :func:`build_context_snapshot`
   (including active self-exclusion on ``historical_rates`` fast path).
5. End-to-end offline ``make features`` CLI execution on M0-09 synthetic
   fixtures proving zero holdout rows accessed, zero target columns in feature
   matrices, cross-year statutory holiday preservation on 2025-12-31, domain
   target parity, zero train arrival leaks, and deterministic SHA-256 hashes.
"""

from __future__ import annotations

import ast
import json
import math
import random
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import polars as pl
import pytest

from flight_ml.domain import (
    ANAC_VRA_PUBLICATION_LAG,
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    FORBIDDEN_OBSERVATION_HELPER_COLUMNS,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    HOLDOUT_START_UTC,
    LIVE_FEED_LAG,
    FeatureStep,
    InvalidSnapshotError,
    PostCutoffFeatureError,
    ScheduledFlight,
    TargetOutcomes,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import ingest_auxiliary_datasets
from flight_ml.infrastructure.data.synthetic import SyntheticDatasetSummary
from flight_ml.infrastructure.data.vra_sanitizer import sanitize_vra_dataset
from flight_ml.infrastructure.features import (
    FEATURE_MATRIX_MANIFEST_FILENAME,
    FEATURES_BRIDGE_FILENAME,
    FEATURES_TRAIN_FILENAME,
    FEATURES_VAL_2025_FILENAME,
    HISTORICAL_RATE_OUTPUT_COLUMNS,
    TARGETS_DEV_FILENAME,
    build_context_snapshot,
    build_historical_rate_index,
    build_point_in_time_feature_index,
    build_point_in_time_features,
    query_historical_rates,
    validate_feature_matrix,
)
from flight_ml.infrastructure.features.cli import main as features_cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]


def _assert_feature_frames_close(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    abs_tol: float = 1e-12,
) -> None:
    assert left.columns == right.columns
    assert left.schema == right.schema
    assert left.height == right.height
    for col in left.columns:
        if left.schema[col] == pl.Float64:
            for idx, (vl, vr) in enumerate(
                zip(left[col].to_list(), right[col].to_list(), strict=True)
            ):
                if vl is None:
                    assert vr is None, f"Null mismatch in {col}[{idx}]: None vs {vr}"
                else:
                    assert vr is not None, f"Null mismatch in {col}[{idx}]: {vl} vs None"
                    assert math.isclose(vl, vr, abs_tol=abs_tol), (
                        f"Numerical drift in {col}[{idx}]: {vl!r} vs {vr!r}"
                    )
        else:
            assert left[col].equals(right[col]), f"Value mismatch in column {col!r}"


def _find_diverging_columns(baseline: pl.DataFrame, candidate: pl.DataFrame) -> list[str]:
    diverging: list[str] = []
    for col in baseline.columns:
        if col not in candidate.columns:
            diverging.append(col)
            continue
        if not baseline[col].equals(candidate[col]):
            diverging.append(col)
    return diverging


def _assert_perturbation_invariant(
    builder: Callable[
        [pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame],
        pl.DataFrame,
    ],
    *,
    targets: pl.DataFrame,
    clean_df: pl.DataFrame,
    sched_df: pl.DataFrame,
    metar_df: pl.DataFrame,
    cutoff_max: datetime,
    history_lag: timedelta = LIVE_FEED_LAG,
) -> None:
    """Reusable future-perturbation & future-deletion verifier with non-triviality checks."""
    baseline = builder(targets, clean_df, sched_df, metar_df)

    # 1. Perturb post-cutoff rows (handling airborne flights without deleting realized departures).
    cancel_cutoff = cutoff_max - max(history_lag, timedelta(hours=48))
    delay_cutoff = cutoff_max - history_lag

    clean_post_dep_mask = pl.col("dep_act_utc") > cutoff_max
    clean_post_arr_mask = pl.col("arr_act_utc") > delay_cutoff
    sched_post_mask = pl.max_horizontal("dep_sched_utc", "arr_sched_utc") > cancel_cutoff
    metar_post_mask = pl.col("valid_utc") > cutoff_max

    mutated_clean_count = clean_df.filter(clean_post_dep_mask | clean_post_arr_mask).height
    mutated_sched_count = sched_df.filter(sched_post_mask).height
    mutated_metar_count = metar_df.filter(metar_post_mask).height
    assert mutated_clean_count > 0, "Non-triviality failure: 0 clean rows mutated"
    assert mutated_sched_count > 0, "Non-triviality failure: 0 scheduled rows mutated"
    assert mutated_metar_count > 0, "Non-triviality failure: 0 METAR rows mutated"

    perturbed_clean = clean_df.with_columns(
        pl.when(clean_post_dep_mask)
        .then(pl.lit(2800, dtype=pl.Int64))
        .otherwise(pl.col("dep_delay_min"))
        .alias("dep_delay_min"),
        pl.when(clean_post_arr_mask)
        .then(pl.lit(2800, dtype=pl.Int64))
        .otherwise(pl.col("arr_delay_min"))
        .alias("arr_delay_min"),
        pl.when(pl.col("arr_act_utc") > cutoff_max)
        .then(pl.col("arr_act_utc") + pl.duration(hours=6))
        .otherwise(pl.col("arr_act_utc"))
        .alias("arr_act_utc"),
    )
    perturbed_sched = sched_df.with_columns(
        pl.when(sched_post_mask)
        .then(~pl.col("is_cancelled"))
        .otherwise(pl.col("is_cancelled"))
        .alias("is_cancelled")
    )
    perturbed_metar = metar_df.with_columns(
        pl.when(metar_post_mask)
        .then(pl.lit(0.01))
        .otherwise(pl.col("visibility_sm"))
        .alias("visibility_sm"),
        pl.when(metar_post_mask)
        .then(pl.lit(50.0))
        .otherwise(pl.col("ceiling_ft"))
        .alias("ceiling_ft"),
        pl.when(metar_post_mask)
        .then(pl.lit(True))
        .otherwise(pl.col("has_fog_mist"))
        .alias("has_fog_mist"),
        pl.when(metar_post_mask)
        .then(pl.lit("+TSRA FG"))
        .otherwise(pl.col("wxcodes"))
        .alias("wxcodes"),
        pl.when(metar_post_mask)
        .then(pl.lit(88.0))
        .otherwise(pl.col("wind_speed_kt"))
        .alias("wind_speed_kt"),
    )

    # Also corrupt target rows' own post-cutoff outcome columns + inject synthetic targets.
    corrupted_targets = targets.with_columns(
        pl.lit(2800, dtype=pl.Int64).alias("arr_delay_min"),
        pl.lit(2800, dtype=pl.Int64).alias("dep_delay_min"),
        pl.lit(1, dtype=pl.Int8).alias("y_sev60"),
        pl.lit(1, dtype=pl.Int8).alias("y_sev45"),
        pl.lit(1, dtype=pl.Int8).alias("y_del15"),
        pl.lit(True, dtype=pl.Boolean).alias("is_cancelled"),
    )

    perturbed_out = builder(corrupted_targets, perturbed_clean, perturbed_sched, perturbed_metar)
    pert_diff = _find_diverging_columns(baseline, perturbed_out)
    assert pert_diff == [], f"Future-perturbation leak detected in column(s): {pert_diff}"

    # 2. Delete fully post-cutoff rows (while retaining airborne flights' realized departures
    #    with corrupted post-cutoff arrivals).
    deleted_clean = perturbed_clean.filter(pl.col("dep_act_utc") <= cutoff_max)
    deleted_sched = sched_df.filter(~sched_post_mask)
    deleted_metar = metar_df.filter(~metar_post_mask)

    assert clean_df.height - deleted_clean.height > 0, "Non-triviality failure: 0 clean deleted"
    assert sched_df.height - deleted_sched.height > 0, "Non-triviality failure: 0 sched deleted"
    assert metar_df.height - deleted_metar.height > 0, "Non-triviality failure: 0 METAR deleted"

    deleted_out = builder(targets, deleted_clean, deleted_sched, deleted_metar)
    del_diff = _find_diverging_columns(baseline, deleted_out)
    assert del_diff == [], f"Future-deletion leak detected in column(s): {del_diff}"


# ---------------------------------------------------------------------------
# 1. Target, outcome, and helper-column exclusion (single-row & batch paths)
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_target_outcome_and_helper_columns_cannot_appear_in_feature_matrix(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    sanitized = sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)
    aux = ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        holidays_csv=synthetic_raw_dataset.output_dir / synthetic_raw_dataset.holidays_file,
        write_outputs=False,
    )
    index = build_point_in_time_feature_index(
        history_clean=sanitized.clean_df,
        history_scheduled=sanitized.scheduled_df,
        metar_df=aux.metar_df,
        aerodromes_df=aux.aerodromes_df,
        holidays_df=aux.holidays_df,
    )

    # Pass a vra_clean frame carrying post-cutoff outcomes AND explicit target columns.
    dirty_targets = sanitized.clean_df.head(5).with_columns(
        pl.lit(1, dtype=pl.Int8).alias("y_sev60"),
        pl.lit(1, dtype=pl.Int8).alias("y_sev45"),
        pl.lit(1, dtype=pl.Int8).alias("y_del15"),
        pl.lit(False, dtype=pl.Boolean).alias("is_cancelled"),
    )
    clean_matrix = build_point_in_time_features(dirty_targets, index=index)
    assert tuple(clean_matrix.columns) == (
        FLIGHT_KEY_COLUMN,
        *FEATURE_REGISTRY_V1.columns_for_step(),
    )
    assert {c.lower() for c in clean_matrix.columns}.isdisjoint(FORBIDDEN_POST_CUTOFF_FEATURE_NAMES)
    assert not any(c.startswith("_") for c in clean_matrix.columns)

    # Verify BOTH height==1 (scalar fast path) and height>1 (vectorized batch path) validators
    # reject every forbidden target/outcome/helper column with PostCutoffFeatureError.
    for sample in (clean_matrix.head(1), clean_matrix):
        for forbidden_col in sorted(
            FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
            | FORBIDDEN_OBSERVATION_HELPER_COLUMNS
            | {"_sneaky_helper", "_UPPER_HELPER"}
        ):
            for variant in (forbidden_col, forbidden_col.upper()):
                polluted = sample.with_columns(pl.lit(1).alias(variant))
                with pytest.raises(PostCutoffFeatureError) as exc_info:
                    validate_feature_matrix(polluted, allow_flight_key=True)
                assert exc_info.value.code == "POST_CUTOFF_FEATURE_LEAK"

        # Unregistered column, flight_key when disallowed, swapped order, NaN, out-of-bounds,
        # composite metar_missing contradiction, and count==0 with non-null mean all fail!
        with pytest.raises(InvalidSnapshotError):
            validate_feature_matrix(
                sample.with_columns(pl.lit(0).alias("unregistered_extra")),
                allow_flight_key=True,
            )
        with pytest.raises(InvalidSnapshotError):
            validate_feature_matrix(sample, allow_flight_key=False)
        swapped = [sample.columns[0], sample.columns[2], sample.columns[1], *sample.columns[3:]]
        with pytest.raises(InvalidSnapshotError):
            validate_feature_matrix(sample.select(swapped), allow_flight_key=True)
        with pytest.raises(InvalidSnapshotError):
            validate_feature_matrix(
                sample.with_columns(pl.lit(float("nan")).alias("dur_sched_min")),
                allow_flight_key=True,
            )
        with pytest.raises(InvalidSnapshotError):
            validate_feature_matrix(
                sample.with_columns(pl.lit(1.05).alias("route_sev60_rate_30d")),
                allow_flight_key=True,
            )
        with pytest.raises(InvalidSnapshotError):
            validate_feature_matrix(
                sample.with_columns(
                    pl.lit(1, dtype=pl.Int8).alias("origin_metar_missing"),
                    pl.lit(0, dtype=pl.Int8).alias("dest_metar_missing"),
                    pl.lit(0, dtype=pl.Int8).alias("metar_missing"),
                ),
                allow_flight_key=True,
            )
        with pytest.raises(InvalidSnapshotError):
            validate_feature_matrix(
                sample.with_columns(
                    pl.lit(0, dtype=pl.Int64).alias("orig_dep_count_2h"),
                    pl.lit(12.5, dtype=pl.Float64).alias("orig_dep_mean_delay_2h"),
                ),
                allow_flight_key=True,
            )


# ---------------------------------------------------------------------------
# 2. Global, per-flight, airborne, 27d-lag, & shuffle/append perturbation tests
# ---------------------------------------------------------------------------


@pytest.mark.leakage
@pytest.mark.parametrize("exec_path", ["fast", "batch"])
def test_global_future_perturbation_and_deletion_leave_all_77_features_unchanged(
    synthetic_raw_dataset: SyntheticDatasetSummary,
    exec_path: Literal["fast", "batch"],
) -> None:
    sanitized = sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)
    aux = ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        holidays_csv=synthetic_raw_dataset.output_dir / synthetic_raw_dataset.holidays_file,
        write_outputs=False,
    )

    pivot_utc = brt_wall_to_utc(2025, 6, 15, 12, 0)
    targets = sanitized.clean_df.filter(
        (pl.col("dep_sched_utc") >= brt_wall_to_utc(2025, 1, 1))
        & (pl.col("dep_sched_utc") <= pivot_utc)
    )
    assert targets.height > 0
    max_cutoff = pivot_utc - timedelta(hours=2)

    def _run(
        t_df: pl.DataFrame,
        c_df: pl.DataFrame,
        s_df: pl.DataFrame,
        m_df: pl.DataFrame,
    ) -> pl.DataFrame:
        idx = build_point_in_time_feature_index(
            history_clean=c_df,
            history_scheduled=s_df,
            metar_df=m_df,
            aerodromes_df=aux.aerodromes_df,
            holidays_df=aux.holidays_df,
        )
        return build_point_in_time_features(t_df, index=idx, _execution_path=exec_path)

    _assert_perturbation_invariant(
        _run,
        targets=targets,
        clean_df=sanitized.clean_df,
        sched_df=sanitized.scheduled_df,
        metar_df=aux.metar_df,
        cutoff_max=max_cutoff,
        history_lag=LIVE_FEED_LAG,
    )


@pytest.mark.leakage
def test_per_flight_individual_cutoff_and_27d_lag_and_airborne_perturbation(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    sanitized = sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)
    aux = ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        holidays_csv=synthetic_raw_dataset.output_dir / synthetic_raw_dataset.holidays_file,
        write_outputs=False,
    )

    # Full batch baseline for 2025 targets.
    full_idx = build_point_in_time_feature_index(
        history_clean=sanitized.clean_df,
        history_scheduled=sanitized.scheduled_df,
        metar_df=aux.metar_df,
        aerodromes_df=aux.aerodromes_df,
        holidays_df=aux.holidays_df,
    )
    targets_2025 = sanitized.clean_df.filter(
        (pl.col("dep_sched_utc") >= brt_wall_to_utc(2025, 2, 1))
        & (pl.col("dep_sched_utc") < brt_wall_to_utc(2025, 11, 1))
    )
    assert targets_2025.height >= 4
    full_batch_features = build_point_in_time_features(
        targets_2025, index=full_idx, _execution_path="batch"
    )

    # 1. Per-flight individual cutoff perturbation & deletion (catches intra-batch leaks!).
    sample_indices = [0, targets_2025.height // 3, (2 * targets_2025.height) // 3]
    for pos in sample_indices:
        single_target = targets_2025.slice(pos, 1)
        dep_sched: datetime = single_target["dep_sched_utc"][0]
        cutoff_i = dep_sched - timedelta(hours=2)

        def _run_single(
            t_df: pl.DataFrame,
            c_df: pl.DataFrame,
            s_df: pl.DataFrame,
            m_df: pl.DataFrame,
        ) -> pl.DataFrame:
            idx = build_point_in_time_feature_index(
                history_clean=c_df,
                history_scheduled=s_df,
                metar_df=m_df,
                aerodromes_df=aux.aerodromes_df,
                holidays_df=aux.holidays_df,
            )
            return build_point_in_time_features(t_df, index=idx)

        _assert_perturbation_invariant(
            _run_single,
            targets=single_target,
            clean_df=sanitized.clean_df,
            sched_df=sanitized.scheduled_df,
            metar_df=aux.metar_df,
            cutoff_max=cutoff_i,
            history_lag=LIVE_FEED_LAG,
        )
        # Confirm exact match against full batch row.
        single_out = build_point_in_time_features(single_target, index=full_idx)
        _assert_feature_frames_close(full_batch_features.slice(pos, 1), single_out)

    # 2. 27-day ANAC VRA publication lag future-perturbation invariance.
    pivot_utc = brt_wall_to_utc(2025, 6, 15, 12, 0)
    lag_targets = sanitized.clean_df.filter(
        (pl.col("dep_sched_utc") >= brt_wall_to_utc(2025, 2, 1))
        & (pl.col("dep_sched_utc") <= pivot_utc)
    )
    assert lag_targets.height > 0

    def _run_27d(
        t_df: pl.DataFrame,
        c_df: pl.DataFrame,
        s_df: pl.DataFrame,
        m_df: pl.DataFrame,
    ) -> pl.DataFrame:
        idx = build_point_in_time_feature_index(
            history_clean=c_df,
            history_scheduled=s_df,
            metar_df=m_df,
            aerodromes_df=aux.aerodromes_df,
            holidays_df=aux.holidays_df,
        )
        return build_point_in_time_features(
            t_df,
            index=idx,
            step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
            history_lag=ANAC_VRA_PUBLICATION_LAG,
        )

    _assert_perturbation_invariant(
        _run_27d,
        targets=lag_targets,
        clean_df=sanitized.clean_df,
        sched_df=sanitized.scheduled_df,
        metar_df=aux.metar_df,
        cutoff_max=pivot_utc - timedelta(hours=2),
        history_lag=ANAC_VRA_PUBLICATION_LAG,
    )

    # 3. Row-order shuffling AND appending future target rows leave every feature unchanged.
    rng = random.Random(20261229)
    shuffled_order = list(range(targets_2025.height))
    rng.shuffle(shuffled_order)
    shuffled_targets = targets_2025[shuffled_order]
    future_rows = sanitized.clean_df.filter(pl.col("dep_sched_utc") >= brt_wall_to_utc(2025, 11, 1))
    assert future_rows.height > 0

    combined_targets = pl.concat([shuffled_targets, future_rows], how="vertical")
    combined_out = build_point_in_time_features(combined_targets, index=full_idx)
    realigned = targets_2025.select(FLIGHT_KEY_COLUMN).join(
        combined_out, on=FLIGHT_KEY_COLUMN, how="inner", maintain_order="left"
    )
    _assert_feature_frames_close(full_batch_features, realigned)


@pytest.mark.leakage
def test_airborne_vs_fully_post_cutoff_distinction_and_adversarial_leaky_canary(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    aux = ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        holidays_csv=synthetic_raw_dataset.output_dir / synthetic_raw_dataset.holidays_file,
        write_outputs=False,
    )
    dep_sched = datetime(2025, 7, 15, 14, 0, tzinfo=UTC)
    cutoff = dep_sched - timedelta(hours=2)  # 12:00 UTC

    # Construct explicit airborne flight (dep_act <= cutoff < arr_act) AND fully post-cutoff flight.
    clean_df = pl.DataFrame(
        {
            "flight_key": ["H_PAST", "H_AIRBORNE", "H_POST_CUTOFF"],
            "airline_icao": ["AZU", "AZU", "AZU"],
            "origin_icao": ["SBSP", "SBSP", "SBSP"],
            "dest_icao": ["SBRJ", "SBRJ", "SBRJ"],
            "dep_sched_utc": [
                cutoff - timedelta(hours=5),
                cutoff - timedelta(minutes=30),
                cutoff + timedelta(minutes=5),
            ],
            "arr_sched_utc": [
                cutoff - timedelta(hours=4),
                cutoff + timedelta(minutes=30),
                cutoff + timedelta(hours=1, minutes=5),
            ],
            "dep_act_utc": [
                cutoff - timedelta(hours=5),
                cutoff - timedelta(minutes=20),  # <= cutoff (realized!)
                cutoff + timedelta(minutes=1),  # > cutoff (future!)
            ],
            "arr_act_utc": [
                cutoff - timedelta(hours=4),
                cutoff + timedelta(minutes=40),  # > cutoff (still airborne!)
                cutoff + timedelta(hours=1, minutes=1),
            ],
            "dur_sched_min": [60, 60, 60],
            "dep_delay_min": [0, 10, 95],
            "arr_delay_min": [0, 20, 105],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
            "dep_act_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "dur_sched_min": pl.Int64,
            "dep_delay_min": pl.Int64,
            "arr_delay_min": pl.Int64,
        },
    )
    sched_df = pl.DataFrame(
        {
            "flight_key": ["S_OLD", "S_POST_BUF"],
            "airline_icao": ["AZU", "AZU"],
            "origin_icao": ["SBSP", "SBSP"],
            "dest_icao": ["SBRJ", "SBRJ"],
            "dep_sched_utc": [cutoff - timedelta(days=4), cutoff - timedelta(hours=10)],
            "arr_sched_utc": [
                cutoff - timedelta(days=4) + timedelta(hours=1),
                cutoff - timedelta(hours=9),
            ],
            "is_cancelled": [False, False],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
            "is_cancelled": pl.Boolean,
        },
    )
    metar_df = pl.DataFrame(
        {
            "aerodrome_icao": ["SBSP", "SBSP", "SBRJ"],
            "valid_utc": [
                cutoff - timedelta(minutes=15),
                cutoff + timedelta(minutes=1),  # Post-cutoff!
                cutoff - timedelta(minutes=10),
            ],
            "visibility_sm": [6.21, 0.10, 6.21],
            "ceiling_ft": [None, 100.0, None],
            "has_fog_mist": [False, True, False],
            "wxcodes": [None, "FG", None],
            "wind_speed_kt": [6.0, 22.0, 8.0],
            "temp_c": [21.0, 14.0, 25.0],
            "dewpoint_c": [14.0, 14.0, 18.0],
        },
        schema={
            "aerodrome_icao": pl.String,
            "valid_utc": pl.Datetime("us", "UTC"),
            "visibility_sm": pl.Float64,
            "ceiling_ft": pl.Float64,
            "has_fog_mist": pl.Boolean,
            "wxcodes": pl.String,
            "wind_speed_kt": pl.Float64,
            "temp_c": pl.Float64,
            "dewpoint_c": pl.Float64,
        },
    )
    target = pl.DataFrame(
        {
            "flight_key": ["T_AIRBORNE_CHECK"],
            "airline_icao": ["AZU"],
            "origin_icao": ["SBSP"],
            "dest_icao": ["SBRJ"],
            "dep_sched_utc": [dep_sched],
            "arr_sched_utc": [dep_sched + timedelta(hours=1)],
            "dur_sched_min": [60],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
            "dur_sched_min": pl.Int64,
        },
    )

    def _causal_builder(
        t_df: pl.DataFrame,
        c_df: pl.DataFrame,
        s_df: pl.DataFrame,
        m_df: pl.DataFrame,
    ) -> pl.DataFrame:
        idx = build_point_in_time_feature_index(
            history_clean=c_df,
            history_scheduled=s_df,
            metar_df=m_df,
            aerodromes_df=aux.aerodromes_df,
            holidays_df=aux.holidays_df,
        )
        return build_point_in_time_features(t_df, index=idx)

    # Causal pipeline passes AND preserves H_AIRBORNE's realized departure (dep_delay_min=10).
    base_out = _causal_builder(target, clean_df, sched_df, metar_df)
    assert base_out["orig_dep_count_2h"][0] == 1
    assert base_out["orig_dep_mean_delay_2h"][0] == pytest.approx(10.0)
    assert base_out["dest_arr_count_2h"][0] == 0
    _assert_perturbation_invariant(
        _causal_builder,
        targets=target,
        clean_df=clean_df,
        sched_df=sched_df,
        metar_df=metar_df,
        cutoff_max=cutoff,
    )

    # Negative adversarial canary: deliberately leaky forward-METAR builder MUST fail!
    def _leaky_forward_metar_builder(
        t_df: pl.DataFrame,
        c_df: pl.DataFrame,
        s_df: pl.DataFrame,
        m_df: pl.DataFrame,
    ) -> pl.DataFrame:
        base = _causal_builder(t_df, c_df, s_df, m_df)
        # Deliberately join latest METAR AFTER cutoff (forward lookahead leak!).
        leaked_vis = (
            m_df.filter(pl.col("aerodrome_icao") == "SBSP")
            .sort("valid_utc")
            .tail(1)["visibility_sm"][0]
        )
        return base.with_columns(pl.lit(leaked_vis, dtype=pl.Float64).alias("origin_visibility_sm"))

    with pytest.raises(AssertionError, match="origin_visibility_sm"):
        _assert_perturbation_invariant(
            _leaky_forward_metar_builder,
            targets=target,
            clean_df=clean_df,
            sched_df=sched_df,
            metar_df=metar_df,
            cutoff_max=cutoff,
        )


# ---------------------------------------------------------------------------
# 3. Single entrypoint train/serve parity & historical_rates fast-path parity
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_historical_rates_fast_vs_batch_parity_under_active_self_exclusion() -> None:
    dep_sched = datetime(2025, 8, 10, 14, 0, tzinfo=UTC)
    t_delay = dep_sched - timedelta(hours=2)
    t_cancel = t_delay - timedelta(hours=48)

    clean_hist = pl.DataFrame(
        {
            "flight_key": ["BG1", "BG2", "SELF_1D", "SELF_15D", "SELF_45D", "SELF_MUT"],
            "airline_icao": ["GLO", "AZU", "AZU", "AZU", "AZU", "TAM"],
            "origin_icao": ["SBGR", "SBSP", "SBSP", "SBSP", "SBSP", "SBKP"],
            "dest_icao": ["SBCF", "SBRJ", "SBRJ", "SBRJ", "SBRJ", "SBPA"],
            "arr_act_utc": [
                t_delay - timedelta(days=2),
                t_delay - timedelta(days=5),
                t_delay - timedelta(days=1),
                t_delay - timedelta(days=15),
                t_delay - timedelta(days=45),
                t_delay - timedelta(days=1),
            ],
            "arr_delay_min": [0, 85, 250, 200, 180, 150],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "arr_delay_min": pl.Int64,
        },
    )
    sched_hist = pl.DataFrame(
        {
            "flight_key": ["SBG1", "SELF_1D", "SELF_15D", "SELF_45D", "SELF_MUT"],
            "airline_icao": ["GLO", "AZU", "AZU", "AZU", "TAM"],
            "origin_icao": ["SBGR", "SBSP", "SBSP", "SBSP", "SBKP"],
            "dest_icao": ["SBCF", "SBRJ", "SBRJ", "SBRJ", "SBPA"],
            "dep_sched_utc": [
                t_cancel - timedelta(days=3, hours=1),
                t_cancel - timedelta(days=1, hours=1),
                t_cancel - timedelta(days=15, hours=1),
                t_cancel - timedelta(days=45, hours=1),
                t_cancel - timedelta(days=1, hours=1),
            ],
            "arr_sched_utc": [
                t_cancel - timedelta(days=3),
                t_cancel - timedelta(days=1),
                t_cancel - timedelta(days=15),
                t_cancel - timedelta(days=45),
                t_cancel - timedelta(days=1),
            ],
            "is_cancelled": [False, True, True, True, True],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
            "is_cancelled": pl.Boolean,
        },
    )

    targets = pl.DataFrame(
        {
            "flight_key": ["SELF_1D", "SELF_15D", "SELF_45D", "SELF_MUT", "COLD_NEW"],
            "airline_icao": ["AZU", "AZU", "AZU", "AZU", "TAM"],
            "origin_icao": ["SBSP", "SBSP", "SBSP", "SBSP", "SBFZ"],
            "dest_icao": ["SBRJ", "SBRJ", "SBRJ", "SBRJ", "SBBE"],
            "dep_sched_utc": [dep_sched, dep_sched, dep_sched, dep_sched, dep_sched],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
        },
    )

    idx = build_historical_rate_index(clean_hist, sched_hist)
    for lag in (LIVE_FEED_LAG, ANAC_VRA_PUBLICATION_LAG):
        batch_out = query_historical_rates(targets, idx, history_lag=lag, _execution_path="batch")
        fast_out = query_historical_rates(targets, idx, history_lag=lag, _execution_path="fast")
        assert tuple(fast_out.columns) == (FLIGHT_KEY_COLUMN, *HISTORICAL_RATE_OUTPUT_COLUMNS)
        _assert_feature_frames_close(batch_out, fast_out, abs_tol=1e-12)


@pytest.mark.leakage
def test_single_entrypoint_train_serve_parity_and_context_snapshot_wiring(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    sanitized = sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)
    aux = ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        holidays_csv=synthetic_raw_dataset.output_dir / synthetic_raw_dataset.holidays_file,
        write_outputs=False,
    )
    index = build_point_in_time_feature_index(
        history_clean=sanitized.clean_df,
        history_scheduled=sanitized.scheduled_df,
        metar_df=aux.metar_df,
        aerodromes_df=aux.aerodromes_df,
        holidays_df=aux.holidays_df,
    )

    # Include boundary/early flights (e.g. dep_delay_min == -120) and 2025 flights.
    sample_df = sanitized.clean_df.filter(pl.col("arr_sched_utc") > pl.col("dep_sched_utc")).tail(
        10
    )
    assert sample_df.height >= 5

    batch_matrix = build_point_in_time_features(sample_df, index=index, _execution_path="batch")
    fast_matrix = build_point_in_time_features(sample_df, index=index, _execution_path="fast")
    _assert_feature_frames_close(batch_matrix, fast_matrix, abs_tol=1e-12)

    # 1-row serving DataFrame AND ScheduledFlight -> ContextSnapshot parity <= 1e-12.
    for i in range(sample_df.height):
        one_row_df = sample_df.slice(i, 1)
        one_row_out = build_point_in_time_features(one_row_df, index=index)
        _assert_feature_frames_close(batch_matrix.slice(i, 1), one_row_out, abs_tol=1e-12)

        raw = one_row_df.row(0, named=True)
        raw_seats = raw["seat_count"]
        seat_int = int(raw_seats) if (raw_seats is not None and int(raw_seats) > 0) else None
        flight = ScheduledFlight(
            airline_icao=str(raw["airline_icao"]),
            flight_number=str(raw["flight_number"]),
            origin_icao=str(raw["origin_icao"]),
            dest_icao=str(raw["dest_icao"]),
            dep_sched_utc=raw["dep_sched_utc"],
            arr_sched_utc=raw["arr_sched_utc"],
            equipment_model=raw["equipment_model"],
            seat_count=seat_int,
            codeshare=raw["codeshare"],
        )

        # Direct ScheduledFlight input to the ONE canonical entrypoint:
        flight_df_out = build_point_in_time_features(flight, index=index)
        _assert_feature_frames_close(batch_matrix.slice(i, 1), flight_df_out, abs_tol=1e-12)

        # ContextSnapshot wrapper exercising M1-03 TimestampedObservation invariants:
        snap = build_context_snapshot(flight, index=index)
        assert snap.feature_registry_version == FEATURE_REGISTRY_V1.version
        assert len(snap.features) == 77
        assert not any(k.startswith("_") for k in snap.features)
        assert {k.lower() for k in snap.features}.isdisjoint(FORBIDDEN_POST_CUTOFF_FEATURE_NAMES)
        assert snap.observations  # SCHEDULE + HISTORICAL_STATS + any matched METAR/NETWORK
        assert all(obs.observed_at_utc <= flight.cutoff_utc for obs in snap.observations)

        batch_row = batch_matrix.row(i, named=True)
        assert snap.metar_missing is bool(batch_row["metar_missing"])
        assert snap.historical_cancellation_rate == pytest.approx(
            batch_row["route_cancel_rate_30d"], abs=1e-12
        )
        for col in FEATURE_REGISTRY_V1.columns_for_step():
            bv = batch_row[col]
            sv = snap.features[col]
            if bv is None:
                assert sv is None
            elif isinstance(bv, float):
                assert isinstance(sv, float)
                assert math.isclose(bv, sv, abs_tol=1e-12), f"Snapshot drift on {col}"
            else:
                assert sv == bv, f"Snapshot mismatch on {col}: {sv!r} vs {bv!r}"


# ---------------------------------------------------------------------------
# 4. Offline `make features` CLI end-to-end test on M0-09 synthetic fixtures
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_make_features_cli_end_to_end_offline_reproducible_and_holdout_free(
    synthetic_raw_dataset: SyntheticDatasetSummary,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Verify features/cli.py stays lightweight (zero lightgbm/numpy/evaluation imports).
    cli_path = REPO_ROOT / "src" / "flight_ml" / "infrastructure" / "features" / "cli.py"
    tree = ast.parse(cli_path.read_text(encoding="utf-8"), filename=str(cli_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            assert "evaluation" not in node.module
    assert imported.isdisjoint({"lightgbm", "numpy"})

    # 2. Prepare synthetic interim Parquet tables + inject a 2025-12-31 BRT flight to prove
    #    holidays_br is NOT truncated at HOLDOUT_START_UTC (2025-12-31 sees 2026-01-01!).
    interim_dir = tmp_path / "interim"
    sanitize_vra_dataset(
        synthetic_raw_dataset.output_dir,
        output_dir=interim_dir,
        write_outputs=True,
    )
    ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        output_dir=interim_dir,
        holidays_csv=synthetic_raw_dataset.output_dir / synthetic_raw_dataset.holidays_file,
        write_outputs=True,
    )

    clean_path = interim_dir / "vra_clean.parquet"
    clean_df = pl.read_parquet(clean_path)
    dec31_row = clean_df.head(1).with_columns(
        pl.lit("AZU_9988_SBSP_SBRJ_20251231T1500Z").alias("flight_key"),
        pl.lit("9988").alias("flight_number"),
        pl.lit(brt_wall_to_utc(2025, 12, 31, 12, 0), dtype=pl.Datetime("us", "UTC")).alias(
            "dep_sched_utc"
        ),
        pl.lit(brt_wall_to_utc(2025, 12, 31, 13, 0), dtype=pl.Datetime("us", "UTC")).alias(
            "arr_sched_utc"
        ),
        pl.lit(brt_wall_to_utc(2025, 12, 31, 12, 0), dtype=pl.Datetime("us", "UTC")).alias(
            "dep_act_utc"
        ),
        pl.lit(brt_wall_to_utc(2025, 12, 31, 13, 0), dtype=pl.Datetime("us", "UTC")).alias(
            "arr_act_utc"
        ),
        pl.lit(0, dtype=pl.Int64).alias("dep_delay_min"),
        pl.lit(0, dtype=pl.Int64).alias("arr_delay_min"),
    )
    pl.concat([clean_df, dec31_row], how="vertical").write_parquet(clean_path)

    # 3. Execute `flight-features build` twice into separate output directories.
    out_run1 = tmp_path / "processed_1"
    out_run2 = tmp_path / "processed_2"
    rc1 = features_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "build",
            "--interim-dir",
            str(interim_dir),
            "--output-dir",
            str(out_run1),
            "--json",
        ]
    )
    assert rc1 == 0
    rep1 = json.loads(capsys.readouterr().out)

    rc2 = features_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "build",
            "--interim-dir",
            str(interim_dir),
            "--output-dir",
            str(out_run2),
            "--json",
        ]
    )
    assert rc2 == 0
    rep2 = json.loads(capsys.readouterr().out)

    # Exact deterministic content hashes across independent runs!
    assert rep1 == rep2
    assert rep1["holdout_rows_accessed"] == 0
    assert rep1["initial_train_arrival_leaks"] == 0
    assert rep1["forbidden_columns_in_feature_matrices"] == 0
    assert rep1["feature_registry_version"] == "v1.0.0"
    assert rep1["feature_count"] == 77
    assert rep1["history_lag_days"] == 0.0

    manifest_file = out_run1 / FEATURE_MATRIX_MANIFEST_FILENAME
    assert manifest_file.is_file()
    assert json.loads(manifest_file.read_text(encoding="utf-8")) == rep1

    # Validate every feature Parquet has ZERO targets/outcomes & exact 77-feature schema.
    train_mat = pl.read_parquet(out_run1 / FEATURES_TRAIN_FILENAME)
    bridge_mat = pl.read_parquet(out_run1 / FEATURES_BRIDGE_FILENAME)
    val_mat = pl.read_parquet(out_run1 / FEATURES_VAL_2025_FILENAME)
    targets_tbl = pl.read_parquet(out_run1 / TARGETS_DEV_FILENAME)

    for mat in (train_mat, bridge_mat, val_mat):
        validate_feature_matrix(mat, allow_flight_key=True)
        assert {c.lower() for c in mat.columns}.isdisjoint(FORBIDDEN_POST_CUTOFF_FEATURE_NAMES)

    # Exact row conservation & ZERO 2026 holdout rows.
    assert train_mat.height + bridge_mat.height + val_mat.height == targets_tbl.height
    assert targets_tbl.filter(pl.col("dep_sched_utc") >= HOLDOUT_START_UTC).height == 0

    # Domain target threshold parity on every row (strict > 60 / > 45 / > 15).
    for row in targets_tbl.iter_rows(named=True):
        expected = TargetOutcomes.from_arrival_delay(row["arr_delay_min"])
        assert row["y_sev60"] == int(expected.y_sev60)
        assert row["y_sev45"] == int(expected.y_sev45)
        assert row["y_del15"] == int(expected.y_del15)

    # Cross-year holiday parity: 2025-12-31 BRT sees 2026-01-01 New Year's Day!
    dec31_feat = val_mat.filter(pl.col(FLIGHT_KEY_COLUMN) == "AZU_9988_SBSP_SBRJ_20251231T1500Z")
    assert dec31_feat.height == 1
    assert dec31_feat["is_holiday_eve_brt"][0] == 1
    assert dec31_feat["days_to_nearest_holiday_brt"][0] == 1
