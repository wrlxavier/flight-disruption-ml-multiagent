"""Unit tests for pure domain temporal splits and application holdout firewall rules.

Runs 100% in memory using only ``flight_ml.domain`` and ``flight_ml.application``
(with synthetic ``AuthorizedHoldoutEntrypoint`` fixtures, completely decoupled
from ``flight_ml.infrastructure`` and filesystem datasets).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from flight_ml.application import (
    AuthorizedHoldoutEntrypoint,
    CallFrameInfo,
    assert_timestamp_in_holdout_window,
    verify_holdout_access,
)
from flight_ml.domain import (
    BRT_TIMEZONE,
    HOLDOUT_END_UTC,
    HOLDOUT_START_UTC,
    INITIAL_TRAIN_END_UTC,
    ROLLING_ORIGIN_FOLD_COUNT,
    TRAIN_START_UTC,
    VALIDATION_START_UTC,
    HoldoutAccessPurpose,
    HoldoutFirewallError,
    InvalidSplitBoundaryError,
    InvalidTimestampError,
    PurgeWindowSpec,
    RollingOriginFoldSpec,
    SplitPartition,
    brt_wall_to_utc,
    build_2025_2026_boundary_purge_spec,
    build_2025_rolling_origin_fold_specs,
    build_initial_train_purge_spec,
    classify_scheduled_departure,
    utc_to_brt,
)

_SYNTHETIC_ENTRYPOINTS: tuple[AuthorizedHoldoutEntrypoint, ...] = (
    AuthorizedHoldoutEntrypoint(
        module_name="flight_ml.entrypoints.eval_runner",
        function_name="run_blind_holdout_eval",
        purpose=HoldoutAccessPurpose.FINAL_EVALUATION,
    ),
    AuthorizedHoldoutEntrypoint(
        module_name="flight_ml.entrypoints.replay_runner",
        function_name="load_replay_window",
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY,
    ),
)


@pytest.mark.unit
def test_brt_to_utc_canonical_split_constants_and_roundtrip() -> None:
    assert datetime(2023, 1, 1, 3, 0, tzinfo=UTC) == TRAIN_START_UTC
    assert datetime(2024, 12, 30, 3, 0, tzinfo=UTC) == INITIAL_TRAIN_END_UTC
    assert datetime(2025, 1, 1, 3, 0, tzinfo=UTC) == VALIDATION_START_UTC
    assert datetime(2026, 1, 1, 3, 0, tzinfo=UTC) == HOLDOUT_START_UTC
    assert datetime(2026, 11, 1, 3, 0, tzinfo=UTC) == HOLDOUT_END_UTC

    # Exact 48-hour scheduled-departure purge between INITIAL_TRAIN_END_UTC & VALIDATION_START_UTC.
    assert timedelta(hours=48) == VALIDATION_START_UTC - INITIAL_TRAIN_END_UTC

    sample_utc = brt_wall_to_utc(2024, 12, 29, 23, 59, 59, 999999)
    assert sample_utc == datetime(2024, 12, 30, 2, 59, 59, 999999, tzinfo=UTC)
    back_to_brt = utc_to_brt(sample_utc)
    assert back_to_brt.tzinfo == BRT_TIMEZONE
    assert (back_to_brt.year, back_to_brt.month, back_to_brt.day, back_to_brt.hour) == (
        2024,
        12,
        29,
        23,
    )


@pytest.mark.unit
def test_classify_scheduled_departure_microsecond_boundaries_in_brt() -> None:
    us = timedelta(microseconds=1)

    assert (
        classify_scheduled_departure(TRAIN_START_UTC - us) is SplitPartition.OUT_OF_SCOPE_PRE_2023
    )
    assert classify_scheduled_departure(TRAIN_START_UTC) is SplitPartition.INITIAL_TRAIN
    assert classify_scheduled_departure(INITIAL_TRAIN_END_UTC - us) is SplitPartition.INITIAL_TRAIN
    assert classify_scheduled_departure(INITIAL_TRAIN_END_UTC) is SplitPartition.PURGED_2024_2025
    assert (
        classify_scheduled_departure(VALIDATION_START_UTC - us) is SplitPartition.PURGED_2024_2025
    )
    assert classify_scheduled_departure(VALIDATION_START_UTC) is SplitPartition.VALIDATION
    assert classify_scheduled_departure(HOLDOUT_START_UTC - us) is SplitPartition.VALIDATION
    assert classify_scheduled_departure(HOLDOUT_START_UTC) is SplitPartition.HOLDOUT
    assert classify_scheduled_departure(HOLDOUT_END_UTC - us) is SplitPartition.HOLDOUT
    assert classify_scheduled_departure(HOLDOUT_END_UTC) is SplitPartition.OUT_OF_SCOPE_POST_HOLDOUT

    # Non-UTC timezone-aware BRT input is normalized accurately (e.g., 2025-12-31 22:30 BRT
    # is 2026-01-01 01:30 UTC, which MUST remain in 2025 VALIDATION, not 2026 HOLDOUT).
    late_nye_brt = datetime(2025, 12, 31, 22, 30, tzinfo=BRT_TIMEZONE)
    assert classify_scheduled_departure(late_nye_brt) is SplitPartition.VALIDATION

    # Audited Oct/2026 out-of-window flight: 2026-11-01 01:00 BRT -> OUT_OF_SCOPE_POST_HOLDOUT.
    glo_7756_brt = datetime(2026, 11, 1, 1, 0, tzinfo=BRT_TIMEZONE)
    assert classify_scheduled_departure(glo_7756_brt) is SplitPartition.OUT_OF_SCOPE_POST_HOLDOUT

    # Naive datetime is rejected unconditionally.
    with pytest.raises(InvalidTimestampError):
        classify_scheduled_departure(datetime(2025, 6, 1, 12, 0))  # noqa: DTZ001


@pytest.mark.unit
def test_purge_window_spec_dual_condition_and_brt_consistency() -> None:
    spec = build_initial_train_purge_spec()
    assert spec.eval_start_utc == VALIDATION_START_UTC  # 2025-01-01 00:00 BRT (03:00 UTC)
    assert spec.departure_cutoff_utc == INITIAL_TRAIN_END_UTC  # 2024-12-30 00:00 BRT (03:00 UTC)
    # Earliest T-2 h prediction cutoff of 2025-01-01 00:00 BRT is 2024-12-31 22:00 BRT (01:00 UTC).
    assert spec.arrival_completion_cutoff_utc == datetime(2025, 1, 1, 1, 0, tzinfo=UTC)

    us = timedelta(microseconds=1)
    valid_dep = INITIAL_TRAIN_END_UTC - timedelta(hours=1)  # 2024-12-29 23:00 BRT

    # 2024-12-31 21:30 BRT == 2025-01-01 00:30 UTC: valid under BRT-aligned cutoff (<= 22:00 BRT).
    arr_at_2130_brt = brt_wall_to_utc(2024, 12, 31, 21, 30)
    assert spec.is_training_eligible(dep_sched_utc=valid_dep, arr_act_utc=arr_at_2130_brt) is True

    # Exact equality at arrival_completion_cutoff_utc (22:00:00.000000 BRT) is eligible.
    assert (
        spec.is_training_eligible(
            dep_sched_utc=valid_dep,
            arr_act_utc=spec.arrival_completion_cutoff_utc,
        )
        is True
    )
    # 1 microsecond past arrival_completion_cutoff_utc is purged as arrival tail.
    assert (
        spec.is_training_eligible(
            dep_sched_utc=valid_dep,
            arr_act_utc=spec.arrival_completion_cutoff_utc + us,
        )
        is False
    )
    assert (
        spec.is_arrival_tail_purged(
            dep_sched_utc=valid_dep,
            arr_act_utc=spec.arrival_completion_cutoff_utc + us,
        )
        is True
    )

    # Departure at or after departure_cutoff_utc is departure-purged even if arrival is early.
    assert spec.is_departure_purged(INITIAL_TRAIN_END_UTC) is True
    assert (
        spec.is_training_eligible(
            dep_sched_utc=INITIAL_TRAIN_END_UTC,
            arr_act_utc=INITIAL_TRAIN_END_UTC + timedelta(hours=1),
        )
        is False
    )

    # Invalid purge horizon (< 2 h) and invalid window_start_utc are rejected.
    with pytest.raises(InvalidSplitBoundaryError):
        PurgeWindowSpec(
            eval_start_utc=VALIDATION_START_UTC,
            departure_purge_horizon=timedelta(hours=1),
        )

    with pytest.raises(InvalidSplitBoundaryError):
        spec.is_training_eligible(
            dep_sched_utc=valid_dep,
            arr_act_utc=valid_dep + timedelta(hours=1),
            window_start_utc=INITIAL_TRAIN_END_UTC,
        )


@pytest.mark.unit
def test_rolling_origin_2025_fold_specs_and_2025_2026_purge_spec() -> None:
    folds = build_2025_rolling_origin_fold_specs()
    assert len(folds) == ROLLING_ORIGIN_FOLD_COUNT == 12

    # Fold 1 starts right at 2025-01-01 00:00 BRT with training departure end 2024-12-30 00:00 BRT.
    assert folds[0].fold_index == 1
    assert folds[0].fold_label == "2025-01"
    assert folds[0].train_start_utc == TRAIN_START_UTC
    assert folds[0].train_departure_end_utc == INITIAL_TRAIN_END_UTC
    assert folds[0].val_start_utc == VALIDATION_START_UTC

    # Folds are contiguous, non-overlapping, expanding, and end right at HOLDOUT_START_UTC.
    for idx, fold in enumerate(folds):
        assert fold.fold_index == idx + 1
        assert fold.val_start_utc - fold.train_departure_end_utc == timedelta(hours=48)
        assert fold.val_start_utc - fold.train_arrival_cutoff_utc == timedelta(hours=2)
        if idx > 0:
            prev = folds[idx - 1]
            assert fold.val_start_utc == prev.val_end_utc
            assert fold.train_departure_end_utc > prev.train_departure_end_utc

    assert folds[-1].fold_label == "2025-12"
    assert folds[-1].val_end_utc == HOLDOUT_START_UTC

    # 2025/2026 boundary purge spec protects HOLDOUT_START_UTC (2026-01-01 00:00 BRT).
    p2526 = build_2025_2026_boundary_purge_spec()
    assert p2526.eval_start_utc == HOLDOUT_START_UTC
    assert p2526.departure_cutoff_utc == brt_wall_to_utc(2025, 12, 30)
    assert p2526.arrival_completion_cutoff_utc == brt_wall_to_utc(2025, 12, 31, 22, 0)

    # Validation fold crossing HOLDOUT_START_UTC is rejected.
    with pytest.raises(InvalidSplitBoundaryError, match="HOLDOUT_START_UTC"):
        RollingOriginFoldSpec(
            fold_index=13,
            fold_label="2026-01",
            train_start_utc=TRAIN_START_UTC,
            purge_spec=p2526,
            val_start_utc=HOLDOUT_START_UTC,
            val_end_utc=brt_wall_to_utc(2026, 2, 1),
        )


@pytest.mark.unit
def test_application_holdout_firewall_allows_injected_entrypoints_and_ignores_third_party() -> None:
    # Include third-party framework frames carrying "train" / "fit" tokens to verify
    # project-only scoping avoids false positives.
    stack = (
        CallFrameInfo(
            module_name="flight_ml.entrypoints.eval_runner",
            function_name="run_blind_holdout_eval",
            qualname="run_blind_holdout_eval",
        ),
        CallFrameInfo(
            module_name="uvicorn.protocols.http.flow",
            function_name="fit_request_window",
            qualname="HttpFlow.fit_request_window",
        ),
        CallFrameInfo(
            module_name="_pytest.runner",
            function_name="train_fixture_loop",
            qualname="train_fixture_loop",
        ),
    )
    matched = verify_holdout_access(
        purpose=HoldoutAccessPurpose.FINAL_EVALUATION,
        call_stack=stack,
        authorized_entrypoints=_SYNTHETIC_ENTRYPOINTS,
    )
    assert matched == _SYNTHETIC_ENTRYPOINTS[0]

    # Non-forbidden word-boundary names in project modules ("filter_rows", "fitness_score") pass.
    replay_stack = (
        CallFrameInfo(
            module_name="flight_ml.entrypoints.replay_runner",
            function_name="load_replay_window",
        ),
        CallFrameInfo(
            module_name="flight_ml.application.replay_service",
            function_name="filter_rows",
        ),
    )
    matched_replay = verify_holdout_access(
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY,
        call_stack=replay_stack,
        authorized_entrypoints=_SYNTHETIC_ENTRYPOINTS,
    )
    assert matched_replay == _SYNTHETIC_ENTRYPOINTS[1]


@pytest.mark.unit
@pytest.mark.parametrize(
    "forbidden_frame",
    [
        CallFrameInfo("flight_ml.infrastructure.ml.trainer", "execute"),
        CallFrameInfo("flight_ml.infrastructure.ml.calibration", "apply"),
        CallFrameInfo("flight_ml.infrastructure.ml.ablation", "step3"),
        CallFrameInfo("flight_ml.infrastructure.ml.rolling_origin", "evaluate"),
        CallFrameInfo("scripts.train_model", "main"),
        CallFrameInfo("__main__", "main", filename="/repo/scripts/train.py"),
        CallFrameInfo("flight_ml.application.pipeline", "train_step3"),
        CallFrameInfo("flight_ml.application.pipeline", "fit", qualname="ModelPipeline.fit"),
        CallFrameInfo("flight_ml.application.pipeline", "calibrate_isotonic"),
        CallFrameInfo("flight_ml.application.pipeline", "tune_lightgbm"),
        CallFrameInfo("flight_ml.application.pipeline", "run_ablation_ladder"),
        CallFrameInfo("flight_ml.application.pipeline", "run_rolling_origin_cv"),
        CallFrameInfo("flight_ml.application.pipeline", "select_features"),
        CallFrameInfo("flight_ml.application.pipeline", "optimize_hyperparameters"),
        CallFrameInfo("tests.leakage.helpers", "train_stub"),
    ],
)
def test_application_holdout_firewall_blocks_forbidden_project_ancestors_even_via_entrypoint(
    forbidden_frame: CallFrameInfo,
) -> None:
    # Even when the innermost frame IS the valid authorized entrypoint, any
    # forbidden training/calibration/tuning ancestor anywhere on the stack fails!
    trojan_stack = (
        CallFrameInfo(
            module_name="flight_ml.entrypoints.eval_runner",
            function_name="run_blind_holdout_eval",
        ),
        forbidden_frame,
    )
    with pytest.raises(HoldoutFirewallError) as exc_info:
        verify_holdout_access(
            purpose=HoldoutAccessPurpose.FINAL_EVALUATION,
            call_stack=trojan_stack,
            authorized_entrypoints=_SYNTHETIC_ENTRYPOINTS,
        )
    assert exc_info.value.code == "HOLDOUT_FIREWALL_VIOLATION"


@pytest.mark.unit
def test_application_holdout_firewall_rejects_missing_entrypoint_and_out_of_window() -> None:
    # Direct ad-hoc caller without authorized entrypoint.
    with pytest.raises(HoldoutFirewallError, match="unauthorized caller"):
        verify_holdout_access(
            purpose=HoldoutAccessPurpose.FINAL_EVALUATION,
            call_stack=(
                CallFrameInfo(
                    module_name="flight_ml.infrastructure.features.snapshot",
                    function_name="build_matrix",
                ),
            ),
            authorized_entrypoints=_SYNTHETIC_ENTRYPOINTS,
        )

    # Replay entrypoint attempting FINAL_EVALUATION purpose.
    with pytest.raises(HoldoutFirewallError, match="unauthorized caller"):
        verify_holdout_access(
            purpose=HoldoutAccessPurpose.FINAL_EVALUATION,
            call_stack=(
                CallFrameInfo(
                    module_name="flight_ml.entrypoints.replay_runner",
                    function_name="load_replay_window",
                ),
            ),
            authorized_entrypoints=_SYNTHETIC_ENTRYPOINTS,
        )

    # Empty stack and invalid purpose.
    with pytest.raises(HoldoutFirewallError):
        verify_holdout_access(
            purpose=HoldoutAccessPurpose.FINAL_EVALUATION,
            call_stack=(),
            authorized_entrypoints=_SYNTHETIC_ENTRYPOINTS,
        )
    with pytest.raises(HoldoutFirewallError):
        verify_holdout_access(
            purpose="final_evaluation",  # type: ignore[arg-type]
            call_stack=(
                CallFrameInfo("flight_ml.entrypoints.eval_runner", "run_blind_holdout_eval"),
            ),
            authorized_entrypoints=_SYNTHETIC_ENTRYPOINTS,
        )

    # Holdout timestamp window guard.
    assert assert_timestamp_in_holdout_window(HOLDOUT_START_UTC) == HOLDOUT_START_UTC
    with pytest.raises(HoldoutFirewallError):
        assert_timestamp_in_holdout_window(HOLDOUT_START_UTC - timedelta(microseconds=1))
    with pytest.raises(HoldoutFirewallError):
        assert_timestamp_in_holdout_window(HOLDOUT_END_UTC)
