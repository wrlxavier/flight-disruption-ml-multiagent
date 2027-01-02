"""Anti-leakage, boundary, rolling-origin purge, and adversarial firewall tests for M1-04.

All tests execute 100% offline against in-memory and M0-09 synthetic fixtures
so ``make check`` and CI require zero local ``data/interim/`` files.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest

from flight_ml.application.holdout_firewall import FORBIDDEN_CALLER_MODULE_SEGMENTS
from flight_ml.domain import (
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    HOLDOUT_END_UTC,
    HOLDOUT_START_UTC,
    TRAIN_START_UTC,
    VALIDATION_START_UTC,
    HoldoutAccessPurpose,
    HoldoutFirewallError,
    InvalidTimestampError,
    SplitLeakageError,
    SplitPartition,
    brt_wall_to_utc,
    build_2025_2026_boundary_purge_spec,
    build_2025_rolling_origin_fold_specs,
    build_initial_train_purge_spec,
)
from flight_ml.infrastructure.data.cli import main as cli_main
from flight_ml.infrastructure.data.holdout_entrypoints import (
    load_holdout_for_final_evaluation,
    load_holdout_for_replay,
)
from flight_ml.infrastructure.data.splits import (
    TEMPORAL_SPLIT_REPORT_FILENAME,
    assert_zero_training_arrival_leakage,
    assign_split_partition,
    load_development_splits,
    load_holdout_split,
    materialize_initial_training_split,
    materialize_pre_holdout_purged_split,
    summarize_temporal_splits,
    summarize_temporal_splits_from_parquet,
)
from flight_ml.infrastructure.data.synthetic import SyntheticDatasetSummary
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
    sanitize_vra_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_clean_df(rows: list[tuple[str, datetime, datetime]]) -> pl.DataFrame:
    """Build a minimal UTC-typed clean flight DataFrame from ``(id, dep_utc, arr_utc)``."""
    return pl.DataFrame(
        {
            "flight_key": [r[0] for r in rows],
            "dep_sched_utc": [r[1] for r in rows],
            "arr_act_utc": [r[2] for r in rows],
            "arr_delay_min": [
                int((r[2] - (r[1] + timedelta(hours=1))).total_seconds() // 60) for r in rows
            ],
        },
        schema={
            "flight_key": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "arr_delay_min": pl.Int64,
        },
    )


# ---------------------------------------------------------------------------
# 1. Strict dep_sched_utc split assignment (never monthly file name or ref date)
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_splits_assigned_strictly_by_dep_sched_ignoring_monthly_filename_and_reference_date(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    sanitized = sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)
    partitioned = assign_split_partition(sanitized.clean_df)
    by_fnum = {row["flight_number"]: row for row in partitioned.iter_rows(named=True)}

    # M0-09 fixture 8510 lives in VRA_2024_12.csv with dep_sched = 2024-12-31 23:30 BRT
    # -> must land in PURGED_2024_2025 (excluded from training).
    assert by_fnum["8510"]["split_partition"] == SplitPartition.PURGED_2024_2025.value

    # M0-09 fixture 8511 lives in VRA_2024_12.csv (reference_date = 2024-12-31)
    # with dep_sched = 2025-01-01 00:30 BRT -> must land in 2025 VALIDATION, never training!
    assert by_fnum["8511"]["reference_date"] == date(2024, 12, 31)
    assert by_fnum["8511"]["split_partition"] == SplitPartition.VALIDATION.value

    # M0-09 fixture 9901 lives in VRA_2026_10.csv (reference_date = 2026-10-31)
    # with dep_sched = 2026-11-01 01:00 BRT -> must land in OUT_OF_SCOPE_POST_HOLDOUT!
    assert by_fnum["9901"]["reference_date"] == date(2026, 10, 31)
    assert by_fnum["9901"]["split_partition"] == SplitPartition.OUT_OF_SCOPE_POST_HOLDOUT.value

    dev = load_development_splits(sanitized.clean_df)
    assert "8510" not in set(dev.initial_train_df["flight_number"].to_list())
    assert "8511" not in set(dev.initial_train_df["flight_number"].to_list())
    assert "8511" in set(dev.validation_2025_df["flight_number"].to_list())
    assert "9901" not in set(dev.development_df["flight_number"].to_list())

    holdout_df = load_holdout_for_final_evaluation(
        sanitized.clean_df,
        confirm_final_evaluation=True,
    )
    assert "9901" not in set(holdout_df["flight_number"].to_list())


@pytest.mark.leakage
def test_adversarial_cross_year_source_file_columns_never_affect_split_assignment() -> None:
    # Construct rows carrying deliberately contradictory monthly CSV names and reference_dates.
    df = pl.DataFrame(
        {
            "flight_key": ["DEC25_IN_JAN26_FILE", "JAN26_IN_DEC25_FILE", "NOV26_IN_OCT26_FILE"],
            "source_file": [
                "data/raw/vra/2026/VRA_2026_01.csv",
                "data/raw/vra/2025/VRA_2025_12.csv",
                "data/raw/vra/2026/VRA_2026_10.csv",
            ],
            "reference_date": [date(2026, 1, 1), date(2025, 12, 31), date(2026, 10, 31)],
            "dep_sched_utc": [
                brt_wall_to_utc(2025, 12, 31, 23, 45),  # 2025-12-31 BRT -> VALIDATION
                brt_wall_to_utc(2026, 1, 1, 0, 15),  # 2026-01-01 BRT -> HOLDOUT
                brt_wall_to_utc(2026, 11, 1, 0, 0),  # 2026-11-01 BRT -> POST_HOLDOUT
            ],
            "arr_act_utc": [
                brt_wall_to_utc(2026, 1, 1, 1, 0),
                brt_wall_to_utc(2026, 1, 1, 1, 30),
                brt_wall_to_utc(2026, 11, 1, 1, 30),
            ],
        },
        schema={
            "flight_key": pl.String,
            "source_file": pl.String,
            "reference_date": pl.Date,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
        },
    )

    part = assign_split_partition(df)
    mapping = dict(
        zip(
            part["flight_key"].to_list(),
            part["split_partition"].to_list(),
            strict=True,
        )
    )
    assert mapping == {
        "DEC25_IN_JAN26_FILE": SplitPartition.VALIDATION.value,
        "JAN26_IN_DEC25_FILE": SplitPartition.HOLDOUT.value,
        "NOV26_IN_OCT26_FILE": SplitPartition.OUT_OF_SCOPE_POST_HOLDOUT.value,
    }

    # Development loader keeps ONLY 2025-12-31 BRT; holdout loader keeps ONLY 2026-01-01 BRT.
    dev = load_development_splits(df)
    assert dev.development_df["flight_key"].to_list() == ["DEC25_IN_JAN26_FILE"]

    holdout = load_holdout_for_final_evaluation(df, confirm_final_evaluation=True)
    assert holdout["flight_key"].to_list() == ["JAN26_IN_DEC25_FILE"]


# ---------------------------------------------------------------------------
# 2. Extreme 2,880-min arrival delay tail & null/window assertions
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_extreme_2880_min_arrival_delay_purged_beyond_48h_departure_purge() -> None:
    """Prove that a 48 h departure purge alone is insufficient and dual-purge fixes it.

    A flight departing at 2024-12-29 23:00 BRT (< 2024-12-30 00:00 BRT) with a
    3 h scheduled block and +2,880 min (+48 h) arrival delay lands at
    2025-01-01 02:00 BRT. Without arrival-tail purging, this row would remain
    in training with an actual arrival in 2025.
    """
    rows = [
        # 1. Normal 2024 flight.
        (
            "NORMAL_2024",
            brt_wall_to_utc(2024, 6, 15, 10, 0),
            brt_wall_to_utc(2024, 6, 15, 11, 30),
        ),
        # 2. Valid boundary flight: departs 2024-12-29 21:00 BRT, lands exactly at
        #    2024-12-31 22:00 BRT (== 2025-01-01 01:00 UTC, the earliest 2025 T-2 h cutoff).
        #    Proves BRT consistency in the 21:00-22:00 BRT window!
        (
            "AT_CUTOFF_2200_BRT",
            brt_wall_to_utc(2024, 12, 29, 21, 0),
            brt_wall_to_utc(2024, 12, 31, 22, 0),
        ),
        # 3. 1 minute past T-2 h cutoff: departs 2024-12-29 21:00 BRT, lands 2024-12-31 22:01 BRT.
        (
            "TAIL_PAST_CUTOFF_2201_BRT",
            brt_wall_to_utc(2024, 12, 29, 21, 0),
            brt_wall_to_utc(2024, 12, 31, 22, 1),
        ),
        # 4. Extreme +2,880 min delay: departs 2024-12-29 23:00 BRT (< 2024-12-30!),
        #    dur_sched=3h + arr_delay=2,880 min -> lands 2025-01-01 02:00 BRT!
        (
            "TAIL_2880_ARRIVES_2025",
            brt_wall_to_utc(2024, 12, 29, 23, 0),
            brt_wall_to_utc(2025, 1, 1, 2, 0),
        ),
        # 5. Standard 48 h departure-purged flight on 2024-12-30 12:00 BRT.
        (
            "DEP_PURGED_DEC30",
            brt_wall_to_utc(2024, 12, 30, 12, 0),
            brt_wall_to_utc(2024, 12, 30, 13, 30),
        ),
    ]
    df = _make_clean_df(rows)

    # Confirm departure-only partitioning puts TAIL_2880_ARRIVES_2025 in INITIAL_TRAIN...
    dep_only = assign_split_partition(df)
    dep_only_train = dep_only.filter(
        pl.col("split_partition") == SplitPartition.INITIAL_TRAIN.value
    )
    assert "TAIL_2880_ARRIVES_2025" in dep_only_train["flight_key"].to_list()

    # ...and passing that departure-only frame to assert_zero_training_arrival_leakage FAILS!
    with pytest.raises(SplitLeakageError, match="leaked post-boundary arrival"):
        assert_zero_training_arrival_leakage(
            dep_only_train,
            purge_spec=build_initial_train_purge_spec(),
            label="unpurged_departure_only",
        )

    # Now materialize via dual-condition purge: 0 rows arrive >= 2025-01-01 BRT or > cutoff!
    mat = materialize_initial_training_split(df)
    assert mat.train_df["flight_key"].to_list() == ["NORMAL_2024", "AT_CUTOFF_2200_BRT"]
    assert mat.purged_by_departure_count == 1
    assert mat.purged_by_arrival_tail_count == 2
    assert mat.purged_total_count == 3
    assert mat.train_df.filter(pl.col("arr_act_utc") >= VALIDATION_START_UTC).height == 0


@pytest.mark.leakage
def test_assert_zero_training_arrival_leakage_rejects_nulls_and_window_start_violations() -> None:
    purge_2025 = build_initial_train_purge_spec()
    purge_2026 = build_2025_2026_boundary_purge_spec()

    # 1. Null arr_act_utc must raise SplitLeakageError (never silently evaluate null > cutoff).
    null_arr_df = pl.DataFrame(
        {
            "dep_sched_utc": [brt_wall_to_utc(2024, 5, 1, 10, 0)],
            "arr_act_utc": [None],
        },
        schema={
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
        },
    )
    with pytest.raises(SplitLeakageError, match="arr_act_utc_nulls=1"):
        assert_zero_training_arrival_leakage(null_arr_df, purge_spec=purge_2025)

    # 2. Null dep_sched_utc must raise SplitLeakageError.
    null_dep_df = pl.DataFrame(
        {
            "dep_sched_utc": [None],
            "arr_act_utc": [brt_wall_to_utc(2024, 5, 1, 11, 0)],
        },
        schema={
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
        },
    )
    with pytest.raises(SplitLeakageError, match="dep_sched_utc_nulls=1"):
        assert_zero_training_arrival_leakage(null_dep_df, purge_spec=purge_2025)

    # 3. 2024 row slipping into a 2025-only calibration window (VALIDATION_START_UTC).
    leaked_2024_in_cal = _make_clean_df(
        [
            (
                "ROW_2024",
                brt_wall_to_utc(2024, 11, 10, 9, 0),
                brt_wall_to_utc(2024, 11, 10, 10, 30),
            )
        ]
    )
    with pytest.raises(SplitLeakageError, match="earlier than window_start_utc"):
        assert_zero_training_arrival_leakage(
            leaked_2024_in_cal,
            purge_spec=purge_2026,
            window_start_utc=VALIDATION_START_UTC,
            label="calibration_2025_only",
        )

    # 4. Unpurged departure inside [B - 48h, B).
    unpurged_dep = _make_clean_df(
        [
            (
                "DEC30_ROW",
                brt_wall_to_utc(2024, 12, 30, 8, 0),
                brt_wall_to_utc(2024, 12, 30, 9, 0),
            )
        ]
    )
    with pytest.raises(SplitLeakageError, match="unpurged row"):
        assert_zero_training_arrival_leakage(unpurged_dep, purge_spec=purge_2025)

    # 5. Timezone-naive columns are rejected with InvalidTimestampError.
    naive_df = pl.DataFrame(
        {
            "dep_sched_utc": [datetime(2024, 5, 1, 10, 0)],  # noqa: DTZ001
            "arr_act_utc": [datetime(2024, 5, 1, 11, 0)],  # noqa: DTZ001
        }
    )
    with pytest.raises(InvalidTimestampError):
        assert_zero_training_arrival_leakage(naive_df, purge_spec=purge_2025)


# ---------------------------------------------------------------------------
# 3. Rolling-origin folds (Folds 01..12) and 2025/2026 boundary purge
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_rolling_origin_folds_and_2025_2026_boundary_purge_with_injected_tails(
    tmp_path: Path,
) -> None:
    rows: list[tuple[str, datetime, datetime]] = [
        # Out-of-scope pre-2023 flight (must be excluded by load_development_splits).
        (
            "PRE_2023",
            brt_wall_to_utc(2022, 12, 31, 23, 0),
            brt_wall_to_utc(2023, 1, 1, 0, 30),
        ),
        # Base 2023 & 2024 training flights.
        (
            "BASE_2023",
            brt_wall_to_utc(2023, 7, 10, 12, 0),
            brt_wall_to_utc(2023, 7, 10, 13, 30),
        ),
        (
            "BASE_2024",
            brt_wall_to_utc(2024, 8, 10, 12, 0),
            brt_wall_to_utc(2024, 8, 10, 13, 30),
        ),
        # 2026 holdout flight (must be physically excluded from DevelopmentSplits).
        (
            "HOLDOUT_2026",
            brt_wall_to_utc(2026, 4, 9, 14, 0),
            brt_wall_to_utc(2026, 4, 9, 16, 0),
        ),
    ]

    # At every one of the 13 boundaries (2025-01..2025-12 plus 2026-01), inject:
    # - an eligible flight 5 days before boundary
    # - a 2,880-min arrival-tail flight departing 49 h before boundary (< B - 48h)
    #   and landing 1 h AFTER boundary
    # - a 48 h departure-purge flight departing 24 h before boundary
    boundaries = [
        *(spec.val_start_utc for spec in build_2025_rolling_origin_fold_specs()),
        HOLDOUT_START_UTC,
    ]
    for idx, b_utc in enumerate(boundaries, start=1):
        rows.append(
            (
                f"OK_BEFORE_B{idx:02d}",
                b_utc - timedelta(days=5),
                b_utc - timedelta(days=5) + timedelta(hours=1),
            )
        )
        rows.append(
            (
                f"ARR_TAIL_B{idx:02d}",
                b_utc - timedelta(hours=49),
                b_utc + timedelta(hours=1),  # 50h elapsed (e.g. 2h block + 2,880 min delay)
            )
        )
        rows.append(
            (
                f"DEP_PURGE_B{idx:02d}",
                b_utc - timedelta(hours=24),
                b_utc - timedelta(hours=23),
            )
        )

    parquet_path = tmp_path / "clean_boundary_suite.parquet"
    _make_clean_df(rows).write_parquet(parquet_path)

    # Load via Parquet Path (exercising pl.scan_parquet physical pre-2023 & 2026+ exclusion).
    dev = load_development_splits(parquet_path)
    dev_keys = set(dev.development_df["flight_key"].to_list())
    assert "PRE_2023" not in dev_keys
    assert "HOLDOUT_2026" not in dev_keys
    assert (dev.development_df["dep_sched_utc"] >= TRAIN_START_UTC).all()
    assert (dev.development_df["dep_sched_utc"] < HOLDOUT_START_UTC).all()

    folds = list(dev.iter_rolling_origin_folds())
    assert len(folds) == 12

    prev_train_count = 0
    val_keys_union: list[str] = []
    for fold in folds:
        idx = fold.fold_index
        t_mat = fold.train_materialization
        train_keys = set(fold.train_df["flight_key"].to_list())

        # Both the 48h departure-window flight and the 49h/2880-min arrival-tail flight
        # for boundary idx are excluded from fold.train_df!
        assert f"DEP_PURGE_B{idx:02d}" not in train_keys
        assert f"ARR_TAIL_B{idx:02d}" not in train_keys
        assert f"OK_BEFORE_B{idx:02d}" in train_keys
        assert t_mat.purged_by_departure_count >= 1
        assert t_mat.purged_by_arrival_tail_count >= 1

        # Strictly expanding training window across folds 01..12.
        assert t_mat.train_count > prev_train_count
        prev_train_count = t_mat.train_count

        # Zero training rows arrive after fold's T-2 h cutoff or in validation window.
        assert (
            fold.train_df.filter(pl.col("arr_act_utc") >= fold.fold_spec.val_start_utc).height == 0
        )
        assert (
            fold.train_df.filter(
                pl.col("arr_act_utc") > fold.fold_spec.train_arrival_cutoff_utc
            ).height
            == 0
        )

        # Validation fold membership is strictly by dep_sched_utc (including flights
        # departing late in fold idx that land in month idx+1 — no hindsight removal!).
        val_keys_union.extend(fold.val_df["flight_key"].to_list())

    # The 12 validation folds partition validation_2025_df exhaustively with zero overlap.
    assert len(val_keys_union) == len(set(val_keys_union))
    assert set(val_keys_union) == set(dev.validation_2025_df["flight_key"].to_list())
    # Spot-check materialize_rolling_origin_fold(fold_index).
    assert dev.materialize_rolling_origin_fold(6).fold_label == "2025-06"

    # Verify 2025/2026 boundary purge (boundary 13) for both 2023-2025 and 2025-only calibration.
    for mat in (dev.pre_holdout_2023_2025_purged, dev.calibration_2025_purged):
        m_keys = set(mat.train_df["flight_key"].to_list())
        assert "DEP_PURGE_B13" not in m_keys
        assert "ARR_TAIL_B13" not in m_keys
        assert "OK_BEFORE_B13" in m_keys
        assert mat.purged_by_departure_count >= 1
        assert mat.purged_by_arrival_tail_count >= 1
        assert mat.train_df.filter(pl.col("arr_act_utc") >= HOLDOUT_START_UTC).height == 0
        assert (
            mat.train_df.filter(
                pl.col("arr_act_utc") > mat.purge_spec.arrival_completion_cutoff_utc
            ).height
            == 0
        )

    # 2025-only calibration purge strictly excludes all 2023-2024 rows.
    assert (dev.calibration_2025_purged.train_df["dep_sched_utc"] >= VALIDATION_START_UTC).all()

    # Standalone call also works directly.
    standalone_cal = materialize_pre_holdout_purged_split(
        dev.development_df,
        window_start_utc=VALIDATION_START_UTC,
    )
    assert standalone_cal.train_count == dev.calibration_2025_purged.train_count


# ---------------------------------------------------------------------------
# 4. Adversarial Holdout Firewall & Entry-Point Tests
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_holdout_firewall_blocks_direct_calls_and_training_code_including_trojan_calls(
    tmp_path: Path,
) -> None:
    sample_df = _make_clean_df(
        [
            (
                "H_2026",
                brt_wall_to_utc(2026, 4, 9, 10, 0),
                brt_wall_to_utc(2026, 4, 9, 11, 30),
            )
        ]
    )

    # 1. Direct call to load_holdout_split from non-entrypoint raises HoldoutFirewallError.
    with pytest.raises(HoldoutFirewallError, match="unauthorized caller"):
        load_holdout_split(sample_df, purpose=HoldoutAccessPurpose.FINAL_EVALUATION)

    with pytest.raises(HoldoutFirewallError, match="unauthorized caller"):
        load_holdout_split(sample_df, purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY)

    # 2. Final evaluation entrypoint without explicit confirm_final_evaluation=True raises.
    with pytest.raises(HoldoutFirewallError, match="confirm_final_evaluation=True"):
        load_holdout_for_final_evaluation(sample_df)

    with pytest.raises(HoldoutFirewallError, match="confirm_final_evaluation=True"):
        load_holdout_for_final_evaluation(sample_df, confirm_final_evaluation=False)

    # 3. Training, fitting, calibration, tuning, rolling-origin, and ablation functions
    #    cannot read holdout — EVEN IF they invoke the authorized entry points!
    def train_step3_booster() -> pl.DataFrame:
        return load_holdout_for_final_evaluation(sample_df, confirm_final_evaluation=True)

    def fit_isotonic_calibrator() -> pl.DataFrame:
        return load_holdout_for_replay(sample_df)

    def tune_lightgbm_params() -> pl.DataFrame:
        return load_holdout_split(sample_df, purpose=HoldoutAccessPurpose.FINAL_EVALUATION)

    def run_rolling_origin_harness() -> pl.DataFrame:
        return load_holdout_for_final_evaluation(sample_df, confirm_final_evaluation=True)

    def run_ablation_step() -> pl.DataFrame:
        return load_holdout_for_replay(sample_df)

    class ModelPipeline:
        def fit(self) -> pl.DataFrame:
            return load_holdout_for_final_evaluation(sample_df, confirm_final_evaluation=True)

    for forbidden_callable in (
        train_step3_booster,
        fit_isotonic_calibrator,
        tune_lightgbm_params,
        run_rolling_origin_harness,
        run_ablation_step,
        ModelPipeline().fit,
    ):
        with pytest.raises(HoldoutFirewallError, match="Holdout firewall blocked access"):
            forbidden_callable()

    # 4. Dynamically loaded training module ("flight_ml.infrastructure.ml.trainer_sim")
    #    calling an authorized entrypoint from an innocuously named helper `run()` is blocked!
    sim_path = tmp_path / "trainer_sim.py"
    sim_path.write_text(
        "from flight_ml.infrastructure.data.holdout_entrypoints import (\n"
        "    load_holdout_for_final_evaluation,\n"
        "    load_holdout_for_replay,\n"
        ")\n\n"
        "def execute_eval_bypass(df):\n"
        "    return load_holdout_for_final_evaluation(df, confirm_final_evaluation=True)\n\n"
        "def execute_replay_bypass(df):\n"
        "    return load_holdout_for_replay(df)\n",
        encoding="utf-8",
    )
    mod_name = "flight_ml.infrastructure.ml.trainer_sim"
    spec = importlib.util.spec_from_file_location(mod_name, sim_path)
    assert spec is not None
    assert spec.loader is not None
    dyn_mod: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = dyn_mod
    try:
        spec.loader.exec_module(dyn_mod)
        with pytest.raises(HoldoutFirewallError, match="trainer_sim"):
            dyn_mod.execute_eval_bypass(sample_df)
        with pytest.raises(HoldoutFirewallError, match="trainer_sim"):
            dyn_mod.execute_replay_bypass(sample_df)
    finally:
        sys.modules.pop(mod_name, None)


@pytest.mark.leakage
def test_authorized_entrypoints_audit_logs_and_replay_strips_all_post_cutoff_columns(
    synthetic_raw_dataset: SyntheticDatasetSummary,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    interim_dir = tmp_path / "interim"
    sanitized = sanitize_vra_dataset(
        synthetic_raw_dataset.output_dir,
        output_dir=interim_dir,
        write_outputs=True,
    )
    clean_path = interim_dir / VRA_CLEAN_FILENAME
    sched_path = interim_dir / VRA_SCHEDULED_FILENAME

    caplog.set_level(logging.INFO, logger="flight_disruption.ml_engine.holdout_firewall")

    # 1. Final evaluation entrypoint from Parquet Path.
    eval_df = load_holdout_for_final_evaluation(clean_path, confirm_final_evaluation=True)
    assert eval_df.height > 0
    assert (eval_df["dep_sched_utc"] >= HOLDOUT_START_UTC).all()
    assert (eval_df["dep_sched_utc"] < HOLDOUT_END_UTC).all()
    assert "9901" not in set(eval_df["flight_number"].to_list())
    assert "arr_delay_min" in eval_df.columns

    # 2. Replay entrypoint works identically on BOTH vra_scheduled.parquet (Path & DataFrame)
    #    and vra_clean.parquet, stripping every post-cutoff outcome/status/target column!
    replay_sched_from_path = load_holdout_for_replay(sched_path)
    replay_sched_from_df = load_holdout_for_replay(sanitized.scheduled_df)
    replay_clean_from_path = load_holdout_for_replay(clean_path)

    assert replay_sched_from_path.equals(replay_sched_from_df)
    # Scheduled holdout includes 2026 cancellation (8701) without hindsight removal,
    # while stripping flight_status and is_cancelled so the caller cannot see it was cancelled!
    assert "8701" in set(replay_sched_from_path["flight_number"].to_list())
    assert "9901" not in set(replay_sched_from_path["flight_number"].to_list())

    for replay_df in (replay_sched_from_path, replay_clean_from_path):
        assert (replay_df["dep_sched_utc"] >= HOLDOUT_START_UTC).all()
        assert (replay_df["dep_sched_utc"] < HOLDOUT_END_UTC).all()
        lowered_cols = {c.lower() for c in replay_df.columns}
        assert lowered_cols.isdisjoint(FORBIDDEN_POST_CUTOFF_FEATURE_NAMES)

    # Also test stripping mixed-case target and justification columns on an in-memory frame.
    enriched = sanitized.clean_df.with_columns(
        pl.lit(1).alias("y_sev60"),
        pl.lit(0).alias("Y_DEL15"),
        pl.lit("WEATHER").alias("Justification"),
    )
    replay_enriched = load_holdout_for_replay(enriched)
    assert {c.lower() for c in replay_enriched.columns}.isdisjoint(
        FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
    )

    events = [getattr(rec, "event", rec.getMessage()) for rec in caplog.records]
    assert "holdout_final_evaluation_accessed" in events
    assert "holdout_replay_accessed" in events


# ---------------------------------------------------------------------------
# 5. Static AST Firewall & Dependency-Inversion Enforcement
# ---------------------------------------------------------------------------


def _scan_holdout_firewall_ast(roots: tuple[Path, ...]) -> list[str]:
    """Scan Python modules for unauthorized holdout loader references or reverse coupling."""
    allowed_loader_files = {
        Path("flight_ml/infrastructure/data/splits.py"),
        Path("flight_ml/infrastructure/data/holdout_entrypoints.py"),
    }
    protected_entrypoint_symbols = {
        "holdout_entrypoints",
        "load_holdout_for_final_evaluation",
        "load_holdout_for_replay",
        "build_replay_point_in_time_feature_index",
        "build_replay_point_in_time_feature_index_from_interim",
    }
    violations: list[str] = []

    for root in roots:
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            rel = py_file.relative_to(root)
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))

            # Rule A: application/holdout_firewall.py must not hardcode infrastructure paths.
            if rel == Path("flight_ml/application/holdout_firewall.py"):
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Constant)
                        and isinstance(node.value, str)
                        and "flight_ml.infrastructure" in node.value
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: reverse-coupling string literal {node.value!r}"
                        )

            # Rule B: load_holdout_split is restricted to splits.py & holdout_entrypoints.py.
            if rel not in allowed_loader_files:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name) and node.id == "load_holdout_split":
                        violations.append(
                            f"{rel}:{node.lineno}: direct reference to load_holdout_split"
                        )
                    elif isinstance(node, ast.Attribute) and node.attr == "load_holdout_split":
                        violations.append(
                            f"{rel}:{node.lineno}: attribute reference to load_holdout_split"
                        )
                    elif isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            if alias.name == "load_holdout_split":
                                violations.append(
                                    f"{rel}:{node.lineno}: forbidden import of load_holdout_split"
                                )

            # Rule C: training/calibration/tuning/ablation modules never import entrypoints.
            stem_and_parts = [p.lower() for p in rel.with_suffix("").parts]
            is_training_mod = any(
                seg in FORBIDDEN_CALLER_MODULE_SEGMENTS
                or any(seg.startswith(f"{tok}_") for tok in FORBIDDEN_CALLER_MODULE_SEGMENTS)
                for seg in stem_and_parts
            )
            if is_training_mod:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if "holdout_entrypoints" in alias.name:
                                violations.append(
                                    f"{rel}:{node.lineno}: training module imports {alias.name}"
                                )
                    elif isinstance(node, ast.ImportFrom):
                        mod = node.module or ""
                        imported = {a.name for a in node.names}
                        if "holdout_entrypoints" in mod or (
                            imported & protected_entrypoint_symbols
                        ):
                            violations.append(
                                f"{rel}:{node.lineno}: training module imports holdout entrypoint"
                            )

    return violations


@pytest.mark.leakage
def test_repository_passes_static_holdout_firewall_and_di_ast_rules(tmp_path: Path) -> None:
    assert _scan_holdout_firewall_ast((REPO_ROOT / "src", REPO_ROOT / "scripts")) == []

    # Negative fixture proving all three static rules detect violations.
    fake_src = tmp_path / "src"
    (fake_src / "flight_ml" / "application").mkdir(parents=True)
    (fake_src / "flight_ml" / "infrastructure" / "ml").mkdir(parents=True)
    (fake_src / "flight_ml" / "infrastructure" / "features").mkdir(parents=True)

    (fake_src / "flight_ml" / "application" / "holdout_firewall.py").write_text(
        'BAD = "flight_ml.infrastructure.data.holdout_entrypoints"\n',
        encoding="utf-8",
    )
    (fake_src / "flight_ml" / "infrastructure" / "features" / "leaker.py").write_text(
        "from flight_ml.infrastructure.data.splits import load_holdout_split\n",
        encoding="utf-8",
    )
    (fake_src / "flight_ml" / "infrastructure" / "ml" / "trainer.py").write_text(
        "from flight_ml.infrastructure.data.holdout_entrypoints import load_holdout_for_replay\n",
        encoding="utf-8",
    )

    found = _scan_holdout_firewall_ast((fake_src,))
    assert len(found) == 3


# ---------------------------------------------------------------------------
# 6. Metadata-only split report, minimal Parquet projection & CLI report-splits
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_report_splits_minimal_projection_and_cli_on_m0_09_fixtures(
    synthetic_raw_dataset: SyntheticDatasetSummary,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    interim_dir = tmp_path / "interim"
    sanitized = sanitize_vra_dataset(
        synthetic_raw_dataset.output_dir,
        output_dir=interim_dir,
        write_outputs=True,
    )

    report = summarize_temporal_splits(
        sanitized.clean_df,
        scheduled_df=sanitized.scheduled_df,
    )
    # Partition counts sum exactly to total_clean_rows.
    assert (
        report.out_of_scope_pre_2023_count
        + report.initial_train_count
        + report.purged_2024_2025_total_count
        + report.validation_2025_count
        + report.holdout_2026_count
        + report.out_of_scope_post_holdout_count
        == report.total_clean_rows
    )
    assert report.out_of_scope_post_holdout_count == 1  # M0-09 fixture 9901
    assert report.initial_train_arrivals_at_or_after_2025_brt_count == 0
    assert report.initial_train_arrivals_after_2025_cutoff_count == 0
    assert sum(f.validation_count for f in report.rolling_origin_folds) == (
        report.validation_2025_count
    )
    assert report.scheduled_partition_counts is not None

    # Minimal projection verification: Parquet with ONLY ["dep_sched_utc", "arr_act_utc"] works.
    minimal_parquet = tmp_path / "minimal_two_col.parquet"
    sanitized.clean_df.select(["dep_sched_utc", "arr_act_utc"]).write_parquet(minimal_parquet)
    projected_report = summarize_temporal_splits_from_parquet(minimal_parquet)
    assert projected_report.initial_train_count == report.initial_train_count
    assert projected_report.validation_2025_count == report.validation_2025_count
    assert projected_report.holdout_2026_count == report.holdout_2026_count

    # CLI report-splits human-readable + --write-json + --json + missing-file exit != 0.
    rc = cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "report-splits",
            "--interim-dir",
            str(interim_dir),
            "--write-json",
        ]
    )
    assert rc == 0
    text_out = capsys.readouterr().out
    assert "Temporal Splits, 48h + Arrival-Cutoff Purge" in text_out
    assert (interim_dir / TEMPORAL_SPLIT_REPORT_FILENAME).is_file()

    rc_json = cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "report-splits",
            "--interim-dir",
            str(interim_dir),
            "--json",
        ]
    )
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["total_clean_rows"] == sanitized.clean_df.height
    assert len(parsed["rolling_origin_folds"]) == 12

    rc_missing = cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "report-splits",
            "--interim-dir",
            str(tmp_path / "nonexistent_interim"),
        ]
    )
    assert rc_missing != 0
