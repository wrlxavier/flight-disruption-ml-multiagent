"""Anti-leakage, Holdout Firewall, and offline MLflow tests for M1-13 threshold tuning."""

from __future__ import annotations

import ast
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from flight_ml.application.holdout_firewall import (
    FORBIDDEN_CALLER_MODULE_SEGMENTS,
    AuthorizedHoldoutEntrypoint,
    CallFrameInfo,
    verify_holdout_access,
)
from flight_ml.domain import (
    HOLDOUT_START_UTC,
    HoldoutAccessPurpose,
    HoldoutFirewallError,
    InvalidProbabilityError,
    InvalidSnapshotError,
    InvalidThresholdPolicyError,
    SplitLeakageError,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.evaluation.cli import main as eval_cli_main
from flight_ml.infrastructure.evaluation.threshold_tuning import (
    DEFAULT_THRESHOLDS_REPORT_REL_PATH,
    validate_calibrated_oof_2025_dataframe,
)
from flight_ml.infrastructure.ml.threshold_policy import (
    DEFAULT_DECISION_THRESHOLDS_REL_PATH,
    load_versioned_threshold_policy,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMITTED_POLICY_PATH = REPO_ROOT / DEFAULT_DECISION_THRESHOLDS_REL_PATH


def _make_valid_2025_oof_df(seed: int = 77) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    seq = 0
    for month in (2, 5, 12):
        for day in (4, 15):
            for k in range(15):
                seq += 1
                dep_utc = brt_wall_to_utc(2025, month, day, 9 + (k % 10), 30)
                prob = float(np.clip(rng.beta(0.8, 12.0), 1e-4, 0.95))
                y_val = 1 if (k == 0 or rng.random() < prob) else 0
                rows.append(
                    {
                        "flight_key": f"LEAKTEST_2025_{month:02d}_{seq:04d}",
                        "fold_index": month,
                        "fold_label": f"2025-{month:02d}",
                        "dep_sched_utc": dep_utc,
                        "arr_act_utc": dep_utc + timedelta(minutes=80 + (70 if y_val else 0)),
                        "dep_date_brt": f"2025-{month:02d}-{day:02d}",
                        "y_true": y_val,
                        "calibrated_prob": prob,
                        "selected_calibrator_method": "platt",
                    }
                )
    return pl.DataFrame(
        rows,
        schema={
            "flight_key": pl.String,
            "fold_index": pl.Int16,
            "fold_label": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "dep_date_brt": pl.String,
            "y_true": pl.Int8,
            "calibrated_prob": pl.Float64,
            "selected_calibrator_method": pl.String,
        },
    )


@pytest.mark.leakage
def test_threshold_validation_rejects_2026_holdout_pre_2025_and_fold_01_rows() -> None:
    valid_df = _make_valid_2025_oof_df()
    assert validate_calibrated_oof_2025_dataframe(valid_df).height == valid_df.height

    # 1. Exact 2026 holdout boundary row (2026-01-01 00:00 BRT = HOLDOUT_START_UTC) -> rejected.
    holdout_row = pl.DataFrame(
        {
            "flight_key": ["LEAK_2026_0001"],
            "fold_index": [12],
            "fold_label": ["2025-12"],
            "dep_sched_utc": [HOLDOUT_START_UTC],
            "arr_act_utc": [HOLDOUT_START_UTC + timedelta(hours=2)],
            "dep_date_brt": ["2026-01-01"],
            "y_true": [1],
            "calibrated_prob": [0.35],
            "selected_calibrator_method": ["platt"],
        },
        schema=valid_df.schema,
    )
    with pytest.raises(SplitLeakageError, match="2026\\+ holdout"):
        validate_calibrated_oof_2025_dataframe(pl.concat([valid_df, holdout_row]))

    # 2. Pre-2025 row (2024-12-31 23:30 BRT) -> rejected.
    pre_2025_dep = brt_wall_to_utc(2024, 12, 31, 23, 30)
    pre_row = pl.DataFrame(
        {
            "flight_key": ["LEAK_2024_0001"],
            "fold_index": [2],
            "fold_label": ["2025-02"],
            "dep_sched_utc": [pre_2025_dep],
            "arr_act_utc": [pre_2025_dep + timedelta(hours=1)],
            "dep_date_brt": ["2024-12-31"],
            "y_true": [0],
            "calibrated_prob": [0.05],
            "selected_calibrator_method": ["platt"],
        },
        schema=valid_df.schema,
    )
    with pytest.raises(SplitLeakageError, match="pre-2025"):
        validate_calibrated_oof_2025_dataframe(pl.concat([valid_df, pre_row]))

    # 3. Fold 01 row (calibration fit window only) -> rejected.
    fold1_dep = brt_wall_to_utc(2025, 1, 15, 10, 0)
    fold1_row = pl.DataFrame(
        {
            "flight_key": ["LEAK_FOLD01_0001"],
            "fold_index": [1],
            "fold_label": ["2025-01"],
            "dep_sched_utc": [fold1_dep],
            "arr_act_utc": [fold1_dep + timedelta(hours=2)],
            "dep_date_brt": ["2025-01-15"],
            "y_true": [0],
            "calibrated_prob": [0.04],
            "selected_calibrator_method": ["platt"],
        },
        schema=valid_df.schema,
    )
    with pytest.raises(SplitLeakageError, match="Fold 01"):
        validate_calibrated_oof_2025_dataframe(pl.concat([valid_df, fold1_row]))

    # 4. Mismatched dep_date_brt vs dep_sched_utc -> rejected.
    bad_date = valid_df.with_columns(
        pl.when(pl.col("flight_key") == valid_df["flight_key"][0])
        .then(pl.lit("2025-02-28"))
        .otherwise(pl.col("dep_date_brt"))
        .alias("dep_date_brt")
    )
    with pytest.raises(SplitLeakageError, match="dep_date_brt"):
        validate_calibrated_oof_2025_dataframe(bad_date)


@pytest.mark.leakage
def test_threshold_validation_rejects_duplicates_invalid_probs_and_calibrator_mismatch() -> None:
    valid_df = _make_valid_2025_oof_df()

    # Duplicate flight_key -> rejected.
    with pytest.raises(InvalidSnapshotError, match="duplicate"):
        validate_calibrated_oof_2025_dataframe(pl.concat([valid_df, valid_df.head(1)]))

    # Out-of-range probability -> rejected.
    bad_prob = valid_df.with_columns(
        pl.when(pl.col("flight_key") == valid_df["flight_key"][0])
        .then(pl.lit(1.05))
        .otherwise(pl.col("calibrated_prob"))
        .alias("calibrated_prob")
    )
    with pytest.raises(InvalidProbabilityError, match=r"\[0\.0, 1\.0\]"):
        validate_calibrated_oof_2025_dataframe(bad_prob)

    # NaN probability -> rejected.
    nan_prob = valid_df.with_columns(
        pl.when(pl.col("flight_key") == valid_df["flight_key"][0])
        .then(pl.lit(float("nan")))
        .otherwise(pl.col("calibrated_prob"))
        .alias("calibrated_prob")
    )
    with pytest.raises(InvalidProbabilityError, match="non-finite"):
        validate_calibrated_oof_2025_dataframe(nan_prob)

    # Calibrator method mismatch -> rejected.
    with pytest.raises(InvalidThresholdPolicyError, match="Calibrator method mismatch"):
        validate_calibrated_oof_2025_dataframe(valid_df, expected_calibrator_method="isotonic")


@pytest.mark.leakage
def test_holdout_firewall_blocks_threshold_tuning_and_allows_serving_threshold_policy() -> None:
    assert "threshold_tuning" in FORBIDDEN_CALLER_MODULE_SEGMENTS

    # Even if an authorized entrypoint appears on the stack, any ancestor in
    # threshold_tuning MUST be blocked by the Holdout Firewall.
    authorized = (
        AuthorizedHoldoutEntrypoint(
            module_name="flight_ml.infrastructure.data.holdout_entrypoints",
            function_name="load_holdout_for_final_evaluation",
            purpose=HoldoutAccessPurpose.FINAL_EVALUATION,
        ),
        AuthorizedHoldoutEntrypoint(
            module_name="flight_ml.infrastructure.data.holdout_entrypoints",
            function_name="load_holdout_for_replay",
            purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY,
        ),
    )
    for purpose, ep_fn in (
        (HoldoutAccessPurpose.FINAL_EVALUATION, "load_holdout_for_final_evaluation"),
        (HoldoutAccessPurpose.OPERATIONAL_REPLAY, "load_holdout_for_replay"),
    ):
        trojan_stack = (
            CallFrameInfo(
                module_name="flight_ml.infrastructure.data.holdout_entrypoints",
                function_name=ep_fn,
            ),
            CallFrameInfo(
                module_name="flight_ml.infrastructure.evaluation.threshold_tuning",
                function_name="evaluate_threshold_policy_on_2025_oof",
            ),
        )
        with pytest.raises(HoldoutFirewallError, match="threshold_tuning"):
            verify_holdout_access(
                purpose=purpose,
                call_stack=trojan_stack,
                authorized_entrypoints=authorized,
            )

    # Serving-safe threshold_policy.py must NOT match any forbidden segment and
    # must NOT import flight_ml.infrastructure.evaluation.
    serving_mod_path = REPO_ROOT / "src/flight_ml/infrastructure/ml/threshold_policy.py"
    for seg in ("flight_ml", "infrastructure", "ml", "threshold_policy"):
        assert seg not in FORBIDDEN_CALLER_MODULE_SEGMENTS
        assert not any(seg.startswith(f"{tok}_") for tok in FORBIDDEN_CALLER_MODULE_SEGMENTS)

    tree = ast.parse(serving_mod_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("flight_ml.infrastructure.evaluation")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("flight_ml.infrastructure.evaluation")


@pytest.mark.leakage
def test_cli_thresholds_offline_end_to_end_with_mlflow3_sqlite(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    oof_df = _make_valid_2025_oof_df()
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True)
    oof_path = processed_dir / "oof_step3_calibrated_2025.parquet"
    oof_df.write_parquet(oof_path)

    policy = load_versioned_threshold_policy(COMMITTED_POLICY_PATH)
    policy_path = tmp_path / DEFAULT_DECISION_THRESHOLDS_REL_PATH
    policy_path.parent.mkdir(parents=True)
    policy_path.write_text(json.dumps(policy.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    report_path = tmp_path / DEFAULT_THRESHOLDS_REPORT_REL_PATH
    db_path = tmp_path / "mlflow.db"
    artifact_root = tmp_path / "mlartifacts"

    rc = eval_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "thresholds",
            "--policy",
            str(policy_path),
            "--oof-parquet",
            str(oof_path),
            "--processed-dir",
            str(processed_dir),
            "--tracking-uri",
            f"sqlite:///{db_path}",
            "--artifact-root",
            str(artifact_root),
            "--output-report",
            str(report_path),
            "--json",
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["holdout_rows_accessed"] == 0
    assert stdout_payload["monotonicity_verified"] is True
    assert stdout_payload["evaluated_rows"] == oof_df.height
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8")) == stdout_payload

    # Verify MLflow 3 SQLite run recorded params, metrics, tags, and JSON artifacts.
    tracker = Mlflow3SqliteTracker(
        f"sqlite:///{db_path}",
        base_dir=tmp_path,
        artifact_root=artifact_root,
    )
    exp = tracker.client.get_experiment_by_name("m1-13-decision-thresholds")
    assert exp is not None
    runs = tracker.client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.params["holdout_rows_accessed"] == "0"
    assert run.data.params["policy_version"] == "v1.0.0"
    assert run.data.metrics["level/routine/t_star"] == pytest.approx(0.20)
    assert run.data.metrics["level/tight_connection/t_star"] == pytest.approx(0.10)
    assert run.data.metrics["level/non_postponable_commitment/t_star"] == pytest.approx(0.05)
    assert run.data.tags["governance.holdout_rows_accessed"] == "0"
