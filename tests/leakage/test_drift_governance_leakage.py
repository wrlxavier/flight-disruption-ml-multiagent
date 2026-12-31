"""Anti-leakage, 27-day label-lag perturbation, and Holdout Firewall tests for M1-15 drift."""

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
    AuthorizedHoldoutEntrypoint,
    CallFrameInfo,
    verify_holdout_access,
)
from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    FeatureDtype,
    FeatureStep,
    HoldoutAccessPurpose,
    HoldoutFirewallError,
    SplitLeakageError,
    brt_wall_to_utc,
    build_default_drift_monitoring_policy,
)
from flight_ml.infrastructure.evaluation.cli import main as eval_cli_main
from flight_ml.infrastructure.evaluation.drift import (
    DEFAULT_DRIFT_REPORT_REL_PATH,
    SNAPSHOT_PTB_MID_EVENT_BRT,
    SNAPSHOT_YEAR_END_2025_BRT,
    evaluate_drift_governance_frames,
    reconcile_flights_as_of,
    reconcile_monthly_cohort_as_of,
)
from flight_ml.infrastructure.ml.drift_policy import (
    DEFAULT_DRIFT_THRESHOLDS_REL_PATH,
    save_drift_monitoring_policy,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker

REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_ROW_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "flight_key",
        "flight_number",
        "dep_act_utc",
        "arr_act_utc",
        "arr_delay_min",
        "dep_delay_min",
    }
)


def _assert_no_row_level_keys(obj: Any, *, path: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in _FORBIDDEN_ROW_LEVEL_KEYS, (
                f"Committed drift report contains forbidden row-level key {k!r} at {path}."
            )
            _assert_no_row_level_keys(v, path=f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_row_level_keys(item, path=f"{path}[{idx}]")


def _build_synthetic_77_feature_dev_dataset(
    seed: int = 2026,
) -> dict[str, pl.DataFrame]:
    """Construct compact valid 2023-2025 77-feature, target, OOF, and scheduled DataFrames."""
    rng = np.random.default_rng(seed)
    feature_specs = [
        FEATURE_REGISTRY_V1.get(c)
        for c in FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    ]

    def _make_rows(
        year_months: list[tuple[int, int]],
        rows_per_month: int,
        partition: str,
        *,
        day: int = 12,
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        feat_data: dict[str, list[Any]] = {FLIGHT_KEY_COLUMN: []}
        for spec in feature_specs:
            feat_data[spec.name] = []

        target_rows: list[dict[str, Any]] = []
        sched_rows: list[dict[str, Any]] = []

        for year, month in year_months:
            for k in range(rows_per_month):
                fk = f"SYN_{year}_{month:02d}_{partition}_{k:03d}"
                dep_utc = brt_wall_to_utc(year, month, day, 8 + (k % 12), 0, 0)
                arr_utc = dep_utc + timedelta(hours=2)
                y60 = 1 if k == 0 else 0
                y45 = 1 if k <= 1 else 0
                y15 = 1 if k <= 3 else 0

                airline = "PTB" if (year < 2025 and k == 1) else ("AZU" if k % 2 == 0 else "TAM")
                origin = "SBPA" if (year == 2023 and k == 2) else "SBSP"
                dest = "SBGR" if k % 2 == 0 else "SBRJ"
                equip = "AT76" if airline == "PTB" else "A320"

                feat_data[FLIGHT_KEY_COLUMN].append(fk)
                for spec in feature_specs:
                    if spec.name == "airline_icao":
                        feat_data[spec.name].append(airline)
                    elif spec.name == "origin_icao":
                        feat_data[spec.name].append(origin)
                    elif spec.name == "dest_icao":
                        feat_data[spec.name].append(dest)
                    elif spec.name == "equipment_model":
                        feat_data[spec.name].append(equip)
                    elif spec.is_binary_flag:
                        feat_data[spec.name].append(int(rng.integers(0, 2)))
                    elif spec.dtype in (FeatureDtype.INT8, FeatureDtype.INT16, FeatureDtype.INT64):
                        lo = int(spec.min_value) if spec.min_value is not None else 0
                        hi = int(spec.max_value) if spec.max_value is not None else lo + 20
                        feat_data[spec.name].append(int(rng.integers(lo, max(lo + 1, hi + 1))))
                    else:
                        lo_f = float(spec.min_value) if spec.min_value is not None else -1.0
                        hi_f = float(spec.max_value) if spec.max_value is not None else lo_f + 10.0
                        feat_data[spec.name].append(float(rng.uniform(lo_f, max(lo_f + 0.5, hi_f))))

                target_rows.append(
                    {
                        "flight_key": fk,
                        "dep_sched_utc": dep_utc,
                        "cutoff_utc": dep_utc - timedelta(hours=2),
                        "arr_act_utc": arr_utc,
                        "arr_delay_min": 75 if y60 else 5,
                        "y_sev60": y60,
                        "y_sev45": y45,
                        "y_del15": y15,
                        "split_partition": partition,
                    }
                )
                sched_rows.append(
                    {
                        "flight_key": fk,
                        "airline_icao": airline,
                        "origin_icao": origin,
                        "dest_icao": dest,
                        "equipment_model": equip,
                        "dep_sched_utc": dep_utc,
                        "is_cancelled": False,
                    }
                )

        feat_schema: dict[str, pl.DataType] = {FLIGHT_KEY_COLUMN: pl.String()}
        for spec in feature_specs:
            if spec.dtype is FeatureDtype.STRING:
                feat_schema[spec.name] = pl.String()
            elif spec.dtype is FeatureDtype.INT8:
                feat_schema[spec.name] = pl.Int8()
            elif spec.dtype is FeatureDtype.INT16:
                feat_schema[spec.name] = pl.Int16()
            elif spec.dtype is FeatureDtype.INT64:
                feat_schema[spec.name] = pl.Int64()
            else:
                feat_schema[spec.name] = pl.Float64()

        return (
            pl.DataFrame(feat_data, schema=feat_schema),
            pl.DataFrame(
                target_rows,
                schema={
                    "flight_key": pl.String,
                    "dep_sched_utc": pl.Datetime("us", "UTC"),
                    "cutoff_utc": pl.Datetime("us", "UTC"),
                    "arr_act_utc": pl.Datetime("us", "UTC"),
                    "arr_delay_min": pl.Int64,
                    "y_sev60": pl.Int8,
                    "y_sev45": pl.Int8,
                    "y_del15": pl.Int8,
                    "split_partition": pl.String,
                },
            ),
            pl.DataFrame(
                sched_rows,
                schema={
                    "flight_key": pl.String,
                    "airline_icao": pl.String,
                    "origin_icao": pl.String,
                    "dest_icao": pl.String,
                    "equipment_model": pl.String,
                    "dep_sched_utc": pl.Datetime("us", "UTC"),
                    "is_cancelled": pl.Boolean,
                },
            ),
        )

    train_f, train_t, train_s = _make_rows(
        [(2023, m) for m in range(1, 13)] + [(2024, m) for m in range(1, 13)],
        rows_per_month=10,
        partition="initial_train",
    )
    bridge_f, bridge_t, bridge_s = _make_rows(
        [(2024, 12)],
        rows_per_month=4,
        partition="purged_2024_2025",
        day=30,
    )
    val_f, val_t, val_s = _make_rows(
        [(2025, m) for m in range(1, 13)],
        rows_per_month=10,
        partition="validation",
    )

    oof_raw = (
        val_t.select(["flight_key", "dep_sched_utc", "arr_act_utc", "y_sev60"])
        .rename({"y_sev60": "y_true"})
        .with_columns(
            pl.lit(0.04).alias("raw_prob"),
            pl.lit(0.03).alias("prior_train_prevalence"),
        )
    )
    oof_cal = oof_raw.filter(pl.col("dep_sched_utc") >= brt_wall_to_utc(2025, 2, 1)).with_columns(
        pl.lit(0.035).alias("calibrated_prob"),
        pl.lit("platt").alias("selected_calibrator_method"),
    )

    return {
        "bridge_f": bridge_f,
        "oof_cal": oof_cal,
        "oof_raw": oof_raw,
        "sched": pl.concat([train_s, bridge_s, val_s]),
        "targets": pl.concat([train_t, bridge_t, val_t]),
        "train_f": train_f,
        "val_f": val_f,
    }


@pytest.mark.leakage
def test_adversarial_label_perturbation_inside_27d_lag_produces_identical_reconciliation() -> None:
    """Flipping ALL labels inside the 27-day ANAC lag window must produce 0.0 change."""
    policy = build_default_drift_monitoring_policy()

    # 1. Monthly-batch adversarial perturbation at 2025-12-31 23:59:59 BRT (2025-12 pending).
    y_dec_orig = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    y_dec_poisoned = (1 - y_dec_orig).astype(np.int8)
    p_dec = np.linspace(0.01, 0.25, 10, dtype=np.float64)

    rec_orig = reconcile_monthly_cohort_as_of(
        year=2025,
        month=12,
        as_of_utc=SNAPSHOT_YEAR_END_2025_BRT,
        policy=policy,
        ref_positives=30,
        ref_total=1_000,
        ref_cancellation_rate=0.02,
        scheduled_count=15,
        cancelled_count=5,
        y_sev60=y_dec_orig,
        pred_probs=p_dec,
    )
    rec_poisoned = reconcile_monthly_cohort_as_of(
        year=2025,
        month=12,
        as_of_utc=SNAPSHOT_YEAR_END_2025_BRT,
        policy=policy,
        ref_positives=30,
        ref_total=1_000,
        ref_cancellation_rate=0.02,
        scheduled_count=15,
        cancelled_count=15,  # poisoned cancellations too
        y_sev60=y_dec_poisoned,
        pred_probs=p_dec,
    )
    assert rec_orig.to_dict() == rec_poisoned.to_dict()
    assert rec_orig.status.value == "pending_label_lag"

    # 2. Rolling-flight adversarial perturbation at 2025-03-31 23:59:59 BRT:
    # Flights arriving <= 2025-03-04 23:59:59 BRT are matured; later arrivals are pending.
    matured_dep = brt_wall_to_utc(2025, 2, 20, 10, 0, 0)
    pending_dep = brt_wall_to_utc(2025, 3, 15, 10, 0, 0)
    df_orig = pl.DataFrame(
        {
            "dep_sched_utc": [matured_dep, matured_dep, pending_dep, pending_dep],
            "arr_act_utc": [
                matured_dep + timedelta(hours=2),
                matured_dep + timedelta(hours=2),
                pending_dep + timedelta(hours=2),
                pending_dep + timedelta(hours=2),
            ],
            "y_sev60": [0, 1, 0, 0],
            "calibrated_prob": [0.02, 0.25, 0.05, 0.15],
        },
        schema={
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "y_sev60": pl.Int8,
            "calibrated_prob": pl.Float64,
        },
    )
    df_poisoned = df_orig.with_columns(
        pl.when(pl.col("dep_sched_utc") == pending_dep)
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.col("y_sev60"))
        .alias("y_sev60")
    )

    roll_orig = reconcile_flights_as_of(
        df_orig,
        as_of_utc=SNAPSHOT_PTB_MID_EVENT_BRT,
        policy=policy,
        ref_positives=30,
        ref_total=1_000,
        pred_col="calibrated_prob",
    )
    roll_poisoned = reconcile_flights_as_of(
        df_poisoned,
        as_of_utc=SNAPSHOT_PTB_MID_EVENT_BRT,
        policy=policy,
        ref_positives=30,
        ref_total=1_000,
        pred_col="calibrated_prob",
    )
    assert roll_orig.to_dict() == roll_poisoned.to_dict()
    assert roll_orig.reconciled_flights_count == 2
    assert roll_orig.pending_label_lag_count == 2


@pytest.mark.leakage
def test_drift_governance_rejects_2026_holdout_and_pre_2023_rows() -> None:
    """Fail closed immediately if any 2026 holdout or pre-2023 row enters drift analysis."""
    policy = build_default_drift_monitoring_policy()
    ds = _build_synthetic_77_feature_dev_dataset()

    # 1. Inject 1 row at exact HOLDOUT_START_UTC into targets -> rejected.
    bad_target_row = (
        ds["targets"]
        .head(1)
        .with_columns(
            pl.lit("LEAK_2026_T").alias("flight_key"),
            pl.lit(HOLDOUT_START_UTC, dtype=pl.Datetime("us", "UTC")).alias("dep_sched_utc"),
        )
    )
    with pytest.raises(SplitLeakageError, match="2026\\+ holdout"):
        evaluate_drift_governance_frames(
            train_features_df=ds["train_f"],
            bridge_features_df=ds["bridge_f"],
            val_2025_features_df=ds["val_f"],
            targets_dev_df=pl.concat([ds["targets"], bad_target_row]),
            scheduled_dev_df=ds["sched"],
            policy=policy,
        )

    # 2. Inject 1 row at HOLDOUT_START_UTC into scheduled -> rejected.
    bad_sched_row = (
        ds["sched"]
        .head(1)
        .with_columns(
            pl.lit("LEAK_2026_S").alias("flight_key"),
            pl.lit(HOLDOUT_START_UTC, dtype=pl.Datetime("us", "UTC")).alias("dep_sched_utc"),
        )
    )
    with pytest.raises(SplitLeakageError, match="2026\\+ holdout"):
        evaluate_drift_governance_frames(
            train_features_df=ds["train_f"],
            bridge_features_df=ds["bridge_f"],
            val_2025_features_df=ds["val_f"],
            targets_dev_df=ds["targets"],
            scheduled_dev_df=pl.concat([ds["sched"], bad_sched_row]),
            policy=policy,
        )

    # 3. Inject 1 pre-2023 row into oof_raw -> rejected.
    bad_oof = (
        ds["oof_raw"]
        .head(1)
        .with_columns(
            pl.lit(brt_wall_to_utc(2022, 12, 31, 23, 0, 0), dtype=pl.Datetime("us", "UTC")).alias(
                "dep_sched_utc"
            )
        )
    )
    with pytest.raises(SplitLeakageError, match="pre-2023"):
        evaluate_drift_governance_frames(
            train_features_df=ds["train_f"],
            bridge_features_df=ds["bridge_f"],
            val_2025_features_df=ds["val_f"],
            targets_dev_df=ds["targets"],
            scheduled_dev_df=ds["sched"],
            policy=policy,
            oof_raw_2025_df=pl.concat([ds["oof_raw"], bad_oof]),
        )


@pytest.mark.leakage
def test_drift_modules_never_import_holdout_loaders_and_stay_firewall_blocked() -> None:
    """AST + Holdout Firewall audit confirming drift modules cannot touch 2026 holdout."""
    for rel_path in (
        "src/flight_ml/infrastructure/evaluation/drift.py",
        "src/flight_ml/infrastructure/ml/drift_policy.py",
    ):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "holdout_entrypoints" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = {alias.name for alias in node.names}
                assert "holdout_entrypoints" not in mod
                assert "load_holdout_split" not in names
                assert "load_holdout_for_final_evaluation" not in names
                assert "load_holdout_for_replay" not in names

    # Verify Holdout Firewall allowlist rejects direct drift caller frames.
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
    drift_stack = (
        CallFrameInfo(
            module_name="flight_ml.infrastructure.evaluation.drift",
            function_name="run_drift_governance_analysis_from_processed",
        ),
    )
    for purpose in (HoldoutAccessPurpose.FINAL_EVALUATION, HoldoutAccessPurpose.OPERATIONAL_REPLAY):
        with pytest.raises(HoldoutFirewallError):
            verify_holdout_access(
                purpose=purpose,
                call_stack=drift_stack,
                authorized_entrypoints=authorized,
            )


@pytest.mark.leakage
def test_cli_drift_offline_end_to_end_mlflow3_and_zero_row_level_data(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Run `flight-eval drift` offline on synthetic 2023-2025 data with MLflow 3 SQLite."""
    ds = _build_synthetic_77_feature_dev_dataset()
    processed_dir = tmp_path / "data" / "processed"
    interim_dir = tmp_path / "data" / "interim"
    processed_dir.mkdir(parents=True)
    interim_dir.mkdir(parents=True)

    ds["train_f"].write_parquet(processed_dir / "features_train_2023_2024.parquet")
    ds["bridge_f"].write_parquet(processed_dir / "features_bridge_2024_purge.parquet")
    ds["val_f"].write_parquet(processed_dir / "features_val_2025.parquet")
    ds["targets"].write_parquet(processed_dir / "targets_dev_2023_2025.parquet")
    ds["oof_raw"].write_parquet(processed_dir / "oof_step3_selected_2025.parquet")
    ds["oof_cal"].write_parquet(processed_dir / "oof_step3_calibrated_2025.parquet")

    # Add a 2026 row to vra_scheduled.parquet to prove the lazy loader physically filters it out!
    sched_with_2026 = pl.concat(
        [
            ds["sched"],
            ds["sched"]
            .head(1)
            .with_columns(
                pl.lit("HOLDOUT_2026_IGNORED").alias("flight_key"),
                pl.lit(HOLDOUT_START_UTC, dtype=pl.Datetime("us", "UTC")).alias("dep_sched_utc"),
            ),
        ]
    )
    sched_with_2026.write_parquet(interim_dir / "vra_scheduled.parquet")

    policy = build_default_drift_monitoring_policy()
    policy_path = tmp_path / DEFAULT_DRIFT_THRESHOLDS_REL_PATH
    save_drift_monitoring_policy(policy, policy_path)

    report_path = tmp_path / DEFAULT_DRIFT_REPORT_REL_PATH
    db_path = tmp_path / "mlflow.db"
    artifact_root = tmp_path / "mlartifacts"

    rc = eval_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "drift",
            "--policy",
            str(policy_path),
            "--processed-dir",
            str(processed_dir),
            "--interim-dir",
            str(interim_dir),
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
    payload = json.loads(capsys.readouterr().out)
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8")) == payload

    assert payload["governance"]["holdout_rows_accessed"] == 0
    assert payload["governance"]["anac_label_lag_days"] == 27
    assert payload["governance"]["row_level_data_included"] is False
    assert payload["governance"]["population_counts"]["dev_2023_2025_scheduled_total"] == (
        ds["sched"].height
    )
    assert payload["regime_shifts"]["sbpa_closure_2024"]["governance_report_only"] is True
    assert payload["regime_shifts"]["sbpa_closure_2024"]["excluded_from_replay_simulator"] is True
    assert payload["regime_shifts"]["ptb_suspension_2025"]["governance_report_only"] is True
    assert payload["regime_shifts"]["ptb_suspension_2025"]["excluded_from_replay_simulator"] is True
    assert payload["champion_2025_monitoring"]["as_of_reconciliation_snapshots"][
        "year_end_2025_brt"
    ]["pending_month_labels"] == ["2025-12"]

    # Recursive check: zero row-level fields anywhere in committed report JSON.
    _assert_no_row_level_keys(payload)

    # Verify MLflow 3 SQLite tracking recorded params, metrics, tags, and artifacts.
    tracker = Mlflow3SqliteTracker(
        f"sqlite:///{db_path}",
        base_dir=tmp_path,
        artifact_root=artifact_root,
    )
    exp = tracker.client.get_experiment_by_name("m1-15-drift-governance")
    assert exp is not None
    runs = tracker.client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.data.params["holdout_rows_accessed"] == "0"
    assert run.data.params["anac_label_lag_days"] == "27"
    assert run.data.tags["governance.holdout_rows_accessed"] == "0"
    assert run.data.tags["governance.excluded_from_replay_simulator"] == "true"
