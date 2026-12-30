"""Anti-leakage, determinism, and end-to-end tests for the 2025 rolling-origin harness.

Executes 100% offline against compact synthetic 2023-2025 matrices matching
``FEATURE_REGISTRY_V1`` with zero real data and outbound sockets blocked.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    VALIDATION_START_UTC,
    FeatureDtype,
    FeatureStep,
    PostCutoffFeatureError,
    SplitLeakageError,
    SplitPartition,
    TargetName,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.manifest import compute_sha256
from flight_ml.infrastructure.data.splits import (
    assign_split_partition,
    materialize_initial_training_split,
    materialize_pre_holdout_purged_split,
)
from flight_ml.infrastructure.data.vra_sanitizer import compute_dataframe_content_hash
from flight_ml.infrastructure.evaluation.cli import main as eval_cli_main
from flight_ml.infrastructure.evaluation.rolling_origin import (
    CategoricalVocabEncoder,
    RollingOriginConfig,
    run_rolling_origin_from_processed,
    run_rolling_origin_validation,
)
from flight_ml.infrastructure.features.materializer import (
    FEATURE_MATRIX_MANIFEST_FILENAME,
    FEATURES_BRIDGE_FILENAME,
    FEATURES_TRAIN_FILENAME,
    FEATURES_VAL_2025_FILENAME,
    TARGETS_DEV_FILENAME,
)


def _build_synthetic_dev_matrices(
    *,
    seed: int = 42,
    include_arrival_tail_at_fold_2: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generate compact 2023-2025 feature & target DataFrames covering all 12 2025 folds."""
    rng = np.random.default_rng(seed)

    flight_keys: list[str] = []
    dep_utcs: list[datetime] = []
    arr_utcs: list[datetime] = []
    arr_delays: list[int] = []
    airlines: list[str] = []
    origins: list[str] = []
    dests: list[str] = []
    equipments: list[str] = []
    visibilities: list[float] = []
    dep_delays_net: list[float] = []

    idx = 0

    def _add_flight(
        dep_utc: datetime,
        *,
        arr_delay_min: int,
        airline: str,
        origin: str,
        dest: str,
        equipment: str,
        vis_sm: float,
        net_delay: float,
        explicit_arr_utc: datetime | None = None,
        key_prefix: str = "SYN",
    ) -> None:
        nonlocal idx
        idx += 1
        flight_keys.append(f"{key_prefix}_{idx:06d}")
        dep_utcs.append(dep_utc)
        arr_utcs.append(
            explicit_arr_utc
            if explicit_arr_utc is not None
            else dep_utc + timedelta(minutes=90 + arr_delay_min)
        )
        arr_delays.append(arr_delay_min)
        airlines.append(airline)
        origins.append(origin)
        dests.append(dest)
        equipments.append(equipment)
        visibilities.append(vis_sm)
        dep_delays_net.append(net_delay)

    airlines_pool = ("AZU", "GLO", "TAM")
    airports_pool = ("SBGR", "SBSP", "SBRJ", "SBCF", "SBKP")
    equip_pool = ("A320", "B738", "E195")

    # 1. 2023-2024 training rows (240 rows spanning 2023-02 .. 2024-12-20 BRT).
    for month_offset in range(24):
        year = 2023 + (month_offset // 12)
        month = (month_offset % 12) + 1
        for k in range(10):
            day = 2 + (k * 2)
            dep = brt_wall_to_utc(year, month, day, 8 + (k % 12), 0)
            is_bad = k % 4 == 0
            vis = float(rng.uniform(0.2, 1.5) if is_bad else rng.uniform(5.0, 10.0))
            net_d = float(rng.uniform(25.0, 80.0) if is_bad else rng.uniform(-5.0, 15.0))
            delay = int(rng.integers(65, 180) if is_bad else rng.integers(-10, 40))
            _add_flight(
                dep,
                arr_delay_min=delay,
                airline=airlines_pool[k % 3],
                origin=airports_pool[k % 5],
                dest=airports_pool[(k + 1) % 5],
                equipment=equip_pool[k % 3],
                vis_sm=vis,
                net_delay=net_d,
            )

    # 2. 2024/2025 bridge purge rows (2024-12-30 & 2024-12-31 BRT).
    for k in range(4):
        dep = brt_wall_to_utc(2024, 12, 30 + (k // 2), 10 + (k % 2) * 4, 0)
        _add_flight(
            dep,
            arr_delay_min=10 if k % 2 == 0 else 80,
            airline="GLO",
            origin="SBGR",
            dest="SBRJ",
            equipment="B738",
            vis_sm=6.0 if k % 2 == 0 else 0.5,
            net_delay=5.0 if k % 2 == 0 else 45.0,
            key_prefix="BRIDGE",
        )

    # 3. 2025 validation rows across ALL 12 months (20 rows/month -> 240 rows total,
    #    each month spanning multiple BRT days and containing both positives & negatives).
    for month in range(1, 13):
        for k in range(20):
            day = 3 + (k % 20)
            dep = brt_wall_to_utc(2025, month, day, 7 + (k % 15), 15)
            is_bad = k % 5 == 0
            vis = float(rng.uniform(0.2, 1.5) if is_bad else rng.uniform(5.0, 10.0))
            net_d = float(rng.uniform(30.0, 75.0) if is_bad else rng.uniform(-5.0, 12.0))
            delay = int(rng.integers(65, 160) if is_bad else rng.integers(-10, 40))
            # Inject an unseen airline/equipment token in Fold 12 to test unseen category -> NaN.
            airline_tok = "UNSEEN_AIR" if (month == 12 and k == 0) else airlines_pool[k % 3]
            _add_flight(
                dep,
                arr_delay_min=delay,
                airline=airline_tok,
                origin=airports_pool[k % 5],
                dest=airports_pool[(k + 2) % 5],
                equipment=equip_pool[k % 3],
                vis_sm=vis,
                net_delay=net_d,
                key_prefix=f"V25M{month:02d}",
            )

    # Optional adversarial +2,880-min arrival-tail flight departing 49 h before 2025-02-01 BRT
    # (< 48 h departure cutoff!) and landing 1 h AFTER 2025-02-01 00:00 BRT!
    if include_arrival_tail_at_fold_2:
        feb_start = brt_wall_to_utc(2025, 2, 1, 0, 0)
        _add_flight(
            feb_start - timedelta(hours=49),
            arr_delay_min=2880,
            airline="TAM",
            origin="SBSP",
            dest="SBGR",
            equipment="A320",
            vis_sm=0.3,
            net_delay=60.0,
            explicit_arr_utc=feb_start + timedelta(hours=1),
            key_prefix="TAIL2880_F2",
        )

    n = len(flight_keys)

    # Construct full 77-feature DataFrame matching FEATURE_REGISTRY_V1 exact dtypes and bounds.
    feature_data: dict[str, pl.Series] = {
        FLIGHT_KEY_COLUMN: pl.Series(FLIGHT_KEY_COLUMN, flight_keys, dtype=pl.String),
    }
    for spec in FEATURE_REGISTRY_V1.features:
        name = spec.name
        if name == "airline_icao":
            feature_data[name] = pl.Series(name, airlines, dtype=pl.String)
        elif name == "origin_icao":
            feature_data[name] = pl.Series(name, origins, dtype=pl.String)
        elif name == "dest_icao":
            feature_data[name] = pl.Series(name, dests, dtype=pl.String)
        elif name == "equipment_model":
            feature_data[name] = pl.Series(name, equipments, dtype=pl.String)
        elif name == "origin_visibility_sm":
            feature_data[name] = pl.Series(name, visibilities, dtype=pl.Float64)
        elif name == "orig_dep_mean_delay_2h":
            feature_data[name] = pl.Series(name, dep_delays_net, dtype=pl.Float64)
        elif spec.dtype is FeatureDtype.INT8:
            val_int = 1 if spec.min_value == 1.0 else 0
            feature_data[name] = pl.Series(name, [val_int] * n, dtype=pl.Int8)
        elif spec.dtype is FeatureDtype.INT16:
            feature_data[name] = pl.Series(name, [5] * n, dtype=pl.Int16)
        elif spec.dtype is FeatureDtype.INT64:
            feature_data[name] = pl.Series(name, [10] * n, dtype=pl.Int64)
        elif spec.dtype is FeatureDtype.FLOAT64:
            default_val = 100.0 if (spec.min_value is not None and spec.min_value >= 1.0) else 0.1
            if spec.max_value is not None and default_val > spec.max_value:
                default_val = 0.05
            feature_data[name] = pl.Series(name, [default_val] * n, dtype=pl.Float64)
        else:
            feature_data[name] = pl.Series(name, ["UNK"] * n, dtype=pl.String)

    features_df = pl.DataFrame(feature_data)

    raw_targets = pl.DataFrame(
        {
            FLIGHT_KEY_COLUMN: pl.Series(FLIGHT_KEY_COLUMN, flight_keys, dtype=pl.String),
            "dep_sched_utc": pl.Series("dep_sched_utc", dep_utcs, dtype=pl.Datetime("us", "UTC")),
            "cutoff_utc": pl.Series(
                "cutoff_utc",
                [d - timedelta(hours=2) for d in dep_utcs],
                dtype=pl.Datetime("us", "UTC"),
            ),
            "arr_act_utc": pl.Series("arr_act_utc", arr_utcs, dtype=pl.Datetime("us", "UTC")),
            "arr_delay_min": pl.Series("arr_delay_min", arr_delays, dtype=pl.Int64),
            TargetName.Y_SEV60.value: pl.Series(
                TargetName.Y_SEV60.value,
                [1 if d > 60 else 0 for d in arr_delays],
                dtype=pl.Int8,
            ),
            TargetName.Y_SEV45.value: pl.Series(
                TargetName.Y_SEV45.value,
                [1 if d > 45 else 0 for d in arr_delays],
                dtype=pl.Int8,
            ),
            TargetName.Y_DEL15.value: pl.Series(
                TargetName.Y_DEL15.value,
                [1 if d > 15 else 0 for d in arr_delays],
                dtype=pl.Int8,
            ),
        }
    )
    targets_df = assign_split_partition(raw_targets)
    return features_df, targets_df


def _materialize_synthetic_processed_dir(
    root: Path,
    features_df: pl.DataFrame,
    targets_df: pl.DataFrame,
) -> tuple[Path, Path]:
    """Write synthetic ``data/processed/`` Parquet matrices + ``data/manifest.json``."""
    manifest_path = root / "data" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_payload = {
        "files": [
            {
                "relative_path": "data/raw/ourairports/airports.csv",
                "retrieved_at": "2026-12-22T00:00:00+00:00",
                "sha256": "a" * 64,
                "size_bytes": 512,
                "source": "ourairports",
                "source_url": "https://example.test/airports.csv",
            },
            {
                "relative_path": "data/raw/vra/2025/VRA_2025_01.csv",
                "retrieved_at": "2026-12-22T00:00:00+00:00",
                "sha256": "b" * 64,
                "size_bytes": 1024,
                "source": "anac_vra",
                "source_url": "https://example.test/VRA_2025_01.csv",
            },
            {
                "relative_path": "data/raw/iem_asos_metar/SBGR.csv",
                "retrieved_at": "2026-12-22T00:00:00+00:00",
                "sha256": "c" * 64,
                "size_bytes": 2048,
                "source": "iem_asos_metar",
                "source_url": "https://example.test/SBGR.csv",
            },
        ],
        "holiday_calendar": {
            "country": "BR",
            "license": "MIT",
            "package": "holidays",
            "source_type": "python_package",
            "url": "https://github.com/vacanza/holidays",
            "version": "0.111",
        },
        "schema_version": 1,
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    init_mat = materialize_initial_training_split(targets_df)
    train_keys = init_mat.train_df.select(FLIGHT_KEY_COLUMN)
    bridge_keys = init_mat.purged_df.select(FLIGHT_KEY_COLUMN)
    val_keys = targets_df.filter(
        (pl.col("dep_sched_utc") >= VALIDATION_START_UTC)
        & (pl.col("dep_sched_utc") < HOLDOUT_START_UTC)
    ).select(FLIGHT_KEY_COLUMN)

    train_df = train_keys.join(
        features_df, on=FLIGHT_KEY_COLUMN, how="inner", maintain_order="left"
    )
    bridge_df = bridge_keys.join(
        features_df, on=FLIGHT_KEY_COLUMN, how="inner", maintain_order="left"
    )
    val_df = val_keys.join(features_df, on=FLIGHT_KEY_COLUMN, how="inner", maintain_order="left")

    train_df.write_parquet(processed_dir / FEATURES_TRAIN_FILENAME)
    bridge_df.write_parquet(processed_dir / FEATURES_BRIDGE_FILENAME)
    val_df.write_parquet(processed_dir / FEATURES_VAL_2025_FILENAME)
    targets_df.write_parquet(processed_dir / TARGETS_DEV_FILENAME)

    matrix_manifest = {
        "bridge_matrix": {"content_sha256": compute_dataframe_content_hash(bridge_df)},
        "data_manifest_sha256": compute_sha256(manifest_path),
        "feature_registry_schema_hash": FEATURE_REGISTRY_V1.schema_hash,
        "feature_registry_version": FEATURE_REGISTRY_V1.version,
        "forbidden_columns_in_feature_matrices": 0,
        "holdout_rows_accessed": 0,
        "initial_train_arrival_leaks": 0,
        "targets_table": {"content_sha256": compute_dataframe_content_hash(targets_df)},
        "train_matrix": {"content_sha256": compute_dataframe_content_hash(train_df)},
        "val_2025_matrix": {"content_sha256": compute_dataframe_content_hash(val_df)},
    }
    (processed_dir / FEATURE_MATRIX_MANIFEST_FILENAME).write_text(
        json.dumps(matrix_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return processed_dir, manifest_path


@pytest.mark.leakage
def test_categorical_vocab_encoder_fold_scoping_and_json_round_trip() -> None:
    train_df = pl.DataFrame(
        {
            "airline_icao": ["GLO", "AZU", "GLO"],
            "dur_sched_min": [60.0, 90.0, 120.0],
        }
    )
    val_df = pl.DataFrame(
        {
            "airline_icao": ["AZU", "NEW_UNSEEN", None],
            "dur_sched_min": [75.0, 80.0, None],
        }
    )

    encoder = CategoricalVocabEncoder.fit(
        train_df,
        feature_columns=("airline_icao", "dur_sched_min"),
        categorical_columns=("airline_icao",),
    )
    assert encoder.vocabularies == {"airline_icao": {"AZU": 0, "GLO": 1}}

    # JSON round-trip preserves exact encodings.
    reloaded = CategoricalVocabEncoder.from_dict(json.loads(json.dumps(encoder.to_dict())))
    x_val_1 = encoder.transform(val_df)
    x_val_2 = reloaded.transform(val_df)
    assert np.array_equal(x_val_1, x_val_2, equal_nan=True)
    assert x_val_1[0, 0] == 0.0
    assert np.isnan(x_val_1[1, 0])  # unseen category maps strictly to NaN
    assert np.isnan(x_val_1[2, 0])  # null category maps strictly to NaN
    assert np.isnan(x_val_1[2, 1])  # null numeric maps strictly to NaN


@pytest.mark.leakage
def test_rolling_origin_harness_determinism_arrival_purge_mlflow_and_oof_calibration_ready(
    tmp_path: Path,
) -> None:
    features_df, targets_df = _build_synthetic_dev_matrices(
        seed=123,
        include_arrival_tail_at_fold_2=True,
    )
    processed_dir, manifest_path = _materialize_synthetic_processed_dir(
        tmp_path, features_df, targets_df
    )

    config_1 = RollingOriginConfig(
        target_column=TargetName.Y_SEV60,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        seed=20261226,
        num_threads=2,
        num_boost_round=15,
        experiment_name="leakage-test-harness",
        run_name="run-det-1",
        tracking_uri="sqlite:///mlflow_runs/mlflow.db",
        manifest_path=manifest_path,
        extra_tags={"run_purpose": "leakage_verification"},
    )
    config_2 = RollingOriginConfig(
        target_column=TargetName.Y_SEV60,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        seed=20261226,
        num_threads=2,
        num_boost_round=15,
        experiment_name="leakage-test-harness",
        run_name="run-det-2",
        tracking_uri="sqlite:///mlflow_runs/mlflow.db",
        manifest_path=manifest_path,
        extra_tags={"run_purpose": "leakage_verification"},
    )

    res_1 = run_rolling_origin_from_processed(processed_dir, config=config_1, repo_root=tmp_path)
    res_2 = run_rolling_origin_from_processed(processed_dir, config=config_2, repo_root=tmp_path)

    # 1. Fixed-seed bit-identical determinism across runs.
    assert np.array_equal(res_1.oof.raw_prob, res_2.oof.raw_prob)
    assert np.array_equal(res_1.oof.raw_score, res_2.oof.raw_score)
    assert res_1.pooled_metrics.roc_auc == res_2.pooled_metrics.roc_auc
    assert res_1.pooled_metrics.brier == res_2.pooled_metrics.brier
    assert res_1.pooled_metrics.ece_quantile_10 == res_2.pooled_metrics.ece_quantile_10

    # 2. All 12 folds ran, 0 holdout rows accessed, and +2,880-min tail at Fold 2 was purged!
    assert len(res_1.fold_records) == 12
    assert res_1.holdout_rows_accessed == 0
    fold_2 = res_1.fold_records[1]
    assert fold_2.fold_label == "2025-02"
    assert fold_2.purged_by_arrival_tail >= 1

    # 3. OOF DataFrame carries arr_act_utc, raw_score, prior_train_prevalence for M1-10 calibration.
    oof_df = res_1.oof.to_dataframe()
    assert {"arr_act_utc", "raw_score", "raw_prob", "prior_train_prevalence"}.issubset(
        set(oof_df.columns)
    )
    cal_purged = materialize_pre_holdout_purged_split(
        oof_df,
        window_start_utc=VALIDATION_START_UTC,
    )
    assert cal_purged.train_count > 0

    # 4. MLflow 3 SQLite logging persisted all 12 fold steps, lineage, and curves cleanly.
    assert res_1.mlflow_run is not None
    assert res_1.mlflow_run.run_id != res_2.mlflow_run.run_id  # type: ignore[union-attr]
    assert (tmp_path / "mlflow_runs" / "mlflow.db").is_file()
    assert "=== CPU LightGBM 2025 Rolling-Origin Validation Harness ===" in res_1.format_text()


@pytest.mark.leakage
def test_rolling_origin_supports_feature_subset_override_and_benchmark_target(
    tmp_path: Path,
) -> None:
    features_df, targets_df = _build_synthetic_dev_matrices(seed=7)
    subset = ("airline_icao", "origin_icao", "dur_sched_min", "dep_hour_brt")
    config = RollingOriginConfig(
        target_column=TargetName.Y_DEL15,
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        feature_columns=subset,
        seed=99,
        num_threads=1,
        num_boost_round=10,
        lgbm_params={"learning_rate": 0.1, "num_leaves": 7},
        tracking_uri=None,
    )
    result = run_rolling_origin_validation(
        features_df,
        targets_df,
        config=config,
        repo_root=tmp_path,
    )
    assert len(result.fold_records) == 12
    assert result.feature_lineage.feature_columns == subset
    assert result.config.target_column is TargetName.Y_DEL15


@pytest.mark.leakage
def test_adversarial_2026_holdout_row_forbidden_column_and_stale_manifest_fail_closed(
    tmp_path: Path,
) -> None:
    features_df, targets_df = _build_synthetic_dev_matrices(seed=11)

    # 1. Adversarial 2026 holdout row injected into targets_df -> SplitLeakageError!
    leaked_feat = features_df.head(1).with_columns(pl.lit("LEAK_2026_001").alias(FLIGHT_KEY_COLUMN))
    leaked_tgt = targets_df.head(1).with_columns(
        pl.lit("LEAK_2026_001").alias(FLIGHT_KEY_COLUMN),
        pl.lit(HOLDOUT_START_UTC, dtype=pl.Datetime("us", "UTC")).alias("dep_sched_utc"),
        pl.lit(
            HOLDOUT_START_UTC + timedelta(hours=2),
            dtype=pl.Datetime("us", "UTC"),
        ).alias("arr_act_utc"),
        pl.lit(SplitPartition.HOLDOUT.value).alias("split_partition"),
    )
    cfg = RollingOriginConfig(num_threads=1, num_boost_round=5, tracking_uri=None)
    with pytest.raises(SplitLeakageError, match="Holdout firewall violation"):
        run_rolling_origin_validation(
            pl.concat([features_df, leaked_feat], how="vertical"),
            pl.concat([targets_df, leaked_tgt], how="vertical"),
            config=cfg,
            repo_root=tmp_path,
        )

    # 2. Adversarial target/outcome column injected into features_df -> PostCutoffFeatureError!
    poisoned_features = features_df.with_columns(pl.lit(90).alias("arr_delay_min"))
    with pytest.raises(PostCutoffFeatureError):
        run_rolling_origin_validation(
            poisoned_features,
            targets_df,
            config=cfg,
            repo_root=tmp_path,
        )

    # 3. Stale feature_matrix_manifest.json (data_manifest_sha256 mismatch) -> ValueError!
    processed_dir, manifest_path = _materialize_synthetic_processed_dir(
        tmp_path, features_df, targets_df
    )
    matrix_manifest_path = processed_dir / FEATURE_MATRIX_MANIFEST_FILENAME
    raw_mm = json.loads(matrix_manifest_path.read_text(encoding="utf-8"))
    raw_mm["data_manifest_sha256"] = "0" * 64
    matrix_manifest_path.write_text(json.dumps(raw_mm), encoding="utf-8")

    cfg_stale = RollingOriginConfig(
        num_threads=1,
        num_boost_round=5,
        tracking_uri="sqlite:///stale_test/mlflow.db",
        manifest_path=manifest_path,
    )
    with pytest.raises(ValueError, match="Stale feature matrices"):
        run_rolling_origin_from_processed(processed_dir, config=cfg_stale, repo_root=tmp_path)


@pytest.mark.leakage
def test_rolling_origin_config_rejects_peeking_gpu_and_auto_threads() -> None:
    with pytest.raises(ValueError, match="num_threads"):
        RollingOriginConfig(num_threads=0)
    with pytest.raises(ValueError, match="forbidden"):
        RollingOriginConfig(lgbm_params={"early_stopping_rounds": 10})
    with pytest.raises(ValueError, match="CPU-only"):
        RollingOriginConfig(lgbm_params={"device_type": "gpu"})
    with pytest.raises(ValueError, match="deterministic=True"):
        RollingOriginConfig(lgbm_params={"deterministic": False})


@pytest.mark.leakage
def test_rolling_origin_cli_runs_end_to_end_offline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    features_df, targets_df = _build_synthetic_dev_matrices(seed=21)
    processed_dir, manifest_path = _materialize_synthetic_processed_dir(
        tmp_path, features_df, targets_df
    )

    rc = eval_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "rolling-origin",
            "--processed-dir",
            str(processed_dir),
            "--manifest",
            str(manifest_path),
            "--tracking-uri",
            "sqlite:///cli_mlflow/mlflow.db",
            "--experiment",
            "cli-smoke-exp",
            "--num-boost-round",
            "8",
            "--num-threads",
            "1",
            "--tag",
            "run_purpose=cli_smoke",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["holdout_rows_accessed"] == 0
    assert len(payload["folds"]) == 12
    assert payload["mlflow_run"]["experiment_name"] == "cli-smoke-exp"
    assert (tmp_path / "cli_mlflow" / "mlflow.db").is_file()
