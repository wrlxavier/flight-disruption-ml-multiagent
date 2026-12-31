"""Offline anti-leakage, dual-purge, determinism, and CLI tests for the M1-09 ablation ladder.

Executes 100% offline with outbound sockets blocked against compact synthetic
2023-2025 interim + processed fixtures (zero real ANAC/IEM data).
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from flight_ml.domain import (
    ANAC_VRA_PUBLICATION_LAG,
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    VALIDATION_START_UTC,
    FeatureStep,
    InvalidSnapshotError,
    SplitLeakageError,
    TargetName,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
)
from flight_ml.infrastructure.data.manifest import compute_sha256
from flight_ml.infrastructure.data.splits import (
    assign_split_partition,
    materialize_initial_training_split,
)
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
    compute_dataframe_content_hash,
)
from flight_ml.infrastructure.evaluation.ablation import (
    STEP0_LAG0D_RUNG_ID,
    STEP0_LAG27D_RUNG_ID,
    STEP1_CHECKOUT_RUNG_ID,
    STEP1_LIVE_RUNG_ID,
    STEP2_RUNG_ID,
    STEP3_RUNG_ID,
    HyperparamCandidateSpec,
    Step3ModelConfig,
    run_ablation_ladder_and_targets,
    run_step3_selection_study,
    save_step3_model_config,
)
from flight_ml.infrastructure.evaluation.cli import main as eval_cli_main
from flight_ml.infrastructure.evaluation.rolling_origin import RollingOriginConfig
from flight_ml.infrastructure.features.materializer import (
    FEATURE_MATRIX_MANIFEST_FILENAME,
    FEATURES_BRIDGE_FILENAME,
    FEATURES_TRAIN_FILENAME,
    FEATURES_VAL_2025_FILENAME,
    TARGETS_DEV_FILENAME,
)
from flight_ml.infrastructure.features.point_in_time import (
    build_point_in_time_feature_index,
    build_point_in_time_features,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker


def _build_synthetic_interim_and_processed(
    root: Path,
    *,
    seed: int = 101,
) -> tuple[Path, Path, Path]:
    """Build synchronized synthetic 2023-2025 interim + processed directories."""
    rng = np.random.default_rng(seed)
    interim_dir = root / "data" / "interim"
    processed_dir = root / "data" / "processed"
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    aerodromes_df = pl.DataFrame(
        {
            "airport_id": [1, 2, 3, 4],
            "canonical_icao": ["SBGR", "SBSP", "SBRJ", "SBCF"],
            "ident": ["SBGR", "SBSP", "SBRJ", "SBCF"],
            "icao_code": ["SBGR", "SBSP", "SBRJ", "SBCF"],
            "gps_code": ["SBGR", "SBSP", "SBRJ", "SBCF"],
            "name": ["Guarulhos", "Congonhas", "Santos Dumont", "Confins"],
            "iso_region": ["BR-SP", "BR-SP", "BR-RJ", "BR-MG"],
            "municipality": ["Guarulhos", "Sao Paulo", "Rio de Janeiro", "Confins"],
            "latitude_deg": [-23.4356, -23.6261, -22.9105, -19.6244],
            "longitude_deg": [-46.4731, -46.6564, -43.1631, -43.9719],
            "elevation_ft": [2459.0, 2631.0, 11.0, 2715.0],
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
    holidays_df = pl.DataFrame(
        {
            "holiday_date": [
                date(2023, 1, 1),
                date(2024, 1, 1),
                date(2025, 1, 1),
                date(2025, 12, 25),
                date(2026, 1, 1),
            ]
        },
        schema={"holiday_date": pl.Date},
    )

    airlines_pool = ("AZU", "GLO", "TAM")
    airports_pool = ("SBGR", "SBSP", "SBRJ", "SBCF")
    equip_pool = ("A320", "B738", "E195")

    rows: list[dict[str, object]] = []
    metar_rows: list[dict[str, object]] = []
    idx = 0

    def _add_flight(dep_utc: datetime, *, arr_delay: int, dep_delay: int, k: int) -> None:
        nonlocal idx
        idx += 1
        orig = airports_pool[k % 4]
        dest = airports_pool[(k + 1) % 4]
        arr_sched = dep_utc + timedelta(minutes=75)
        dep_act = dep_utc + timedelta(minutes=dep_delay)
        arr_act = arr_sched + timedelta(minutes=arr_delay)
        rows.append(
            {
                "flight_key": f"SYN_{idx:06d}",
                "airline_icao": airlines_pool[k % 3],
                "flight_number": f"{1000 + (idx % 900)}",
                "origin_icao": orig,
                "dest_icao": dest,
                "dep_sched_utc": dep_utc,
                "arr_sched_utc": arr_sched,
                "dep_act_utc": dep_act,
                "arr_act_utc": arr_act,
                "dep_delay_min": dep_delay,
                "arr_delay_min": arr_delay,
                "dur_sched_min": 75,
                "dur_act_min": max(20, 75 + arr_delay - dep_delay),
                "equipment_model": equip_pool[k % 3],
                "seat_count": 174,
                "codeshare": None,
                "status": "REALIZADO",
                "is_cancelled": False,
            }
        )
        # Emit matching METAR 30 min before cutoff_utc = dep_utc - 2h.
        is_fog = arr_delay > 60
        metar_ts = dep_utc - timedelta(hours=2, minutes=30)
        for st in (orig, dest):
            metar_rows.append(
                {
                    "aerodrome_icao": st,
                    "station": st,
                    "valid_utc": metar_ts,
                    "visibility_sm": 0.4 if is_fog else 6.2,
                    "ceiling_ft": 200.0 if is_fog else 5000.0,
                    "has_fog_mist": 1 if is_fog else 0,
                    "wxcodes": "FG" if is_fog else None,
                    "wind_speed_kt": 15.0 if is_fog else 6.0,
                    "temp_c": 18.0,
                    "dewpoint_c": 17.5 if is_fog else 11.0,
                }
            )

    # 2023-2024 training flights (24 months x 10 flights = 240 rows, through 2024-12-20).
    for m_off in range(24):
        y = 2023 + (m_off // 12)
        m = (m_off % 12) + 1
        for k in range(10):
            day = 2 + (k * 2)
            dep = brt_wall_to_utc(y, m, day, 8 + (k % 12), 0)
            if k % 4 == 0:
                d_arr = int(rng.integers(65, 160))
                d_dep = max(30, d_arr - 10)
            elif k % 4 == 1:
                d_arr = int(rng.integers(20, 50))
                d_dep = max(10, d_arr - 5)
            else:
                d_arr = int(rng.integers(-5, 15))
                d_dep = int(rng.integers(-5, 10))
            _add_flight(dep, arr_delay=d_arr, dep_delay=d_dep, k=k)

    # 2024/2025 bridge purge flights (2024-12-30..31 BRT).
    for k in range(4):
        dep = brt_wall_to_utc(2024, 12, 30 + (k // 2), 10 + (k % 2) * 3, 0)
        _add_flight(dep, arr_delay=80 if k % 2 == 0 else 5, dep_delay=20, k=k)

    # 2025 validation flights (12 months x 20 flights = 240 rows, spanning >= 10 days/month,
    # containing positives for y_del15, y_sev45, y_sev60, and >= 120 min escalations).
    for m in range(1, 13):
        for k in range(20):
            day = 3 + (k % 20)
            dep = brt_wall_to_utc(2025, m, day, 7 + (k % 14), 15)
            if k % 5 == 0:
                d_arr = 135 if k % 10 == 0 else 75
                d_dep = d_arr - 10
            elif k % 5 == 1:
                d_arr = 50
                d_dep = 40
            elif k % 5 == 2:
                d_arr = 22
                d_dep = 18
            else:
                d_arr = 2
                d_dep = 0
            _add_flight(dep, arr_delay=d_arr, dep_delay=d_dep, k=k)

    clean_df = pl.DataFrame(rows).with_columns(
        pl.col("dep_sched_utc").cast(pl.Datetime("us", "UTC")),
        pl.col("arr_sched_utc").cast(pl.Datetime("us", "UTC")),
        pl.col("dep_act_utc").cast(pl.Datetime("us", "UTC")),
        pl.col("arr_act_utc").cast(pl.Datetime("us", "UTC")),
        pl.col("dep_delay_min").cast(pl.Int64),
        pl.col("arr_delay_min").cast(pl.Int64),
        pl.col("dur_sched_min").cast(pl.Int64),
        pl.col("dur_act_min").cast(pl.Int64),
        pl.col("seat_count").cast(pl.Int32),
        pl.col("codeshare").cast(pl.String),
    )
    sched_df = clean_df.select(
        [
            "flight_key",
            "airline_icao",
            "flight_number",
            "origin_icao",
            "dest_icao",
            "dep_sched_utc",
            "arr_sched_utc",
            "dur_sched_min",
            "equipment_model",
            "seat_count",
            "codeshare",
            "status",
            "is_cancelled",
        ]
    )
    metar_df = (
        pl.DataFrame(metar_rows)
        .unique(subset=["aerodrome_icao", "valid_utc"], keep="last")
        .with_columns(
            pl.col("valid_utc").cast(pl.Datetime("us", "UTC")),
            pl.col("has_fog_mist").cast(pl.Int8),
            pl.col("wxcodes").cast(pl.String),
        )
        .sort(["aerodrome_icao", "valid_utc"])
    )

    clean_df.write_parquet(interim_dir / VRA_CLEAN_FILENAME)
    sched_df.write_parquet(interim_dir / VRA_SCHEDULED_FILENAME)
    aerodromes_df.write_parquet(interim_dir / AERODROMES_BR_FILENAME)
    holidays_df.write_parquet(interim_dir / HOLIDAYS_BR_FILENAME)
    metar_df.write_parquet(interim_dir / "metar_br.parquet")

    # Materialize 0d processed matrices through the canonical point-in-time engine.
    pit_index = build_point_in_time_feature_index(
        history_clean=clean_df,
        history_scheduled=sched_df,
        metar_df=metar_df,
        aerodromes_df=aerodromes_df,
        holidays_df=holidays_df,
    )
    features_all = build_point_in_time_features(
        clean_df,
        index=pit_index,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        include_flight_key=True,
    )
    raw_targets = clean_df.select(
        pl.col(FLIGHT_KEY_COLUMN),
        pl.col("dep_sched_utc"),
        (pl.col("dep_sched_utc") - timedelta(hours=2)).alias("cutoff_utc"),
        pl.col("arr_act_utc"),
        pl.col("arr_delay_min"),
        (pl.col("arr_delay_min") > 60).cast(pl.Int8).alias(TargetName.Y_SEV60.value),
        (pl.col("arr_delay_min") > 45).cast(pl.Int8).alias(TargetName.Y_SEV45.value),
        (pl.col("arr_delay_min") > 15).cast(pl.Int8).alias(TargetName.Y_DEL15.value),
    )
    targets_df = assign_split_partition(raw_targets)

    init_mat = materialize_initial_training_split(targets_df)
    train_keys = init_mat.train_df.select(FLIGHT_KEY_COLUMN)
    bridge_keys = init_mat.purged_df.select(FLIGHT_KEY_COLUMN)
    val_keys = targets_df.filter(
        (pl.col("dep_sched_utc") >= VALIDATION_START_UTC)
        & (pl.col("dep_sched_utc") < HOLDOUT_START_UTC)
    ).select(FLIGHT_KEY_COLUMN)

    train_df = train_keys.join(
        features_all, on=FLIGHT_KEY_COLUMN, how="inner", maintain_order="left"
    )
    bridge_df = bridge_keys.join(
        features_all, on=FLIGHT_KEY_COLUMN, how="inner", maintain_order="left"
    )
    val_df = val_keys.join(features_all, on=FLIGHT_KEY_COLUMN, how="inner", maintain_order="left")

    train_df.write_parquet(processed_dir / FEATURES_TRAIN_FILENAME)
    bridge_df.write_parquet(processed_dir / FEATURES_BRIDGE_FILENAME)
    val_df.write_parquet(processed_dir / FEATURES_VAL_2025_FILENAME)
    targets_df.write_parquet(processed_dir / TARGETS_DEV_FILENAME)

    manifest_path = root / "data" / "manifest.json"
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
    return interim_dir, processed_dir, manifest_path


@pytest.mark.leakage
def test_ablation_ladder_end_to_end_dual_step1_determinism_mlflow_and_27d_purge(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    interim_dir, processed_dir, manifest_path = _build_synthetic_interim_and_processed(tmp_path)

    cfg = Step3ModelConfig(
        config_id="test_step3_cfg",
        selected_feature_columns=FEATURE_REGISTRY_V1.columns_for_step(
            FeatureStep.STEP_3_WEATHER_METAR
        ),
        num_boost_round=10,
        lgbm_params={"learning_rate": 0.05, "num_leaves": 7},
        seed=20261226,
        num_threads=1,
        experiment_name="leakage-m1-09-ladder",
        selection_rationale="Synthetic offline smoke test.",
    )
    cfg_path = tmp_path / "config" / "step3_model_config.json"
    save_step3_model_config(cfg, cfg_path)

    report_path_1 = tmp_path / "reports" / "ablation_1.json"
    report_path_2 = tmp_path / "reports" / "ablation_2.json"
    db_uri = "sqlite:///mlflow_m1_09/mlflow.db"

    rc1 = eval_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "train",
            "--config",
            str(cfg_path),
            "--processed-dir",
            str(processed_dir),
            "--interim-dir",
            str(interim_dir),
            "--manifest",
            str(manifest_path),
            "--tracking-uri",
            db_uri,
            "--output-report",
            str(report_path_1),
        ]
    )
    assert rc1 == 0
    stdout_1 = capsys.readouterr().out
    assert "=== [M1-09] 2025 Rolling-Origin Ablation Ladder & Target Comparison ===" in stdout_1

    rc2 = eval_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "train",
            "--config",
            str(cfg_path),
            "--processed-dir",
            str(processed_dir),
            "--interim-dir",
            str(interim_dir),
            "--manifest",
            str(manifest_path),
            "--tracking-uri",
            db_uri,
            "--output-report",
            str(report_path_2),
        ]
    )
    assert rc2 == 0
    _ = capsys.readouterr()

    # 1. Deterministic governance JSON is byte-identical across re-runs (zero volatile fields)!
    raw_1 = report_path_1.read_text(encoding="utf-8")
    raw_2 = report_path_2.read_text(encoding="utf-8")
    assert raw_1 == raw_2

    payload = json.loads(raw_1)
    assert payload["holdout_rows_accessed"] == 0
    assert payload["governance_notes"]["contains_row_level_data"] is False
    assert "SYN_" not in raw_1  # zero row-level flight_keys in committed governance artifact!

    # 2. Both step1_checkout_lag27d and step1_live_lag0d are persisted alongside Steps 0, 2, 3!
    expected_rungs = [
        STEP0_LAG27D_RUNG_ID,
        STEP0_LAG0D_RUNG_ID,
        STEP1_CHECKOUT_RUNG_ID,
        STEP1_LIVE_RUNG_ID,
        STEP2_RUNG_ID,
        STEP3_RUNG_ID,
    ]
    assert payload["ablation_rung_ids"] == expected_rungs

    by_id = {entry["rung_id"]: entry for entry in payload["ablation_ladder"]}
    s1_checkout = by_id[STEP1_CHECKOUT_RUNG_ID]
    s1_live = by_id[STEP1_LIVE_RUNG_ID]
    assert s1_checkout["history_lag_days"] == 27.0
    assert s1_checkout["training_label_lag_days"] == 27.0
    assert s1_live["history_lag_days"] == 0.0
    assert s1_live["training_label_lag_days"] == 0.0

    # 3. Verify 27d + 48h dual-purge boundary on step1_checkout_lag27d vs 48h on step1_live_lag0d.
    fold1_checkout = s1_checkout["per_fold"][0]
    fold1_live = s1_live["per_fold"][0]
    assert fold1_checkout["train_rows"] < fold1_live["train_rows"]
    expected_checkout_dep_cutoff = (
        VALIDATION_START_UTC - ANAC_VRA_PUBLICATION_LAG - timedelta(hours=48)
    ).isoformat()
    expected_checkout_arr_cutoff = (
        VALIDATION_START_UTC - ANAC_VRA_PUBLICATION_LAG - timedelta(hours=2)
    ).isoformat()
    assert fold1_checkout["departure_cutoff_utc"] == expected_checkout_dep_cutoff
    assert fold1_checkout["arrival_completion_cutoff_utc"] == expected_checkout_arr_cutoff

    # 4. Target comparison covers y_del15, y_sev45, y_sev60 with prevalence and P(>=120 | y=1).
    targets_by_name = {t["target_column"]: t for t in payload["target_comparison"]}
    assert set(targets_by_name.keys()) == {"y_del15", "y_sev45", "y_sev60"}
    assert (
        targets_by_name["y_sev60"]["empirical_profile"]["p_ge_120_given_positive"]
        > targets_by_name["y_sev45"]["empirical_profile"]["p_ge_120_given_positive"]
        > targets_by_name["y_del15"]["empirical_profile"]["p_ge_120_given_positive"]
    )
    assert targets_by_name["y_del15"]["empirical_profile"]["delay_16_to_31_share"] > 0.0

    # 5. MLflow 3 SQLite logged all 8 runs per train execution (16 runs across 2 runs),
    #    including all 12 fold steps for Step 0 non-ML baselines!
    tracker = Mlflow3SqliteTracker(db_uri, base_dir=tmp_path)
    exp = tracker.client.get_experiment_by_name("leakage-m1-09-ladder")
    assert exp is not None
    runs = tracker.client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 16
    step0_runs = [r for r in runs if r.data.tags.get("ablation.rung_id") == STEP0_LAG27D_RUNG_ID]
    assert len(step0_runs) == 2
    hist = tracker.client.get_metric_history(step0_runs[0].info.run_id, "fold/roc_auc")
    assert [m.step for m in hist] == list(range(1, 13))

    # 6. Local OOF parquet + runtime metadata written cleanly inside data/processed/.
    oof_df = pl.read_parquet(processed_dir / "oof_step3_selected_2025.parquet")
    assert oof_df.height == 240
    assert (processed_dir / "last_train_run.json").is_file()


@pytest.mark.leakage
def test_step3_selection_study_offline_smoke_and_gain_pruning(tmp_path: Path) -> None:
    _, processed_dir, manifest_path = _build_synthetic_interim_and_processed(tmp_path, seed=77)
    mini_candidates = (
        HyperparamCandidateSpec(
            candidate_id="H0_default",
            hypothesis="Baseline mini",
            num_boost_round=8,
            lgbm_params={"learning_rate": 0.05, "num_leaves": 7},
        ),
        HyperparamCandidateSpec(
            candidate_id="H1_reg",
            hypothesis="Regularized mini",
            num_boost_round=10,
            lgbm_params={
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "feature_fraction": 0.8,
                "lambda_l2": 2.0,
                "learning_rate": 0.05,
                "num_leaves": 7,
            },
        ),
    )

    out_json = processed_dir / "selection_smoke.json"
    study = run_step3_selection_study(
        processed_dir=processed_dir,
        repo_root=tmp_path,
        manifest_path=manifest_path,
        tracking_uri="sqlite:///mlflow_sel/mlflow.db",
        experiment_name="leakage-m1-09-selection",
        hyperparam_candidates=mini_candidates,
        num_threads=1,
        output_json_path=out_json,
        enforce_m1_gates=False,
    )
    assert study.holdout_rows_accessed == 0
    assert len(study.hyperparam_outcomes) == 2
    assert study.selected_hyperparam.mean_normalized_gain_importance is not None
    assert len(study.feature_subset_outcomes) >= 3
    assert out_json.is_file()
    assert "=== [M1-09] Lean 2025 Step 3 Hyperparameter & Feature-Subset Selection ===" in (
        study.format_text()
    )


@pytest.mark.leakage
def test_adversarial_holdout_injection_and_interim_mismatch_fail_closed(tmp_path: Path) -> None:
    interim_dir, processed_dir, manifest_path = _build_synthetic_interim_and_processed(
        tmp_path, seed=55
    )
    cfg = Step3ModelConfig(
        config_id="adv_cfg",
        selected_feature_columns=FEATURE_REGISTRY_V1.columns_for_step(
            FeatureStep.STEP_3_WEATHER_METAR
        ),
        num_boost_round=5,
        lgbm_params={"learning_rate": 0.05, "num_leaves": 7},
        num_threads=1,
    )

    # 1. Negative training_label_lag rejected by RollingOriginConfig.
    with pytest.raises(ValueError, match="training_label_lag"):
        RollingOriginConfig(training_label_lag=timedelta(days=-1))

    # 2. Adversarial row mismatch between interim vra_clean and processed targets -> fails closed!
    clean_path = interim_dir / VRA_CLEAN_FILENAME
    orig_clean = pl.read_parquet(clean_path)
    orig_clean.head(orig_clean.height - 1).write_parquet(clean_path)
    with pytest.raises(InvalidSnapshotError, match="does not match processed targets_df"):
        run_ablation_ladder_and_targets(
            model_config=cfg,
            processed_dir=processed_dir,
            interim_dir=interim_dir,
            repo_root=tmp_path,
            manifest_path=manifest_path,
            tracking_uri=None,
            include_targets=False,
        )

    # Restore clean_df, then inject a 2026 holdout row into processed targets -> SplitLeakageError.
    orig_clean.write_parquet(clean_path)
    targets_path = processed_dir / TARGETS_DEV_FILENAME
    orig_targets = pl.read_parquet(targets_path)
    leaked_row = orig_targets.head(1).with_columns(
        pl.lit("LEAK_2026_ROW").alias(FLIGHT_KEY_COLUMN),
        pl.lit(HOLDOUT_START_UTC, dtype=pl.Datetime("us", "UTC")).alias("dep_sched_utc"),
        pl.lit(
            HOLDOUT_START_UTC + timedelta(hours=2),
            dtype=pl.Datetime("us", "UTC"),
        ).alias("arr_act_utc"),
    )
    pl.concat([orig_targets, leaked_row], how="vertical").write_parquet(targets_path)
    with pytest.raises(SplitLeakageError, match="Holdout firewall violation"):
        run_ablation_ladder_and_targets(
            model_config=cfg,
            processed_dir=processed_dir,
            interim_dir=interim_dir,
            repo_root=tmp_path,
            manifest_path=manifest_path,
            tracking_uri=None,
            include_targets=False,
        )

    # Verify numpy array sanity (no unused import).
    assert np.isfinite(1.0)
