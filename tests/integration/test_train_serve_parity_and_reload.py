"""End-to-end integration tests for M2-02 train/serve parity, MLflow 3 reload, and latency.

Verifies against a real local MLflow 3 SQLite backend and synthetic 2023-2026
interim Parquet workspace (zero real ANAC/IEM rows):
1. Train/serve feature AND score parity within ``<= 1e-9`` across sampled 2026
   flights (METAR present, METAR missing, active 2026 network cascade) for all
   three calibrator methods (``platt``, ``identity``, ``isotonic``), comparing:
   - Offline: ``build_point_in_time_features(..., _execution_path="batch")`` +
     vectorized Polars/NumPy encoding + booster/calibrator (and ``mlflow.pyfunc``)
   - Serving: ``PolarsScheduleRepositoryAdapter`` -> ``PolarsContextSnapshotAdapter``
     -> ``MlflowChampionAdapter`` (``models:/<name>@champion``) -> ``PredictTactical``.
2. Atomic MLflow 3 ``@champion`` hot-reload (v1 -> v2), rollback (v2 -> v1),
   and failed reload (deleted alias and corrupted v2 artifact on disk) keeping
   v1 active while logging the failure.
3. Single-flight serving P95 latency (schedule lookup + snapshot + TreeSHAP
   inference on 1 CPU thread) strictly below the ``25 ms`` SLO.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from tests.unit.test_holdout_evaluation import (
    _build_synthetic_champion_bundle,
    _build_synthetic_interim_dataset,
    _register_and_promote_synthetic_champion,
)

from flight_ml.application import PredictTactical, PredictTacticalRequest
from flight_ml.domain import (
    CANCELLATION_RESOLUTION_BUFFER,
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_END_UTC,
    LIVE_FEED_LAG,
    METAR_ASOF_TOLERANCE,
    FeatureStep,
    TripCriticality,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
    METAR_BR_FILENAME,
)
from flight_ml.infrastructure.data.holdout_entrypoints import (
    load_holdout_for_final_evaluation,
)
from flight_ml.infrastructure.data.splits import load_development_splits
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
)
from flight_ml.infrastructure.evaluation.holdout_evaluation import (
    encode_polars_features_for_bundle,
)
from flight_ml.infrastructure.features.point_in_time import (
    build_point_in_time_feature_index,
    build_point_in_time_features,
)
from flight_ml.infrastructure.ml.champion_bundle import (
    BOOSTER_ARTIFACT_FILENAME,
    AtomicChampionBundle,
    AtomicChampionMetadata,
    ServingScoreCalibrator,
)
from flight_ml.infrastructure.ml.threshold_policy import (
    DEFAULT_DECISION_THRESHOLDS_REL_PATH,
    load_versioned_threshold_policy,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker
from flight_ml.infrastructure.mlops.model_registry import (
    CHAMPION_ALIAS,
    load_atomic_bundle_by_alias,
    rollback_champion,
)
from flight_ml.infrastructure.serving import (
    MlflowChampionAdapter,
    PolarsContextSnapshotAdapter,
    PolarsScheduleRepositoryAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_POLICY_PATH = REPO_ROOT / DEFAULT_DECISION_THRESHOLDS_REL_PATH
PARITY_TOLERANCE: float = 1e-9


def _bundle_with_calibrator(
    base_bundle: AtomicChampionBundle,
    calibrator: ServingScoreCalibrator,
) -> AtomicChampionBundle:
    meta_dict = base_bundle.metadata.to_dict()
    meta_dict["calibrator_method"] = calibrator.method
    return AtomicChampionBundle(
        booster=base_bundle.booster,
        encoder=base_bundle.encoder,
        calibrator=calibrator,
        metadata=AtomicChampionMetadata.from_dict(meta_dict),
        feature_list_artifact=base_bundle.feature_list_artifact,
        data_manifest_artifact=base_bundle.data_manifest_artifact,
    )


@pytest.mark.integration
@pytest.mark.parametrize("calibrator_method", ["platt", "identity", "isotonic"])
def test_train_serve_feature_and_score_parity_within_1e_9(
    tmp_path: Path,
    calibrator_method: str,
) -> None:
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = tmp_path / "mlartifacts"
    model_name = f"flight-disruption-t2h-parity-{calibrator_method}"
    tracker = Mlflow3SqliteTracker(tracking_uri, base_dir=tmp_path, artifact_root=artifact_root)

    base_bundle = _build_synthetic_champion_bundle(seed=42, platt_b=-0.12)
    if calibrator_method == "platt":
        cal = ServingScoreCalibrator(method="platt", platt_a=-1.15, platt_b=-0.12)
    elif calibrator_method == "identity":
        cal = ServingScoreCalibrator(method="identity")
    else:
        cal = ServingScoreCalibrator(
            method="isotonic",
            isotonic_x_thresholds=(-4.0, -1.5, -0.5, 0.0, 0.5, 1.5, 4.0),
            isotonic_y_thresholds=(0.01, 0.04, 0.12, 0.25, 0.45, 0.72, 0.95),
            isotonic_x_min=-4.0,
            isotonic_x_max=4.0,
        )
    bundle = _bundle_with_calibrator(base_bundle, cal)
    registered_version = _register_and_promote_synthetic_champion(
        tracker,
        model_name=model_name,
        bundle=bundle,
        run_name=f"parity_{calibrator_method}",
    )

    # ------------------------------------------------------------------
    # 1. Offline batch pipeline (exact M1-07 / M1-14 offline evaluation path)
    # ------------------------------------------------------------------
    dev_splits = load_development_splits(interim_dir / VRA_CLEAN_FILENAME)
    dev_clean = dev_splits.development_df
    dev_sched = (
        pl.scan_parquet(interim_dir / VRA_SCHEDULED_FILENAME)
        .filter(pl.col("dep_sched_utc") < pl.lit(brt_wall_to_utc(2026, 1, 1)))
        .collect()
    )
    holdout_clean = load_holdout_for_final_evaluation(
        interim_dir / VRA_CLEAN_FILENAME,
        confirm_final_evaluation=True,
    )
    holdout_sched = load_holdout_for_final_evaluation(
        interim_dir / VRA_SCHEDULED_FILENAME,
        confirm_final_evaluation=True,
    )
    metar_in_window = (
        pl.scan_parquet(interim_dir / METAR_BR_FILENAME)
        .filter(pl.col("valid_utc") < pl.lit(HOLDOUT_END_UTC, dtype=pl.Datetime("us", "UTC")))
        .collect()
    )
    aero_df = pl.read_parquet(interim_dir / AERODROMES_BR_FILENAME)
    hol_df = pl.read_parquet(interim_dir / HOLIDAYS_BR_FILENAME)

    offline_index = build_point_in_time_feature_index(
        history_clean=pl.concat([dev_clean, holdout_clean], how="vertical_relaxed"),
        history_scheduled=pl.concat([dev_sched, holdout_sched], how="vertical_relaxed"),
        metar_df=metar_in_window,
        aerodromes_df=aero_df,
        holidays_df=hol_df,
    )

    # Sample diverse 2026 flights: METAR present, METAR missing (SBVC), crisis days & regular days.
    sorted_holdout = holdout_clean.sort(["dep_sched_utc", FLIGHT_KEY_COLUMN])
    sbvc_sample = sorted_holdout.filter(pl.col("origin_icao") == "SBVC").head(5)
    general_sample = sorted_holdout.filter(pl.col("origin_icao") != "SBVC").gather_every(5).head(20)
    sampled_clean = (
        pl.concat([sbvc_sample, general_sample], how="vertical")
        .unique(subset=[FLIGHT_KEY_COLUMN], keep="first")
        .sort(["dep_sched_utc", FLIGHT_KEY_COLUMN])
    )
    assert sampled_clean.height >= 15
    assert "SBVC" in set(sampled_clean["origin_icao"].to_list())

    offline_features = build_point_in_time_features(
        sampled_clean,
        index=offline_index,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        history_lag=LIVE_FEED_LAG,
        min_cancel_buffer=CANCELLATION_RESOLUTION_BUFFER,
        metar_tolerance=METAR_ASOF_TOLERANCE,
        include_flight_key=True,
        _execution_path="batch",
    )
    x_offline = encode_polars_features_for_bundle(offline_features, bundle.encoder)
    offline_raw_scores = bundle.predict_raw_scores_from_encoded(x_offline, num_threads=1)
    offline_cal_probs = bundle.calibrator.predict_proba(offline_raw_scores)

    # Cross-check offline batch against MLflow pyfunc models:/<name>@champion.
    with tracker.scoped_mlflow_uris() as mlflow_mod:
        pyfunc_model = mlflow_mod.pyfunc.load_model(f"models:/{model_name}@{CHAMPION_ALIAS}")
        pyfunc_probs = np.asarray(
            pyfunc_model.predict(offline_features.drop(FLIGHT_KEY_COLUMN)),
            dtype=np.float64,
        )
    assert float(np.max(np.abs(pyfunc_probs - offline_cal_probs))) <= PARITY_TOLERANCE

    # ------------------------------------------------------------------
    # 2. Online serving path (M2-02 adapters + M2-01 PredictTactical use case)
    # ------------------------------------------------------------------
    sched_adapter = PolarsScheduleRepositoryAdapter.from_replay_interim_dir(interim_dir)
    snap_adapter = PolarsContextSnapshotAdapter.from_replay_interim_dir(interim_dir)
    champ_adapter = MlflowChampionAdapter.from_tracking_uri(
        tracking_uri,
        model_name=model_name,
        alias=CHAMPION_ALIAS,
        base_dir=tmp_path,
        artifact_root=artifact_root,
        num_threads=1,
        top_k=3,
        load_on_init=True,
    )
    active = champ_adapter.get_active_champion()
    assert active is not None
    assert active.version == registered_version
    assert active.model_uri == f"models:/{model_name}@{CHAMPION_ALIAS}"

    policy = load_versioned_threshold_policy(REAL_POLICY_PATH)
    use_case = PredictTactical(
        schedule_repo=sched_adapter,
        snapshot_port=snap_adapter,
        predictor=champ_adapter,
        model_registry=champ_adapter,
        threshold_policy=policy,
        enforce_holdout_firewall=True,
    )

    feature_cols = FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    max_feature_abs_diff = 0.0
    max_raw_abs_diff = 0.0
    max_prob_abs_diff = 0.0

    offline_rows = offline_features.to_dicts()
    for idx, offline_row in enumerate(offline_rows):
        fk = str(offline_row[FLIGHT_KEY_COLUMN])
        flight = sched_adapter.find_by_flight_key(
            PredictTacticalRequest(
                fk,
                TripCriticality.NON_POSTPONABLE_COMMITMENT,
            ).resolved_flight_key()
        )[0]
        snapshot = snap_adapter.get_snapshot(flight)

        # Feature-by-feature parity across all 77 causal features!
        for col in feature_cols:
            off_val = offline_row[col]
            srv_val = snapshot.features[col]
            if off_val is None:
                assert srv_val is None, f"Null drift on {fk}.{col}: offline=None serving={srv_val}"
            elif isinstance(off_val, float):
                assert isinstance(srv_val, (int, float))
                diff = abs(float(srv_val) - off_val)
                max_feature_abs_diff = max(max_feature_abs_diff, diff)
                assert diff <= PARITY_TOLERANCE, (
                    f"Feature drift on {fk}.{col}: offline={off_val!r} serving={srv_val!r} "
                    f"(diff={diff:.3e})"
                )
            else:
                assert srv_val == off_val, (
                    f"Exact feature mismatch on {fk}.{col}: offline={off_val!r} serving={srv_val!r}"
                )

        # End-to-end PredictTactical score, version, and driver parity!
        prediction = use_case.execute(
            PredictTacticalRequest(
                flight_key=fk,
                criticality=TripCriticality.NON_POSTPONABLE_COMMITMENT,
            )
        )
        assert prediction.model_version == registered_version
        assert len(prediction.top_drivers) == 3
        assert prediction.raw_score is not None

        raw_diff = abs(prediction.raw_score - float(offline_raw_scores[idx]))
        prob_diff = abs(prediction.calibrated_probability - float(offline_cal_probs[idx]))
        max_raw_abs_diff = max(max_raw_abs_diff, raw_diff)
        max_prob_abs_diff = max(max_prob_abs_diff, prob_diff)

        assert raw_diff <= PARITY_TOLERANCE, (
            f"Raw score drift on {fk}: serving={prediction.raw_score!r} "
            f"offline={offline_raw_scores[idx]!r} (diff={raw_diff:.3e})"
        )
        assert prob_diff <= PARITY_TOLERANCE, (
            f"Calibrated probability drift on {fk}: "
            f"serving={prediction.calibrated_probability!r} "
            f"offline={offline_cal_probs[idx]!r} (diff={prob_diff:.3e})"
        )
        assert math.isclose(
            prediction.calibrated_probability,
            float(pyfunc_probs[idx]),
            abs_tol=PARITY_TOLERANCE,
        )

    assert max_feature_abs_diff <= PARITY_TOLERANCE
    assert max_raw_abs_diff <= PARITY_TOLERANCE
    assert max_prob_abs_diff <= PARITY_TOLERANCE


@pytest.mark.integration
def test_mlflow3_atomic_reload_rollback_failed_reload_and_serving_latency_slo(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = tmp_path / "mlartifacts"
    model_name = "flight-disruption-t2h-reload-int"
    tracker = Mlflow3SqliteTracker(tracking_uri, base_dir=tmp_path, artifact_root=artifact_root)

    # 1. Register & promote v1 and verify atomic adapter load.
    bundle_v1 = _build_synthetic_champion_bundle(seed=101, platt_b=-0.15)
    v1 = _register_and_promote_synthetic_champion(
        tracker,
        model_name=model_name,
        bundle=bundle_v1,
        run_name="reload_v1",
    )
    assert v1 == "1"

    sched_adapter = PolarsScheduleRepositoryAdapter.from_replay_interim_dir(interim_dir)
    snap_adapter = PolarsContextSnapshotAdapter.from_replay_interim_dir(interim_dir)
    champ_adapter = MlflowChampionAdapter.from_tracking_uri(
        tracking_uri,
        model_name=model_name,
        alias=CHAMPION_ALIAS,
        base_dir=tmp_path,
        artifact_root=artifact_root,
        num_threads=1,
        top_k=3,
        load_on_init=True,
    )

    sample_flights = sched_adapter.list_scheduled_flights(
        start_utc=brt_wall_to_utc(2026, 4, 9, 0, 0),
        end_utc=brt_wall_to_utc(2026, 4, 10, 0, 0),
    )
    assert len(sample_flights) >= 5
    sample_snapshot = snap_adapter.get_snapshot(sample_flights[0])

    pred_v1 = champ_adapter.predict(sample_snapshot)
    assert pred_v1.model_version == "1"

    # 2. Register & promote v2 -> hot reload moves adapter cleanly to v2.
    boosters_before_v2 = set(artifact_root.rglob(BOOSTER_ARTIFACT_FILENAME))
    bundle_v2 = _build_synthetic_champion_bundle(seed=202, platt_b=+0.55)
    v2 = _register_and_promote_synthetic_champion(
        tracker,
        model_name=model_name,
        bundle=bundle_v2,
        run_name="reload_v2",
    )
    assert v2 == "2"
    v2_booster_files = sorted(
        set(artifact_root.rglob(BOOSTER_ARTIFACT_FILENAME)) - boosters_before_v2
    )
    assert len(v2_booster_files) >= 1

    info_v2 = champ_adapter.reload_champion()
    assert info_v2.version == "2"
    pred_v2 = champ_adapter.predict(sample_snapshot)
    assert pred_v2.model_version == "2"
    assert abs(pred_v2.calibrated_probability - pred_v1.calibrated_probability) > 1e-4

    # 3. Roll back @champion -> v1 in MLflow 3 and reload -> restores v1 exactly!
    rollback_champion(tracker=tracker, model_name=model_name, target_version="1")
    info_rb = champ_adapter.reload_champion()
    assert info_rb.version == "1"
    pred_rb = champ_adapter.predict(sample_snapshot)
    assert pred_rb.model_version == "1"
    assert abs(pred_rb.calibrated_probability - pred_v1.calibrated_probability) <= PARITY_TOLERANCE

    # 4. Corrupt v2's booster file on disk, point @champion -> v2, and trigger reload:
    #    reload MUST fail, log structured ERROR, and keep v1 active & serving!
    caplog.set_level(logging.ERROR, logger="flight_disruption.ml_engine.champion_adapter")
    for bf in v2_booster_files:
        bf.write_text("CORRUPTED_BOOSTER_BYTES", encoding="utf-8")

    tracker.client.set_registered_model_alias(name=model_name, alias=CHAMPION_ALIAS, version="2")
    with pytest.raises((lgb.basic.LightGBMError, ValueError, RuntimeError)):
        champ_adapter.reload_champion()

    active_after_corrupt = champ_adapter.get_active_champion()
    assert active_after_corrupt is not None
    assert active_after_corrupt.version == "1"
    pred_after_corrupt = champ_adapter.predict(sample_snapshot)
    assert pred_after_corrupt.model_version == "1"
    assert abs(pred_after_corrupt.calibrated_probability - pred_v1.calibrated_probability) <= 1e-12
    assert any(
        getattr(rec, "event", rec.getMessage()) == "champion_model_reload_failed"
        and getattr(rec, "structured_fields", {}).get("retained_version") == "1"
        for rec in caplog.records
    )

    # 5. Deleting @champion alias altogether also fails reload while retaining v1!
    caplog.clear()
    tracker.client.delete_registered_model_alias(name=model_name, alias=CHAMPION_ALIAS)
    with pytest.raises(LookupError):
        champ_adapter.reload_champion()
    active_after_del = champ_adapter.get_active_champion()
    assert active_after_del is not None
    assert active_after_del.version == "1"
    assert any(
        getattr(rec, "event", rec.getMessage()) == "champion_model_reload_failed"
        for rec in caplog.records
    )

    # Restore @champion -> v1 and verify load_atomic_bundle_by_alias works cleanly.
    tracker.client.set_registered_model_alias(name=model_name, alias=CHAMPION_ALIAS, version="1")
    assert load_atomic_bundle_by_alias(tracker, model_name).version_info.version == "1"

    # 6. Measure single-flight serving latency (schedule + snapshot + TreeSHAP, 1 thread).
    latencies_ms: list[float] = []
    # Warm up 5 iterations
    for f in sample_flights[:5]:
        snap = snap_adapter.get_snapshot(f)
        _ = champ_adapter.predict(snap)
    for idx in range(60):
        target = sample_flights[idx % len(sample_flights)]
        t0 = time.perf_counter()
        resolved = sched_adapter.find_by_flight_key(target.flight_key)[0]
        snap = snap_adapter.get_snapshot(resolved)
        _ = champ_adapter.predict(snap)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p95_ms = float(np.percentile(latencies_ms, 95))
    assert p95_ms < 25.0, f"Single-flight serving P95 latency {p95_ms:.2f} ms exceeded 25 ms SLO."
