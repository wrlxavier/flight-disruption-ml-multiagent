"""Offline unit tests for AtomicChampionBundle, FrozenEstimator booster adapter, and lineage."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    FeatureStep,
    TargetName,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.evaluation.ablation import Step3ModelConfig
from flight_ml.infrastructure.evaluation.calibration import (
    CalibrationConfig,
    CalibratorMethod,
    ScoreCalibrator,
)
from flight_ml.infrastructure.evaluation.champion_promotion import (
    BoosterRawScoreAdapter,
    fit_atomic_champion_on_dataset,
)
from flight_ml.infrastructure.evaluation.rolling_origin import (
    ProcessedDevelopmentDataset,
    validate_development_frames,
)
from flight_ml.infrastructure.ml.champion_bundle import (
    REQUIRED_BUNDLE_FILENAMES,
    AtomicChampionBundle,
    ServingCategoricalEncoder,
    ServingScoreCalibrator,
    _load_pyfunc,
)
from flight_ml.infrastructure.mlops.lineage import (
    load_data_manifest_lineage,
    resolve_git_lineage,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import (
    DEFAULT_REGISTERED_MODEL_NAME,
    resolve_default_model_name,
)
from flight_ml.infrastructure.mlops.model_registry import build_model_version_lineage_tags

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_MANIFEST_PATH = REPO_ROOT / DEFAULT_MANIFEST_REL_PATH


def _build_synthetic_dev_dataset(
    *,
    n_train: int = 240,
    n_cal: int = 180,
    seed: int = 42,
) -> ProcessedDevelopmentDataset:
    """Build a synthetic 77-feature 2023-2025 development dataset with clean signal."""
    rng = np.random.default_rng(seed)
    all_cols = FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    cat_cols = {c for c in all_cols if FEATURE_REGISTRY_V1.get(c).is_categorical}
    total = n_train + n_cal

    flight_keys = [f"SYN_{idx:05d}" for idx in range(total)]
    dep_times = [
        brt_wall_to_utc(2023, 2, 1, 8, 0) + timedelta(days=int(idx * 2)) for idx in range(n_train)
    ] + [
        brt_wall_to_utc(2025, 1, 10, 8, 0) + timedelta(days=int(idx * 1.8)) for idx in range(n_cal)
    ]
    arr_times = [ts + timedelta(hours=2) for ts in dep_times]

    signal = rng.normal(0.0, 1.0, size=total)
    logits = -1.6 + 1.8 * signal
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_sev60 = (rng.uniform(0.0, 1.0, size=total) < probs).astype(np.int8)
    # Guarantee enough positives & negatives in both splits for Platt & isotonic fitting.
    y_sev60[0:10] = 1
    y_sev60[10:20] = 0
    y_sev60[n_train : n_train + 10] = 1
    y_sev60[n_train + 10 : n_train + 20] = 0

    airlines = ["GLO", "TAM", "AZU"]
    airports = ["SBGR", "SBSP", "SBRJ", "SBBR"]
    equip = ["B738", "A320", "E195"]

    feat_data: dict[str, Any] = {FLIGHT_KEY_COLUMN: flight_keys}
    for col in all_cols:
        if col in cat_cols:
            if col == "airline_icao":
                feat_data[col] = [airlines[i % len(airlines)] for i in range(total)]
            elif col == "equipment_model":
                feat_data[col] = [equip[i % len(equip)] for i in range(total)]
            else:
                feat_data[col] = [airports[i % len(airports)] for i in range(total)]
        elif col == "orig_dep_mean_delay_2h":
            feat_data[col] = (20.0 + 18.0 * signal).astype(np.float64)
        elif col == "origin_visibility_sm":
            feat_data[col] = np.clip(6.0 - 2.0 * signal, 0.25, 10.0).astype(np.float64)
        elif col == "metar_missing":
            feat_data[col] = np.zeros(total, dtype=np.int8)
        else:
            feat_data[col] = rng.normal(0.0, 1.0, size=total).astype(np.float64)

    features_df = pl.DataFrame(feat_data)
    targets_df = pl.DataFrame(
        {
            FLIGHT_KEY_COLUMN: flight_keys,
            "dep_sched_utc": dep_times,
            "arr_act_utc": arr_times,
            "y_sev60": y_sev60,
        },
        schema={
            FLIGHT_KEY_COLUMN: pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "y_sev60": pl.Int8,
        },
    )
    return validate_development_frames(
        features_df,
        targets_df,
        feature_columns=all_cols,
        target_column=TargetName.Y_SEV60,
        step=FeatureStep.STEP_3_WEATHER_METAR,
    )


def _make_fast_configs(
    *,
    method: CalibratorMethod = CalibratorMethod.PLATT,
    seed: int = 20261226,
) -> tuple[Step3ModelConfig, CalibrationConfig]:
    all_cols = FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    model_cfg = Step3ModelConfig(
        schema_version=1,
        config_id=f"unit_step3_{seed}",
        target_column=TargetName.Y_SEV60,
        feature_registry_version=FEATURE_REGISTRY_V1.version,
        feature_registry_schema_hash=FEATURE_REGISTRY_V1.schema_hash,
        selected_feature_columns=all_cols,
        lgbm_params={
            "boosting": "gbdt",
            "learning_rate": 0.08,
            "min_data_in_leaf": 10,
            "num_leaves": 7,
        },
        num_boost_round=15,
        seed=seed,
        num_threads=1,
        selection_rationale="unit test synthetic config",
    )
    cal_cfg = CalibrationConfig(
        schema_version=1,
        selected_method=method,
        fallback_to_identity=(method is CalibratorMethod.IDENTITY),
        selection_rule_version="eval_doc_sec3_2_v1",
        selection_rationale="unit test calibration config",
        model_config_id=model_cfg.config_id,
        target_column=TargetName.Y_SEV60,
        feature_registry_version=FEATURE_REGISTRY_V1.version,
        feature_registry_schema_hash=FEATURE_REGISTRY_V1.schema_hash,
        evaluated_fold_range="2025-02..2025-12",
        evaluated_fold_count=11,
        evaluated_rows=180,
        active_brt_days=10,
        pooled_forward_metrics={"ece_quantile_10": 0.001, "brier": 0.025},
    )
    return model_cfg, cal_cfg


@pytest.mark.unit
@pytest.mark.parametrize(
    "method",
    [CalibratorMethod.IDENTITY, CalibratorMethod.PLATT, CalibratorMethod.ISOTONIC],
)
def test_atomic_bundle_pickle_free_roundtrip_and_pyfunc_parity(
    tmp_path: Path,
    method: CalibratorMethod,
) -> None:
    dataset = _build_synthetic_dev_dataset()
    model_cfg, cal_cfg = _make_fast_configs(method=method)
    manifest_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)
    git_lineage = resolve_git_lineage(REPO_ROOT)

    fit = fit_atomic_champion_on_dataset(
        dataset=dataset,
        model_config=model_cfg,
        calibration_config=cal_cfg,
        data_manifest_lineage=manifest_lineage,
        git_lineage=git_lineage,
        sample_count=20,
    )

    assert fit.bounds_and_monotonicity.passed is True
    assert fit.calibrator.sklearn_parity_max_abs_diff < 1e-12
    assert fit.bundle.validate_schema_compatibility() == []

    # Save pickle-free bundle and verify exact files (zero .pkl/.pickle files).
    bundle_dir = fit.bundle.save_to_dir(tmp_path / f"bundle_{method.value}")
    present_names = {p.name for p in bundle_dir.iterdir()}
    assert present_names == set(REQUIRED_BUNDLE_FILENAMES)
    assert not any(p.suffix in {".pkl", ".pickle"} for p in bundle_dir.iterdir())

    # Reload via both AtomicChampionBundle.load_from_dir and MLflow _load_pyfunc.
    reloaded_bundle = AtomicChampionBundle.load_from_dir(bundle_dir)
    pyfunc_wrapper = _load_pyfunc(str(bundle_dir))
    assert reloaded_bundle.validate_schema_compatibility() == []

    sample_rows = list(fit.sample_raw_rows)
    probs_list = pyfunc_wrapper.predict(sample_rows)
    probs_polars = pyfunc_wrapper.predict(pl.DataFrame(sample_rows))
    probs_single_dict = pyfunc_wrapper.predict(sample_rows[0])
    encoded = reloaded_bundle.encoder.transform_rows(sample_rows)
    probs_ndarray = pyfunc_wrapper.predict(encoded)

    assert np.max(np.abs(probs_list - fit.sample_expected_probs)) < 1e-12
    assert np.max(np.abs(probs_polars - fit.sample_expected_probs)) < 1e-12
    assert np.max(np.abs(probs_ndarray - fit.sample_expected_probs)) < 1e-12
    assert abs(float(probs_single_dict[0]) - float(fit.sample_expected_probs[0])) < 1e-12

    # Verify single-flight serving prediction includes calibrated prob + top-3 domain drivers.
    single_pred = reloaded_bundle.predict_single_flight(
        sample_rows[0],
        include_drivers=True,
        num_threads=1,
    )
    assert 0.0 <= single_pred.calibrated_probability <= 1.0
    assert abs(single_pred.calibrated_probability - float(fit.sample_expected_probs[0])) < 1e-12
    assert len(single_pred.top_drivers) == 3
    assert single_pred.feature_registry_version == FEATURE_REGISTRY_V1.version
    assert single_pred.calibrator_method == method.value
    for driver in single_pred.top_drivers:
        assert driver.label == FEATURE_REGISTRY_V1.treeshap_label(driver.feature_name)


@pytest.mark.unit
def test_booster_raw_score_adapter_works_with_frozen_estimator_directly() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(120, 4))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0.2).astype(np.int8)
    ds = lgb.Dataset(x, label=y)
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "deterministic": True, "seed": 7, "num_threads": 1},
        ds,
        num_boost_round=10,
    )

    adapter = BoosterRawScoreAdapter(booster, num_threads=1)
    cal = ScoreCalibrator.fit_from_frozen_estimator(
        adapter,
        x,
        y,
        method=CalibratorMethod.PLATT,
        verify_sklearn_parity=True,
    )
    assert cal.method is CalibratorMethod.PLATT
    assert cal.sklearn_parity_max_abs_diff < 1e-12

    serving_cal = ServingScoreCalibrator.from_dict(cal.to_dict())
    raw_scores = adapter.decision_function(x)
    assert np.max(np.abs(serving_cal.predict_proba(raw_scores) - cal.predict_proba(raw_scores))) < (
        1e-15
    )


@pytest.mark.unit
def test_model_version_lineage_tags_cover_manifest_git_windows_and_zero_truncation() -> None:
    dataset = _build_synthetic_dev_dataset()
    model_cfg, cal_cfg = _make_fast_configs()
    manifest_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)
    git_lineage = resolve_git_lineage(REPO_ROOT)

    fit = fit_atomic_champion_on_dataset(
        dataset=dataset,
        model_config=model_cfg,
        calibration_config=cal_cfg,
        data_manifest_lineage=manifest_lineage,
        git_lineage=git_lineage,
        sample_count=10,
    )

    tags = build_model_version_lineage_tags(
        metadata=fit.bundle.metadata,
        data_manifest_lineage=manifest_lineage,
        feature_lineage=fit.feature_lineage,
        git_lineage=git_lineage,
    )

    for required_key in (
        "lineage.data_manifest_sha256",
        "lineage.data_manifest_vra_sha256",
        "lineage.data_manifest_metar_sha256",
        "lineage.data_manifest_ourairports_sha256",
        "lineage.holiday_calendar_version",
        "lineage.feature_registry_version",
        "lineage.feature_registry_schema_hash",
        "lineage.feature_list_sha256",
        "lineage.git_commit",
        "lineage.git_dirty",
        "lineage.training_window",
        "lineage.calibration_window",
        "lineage.calibrator_method",
        "causality.holdout_rows_accessed",
        "causality.train_arrivals_in_2025_or_later",
        "causality.calibration_arrivals_in_2026_or_later",
    ):
        assert required_key in tags
        assert tags[required_key].strip()

    assert tags["lineage.data_manifest_sha256"] == manifest_lineage.manifest_sha256
    assert tags["lineage.git_commit"] == git_lineage.commit
    assert tags["causality.holdout_rows_accessed"] == "0"
    assert tags["mlops.registry_policy"] == "aliases_only_no_stages"
    assert all(len(k) <= 250 and len(v) <= 250 for k, v in tags.items())


@pytest.mark.unit
def test_serving_encoder_and_resolve_default_model_name_edge_cases(tmp_path: Path) -> None:
    enc = ServingCategoricalEncoder(
        feature_columns=("airline_icao", "dur_sched_min"),
        categorical_columns=("airline_icao",),
        vocabularies={"airline_icao": {"AZU": 0, "GLO": 1}},
    )
    row_known = enc.transform_row({"airline_icao": "GLO", "dur_sched_min": 95})
    assert row_known[0, 0] == 1.0
    assert row_known[0, 1] == 95.0

    row_unseen = enc.transform_row({"airline_icao": "UNKNOWN", "dur_sched_min": None})
    assert np.isnan(row_unseen[0, 0])
    assert np.isnan(row_unseen[0, 1])

    with pytest.raises(KeyError, match="dur_sched_min"):
        enc.transform_row({"airline_icao": "GLO"})

    dotenv = tmp_path / ".env"
    dotenv.write_text("MLFLOW_MODEL_NAME=custom-from-dotenv\n", encoding="utf-8")
    assert resolve_default_model_name(repo_root=tmp_path, environ={}) == "custom-from-dotenv"
    assert (
        resolve_default_model_name(
            repo_root=tmp_path,
            environ={"MLFLOW_MODEL_NAME": "custom-from-env"},
        )
        == "custom-from-env"
    )
    assert resolve_default_model_name(repo_root=tmp_path / "missing", environ={}) == (
        DEFAULT_REGISTERED_MODEL_NAME
    )
