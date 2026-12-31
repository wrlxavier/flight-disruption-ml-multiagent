"""Integration tests for MLflow 3 atomic champion registration, gates, and rollback (`M1-12`).

Exercises a real local MLflow 3 SQLite backend end-to-end (aliases only; zero stages):
1. Candidate v1 registers atomically (model + calibrator + feature registry) under
   ``@challenger``, passes all 4 automated promotion checks, and is promoted to
   ``@champion``.
2. Candidate v2 fails an automated promotion check -> receives ``@challenger`` ONLY
   and is tagged ``rejected``, leaving ``@champion`` untouched on v1.
3. Candidate v3 (distinct calibrator & booster seed) passes all checks -> advances
   ``@champion`` to v3 with ``promotion.previous_champion_version == "1"`` and
   ``models:/<name>@champion`` immediately serves v3's model + calibrator atomically.
4. ``rollback_champion()`` reassigns ``@champion`` back to v1 using aliases only,
   restoring v1's exact model + calibrator predictions within ``1e-12``, with
   ``current_stage == "None"`` across every version.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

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
)
from flight_ml.infrastructure.evaluation.champion_promotion import (
    PromotionGateConfig,
    PromotionMetricFloors,
    register_and_promote_champion_on_dataset,
)
from flight_ml.infrastructure.evaluation.cli import main as eval_cli_main
from flight_ml.infrastructure.evaluation.rolling_origin import (
    ProcessedDevelopmentDataset,
    validate_development_frames,
)
from flight_ml.infrastructure.mlops.lineage import (
    load_data_manifest_lineage,
    resolve_git_lineage,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker
from flight_ml.infrastructure.mlops.model_registry import (
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    get_version_info,
    get_version_info_by_alias,
    load_atomic_bundle_by_alias,
    rollback_champion,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_MANIFEST_PATH = REPO_ROOT / DEFAULT_MANIFEST_REL_PATH


def _build_integration_dataset(seed: int = 99) -> ProcessedDevelopmentDataset:
    rng = np.random.default_rng(seed)
    all_cols = FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    cat_cols = {c for c in all_cols if FEATURE_REGISTRY_V1.get(c).is_categorical}
    n_train = 240
    n_cal = 180
    total = n_train + n_cal

    keys = [f"INT_{i:05d}" for i in range(total)]
    deps = [brt_wall_to_utc(2023, 2, 1, 8, 0) + timedelta(days=i * 2) for i in range(n_train)] + [
        brt_wall_to_utc(2025, 1, 10, 8, 0) + timedelta(days=int(i * 1.8)) for i in range(n_cal)
    ]
    arrs = [ts + timedelta(hours=2) for ts in deps]

    signal = rng.normal(0.0, 1.0, size=total)
    probs = 1.0 / (1.0 + np.exp(-(-1.5 + 2.1 * signal)))
    ys = (rng.uniform(0.0, 1.0, size=total) < probs).astype(np.int8)
    ys[0:10] = 1
    ys[10:20] = 0
    ys[n_train : n_train + 10] = 1
    ys[n_train + 10 : n_train + 20] = 0

    feat_data: dict[str, Any] = {FLIGHT_KEY_COLUMN: keys}
    for col in all_cols:
        if col in cat_cols:
            feat_data[col] = ["GLO" if i % 2 == 0 else "TAM" for i in range(total)]
        elif col == "orig_dep_mean_delay_2h":
            feat_data[col] = (15.0 + 20.0 * signal).astype(np.float64)
        elif col == "origin_visibility_sm":
            feat_data[col] = np.clip(6.0 - 2.0 * signal, 0.25, 10.0).astype(np.float64)
        elif col == "metar_missing":
            feat_data[col] = np.zeros(total, dtype=np.int8)
        else:
            feat_data[col] = rng.normal(0.0, 1.0, size=total).astype(np.float64)

    features_df = pl.DataFrame(feat_data)
    targets_df = pl.DataFrame(
        {
            FLIGHT_KEY_COLUMN: keys,
            "dep_sched_utc": deps,
            "arr_act_utc": arrs,
            "y_sev60": ys,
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
    )


def _make_configs(
    *,
    config_id: str,
    method: CalibratorMethod,
    seed: int,
    num_boost_round: int = 12,
) -> tuple[Step3ModelConfig, CalibrationConfig]:
    all_cols = FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    model_cfg = Step3ModelConfig(
        schema_version=1,
        config_id=config_id,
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
        num_boost_round=num_boost_round,
        seed=seed,
        num_threads=1,
        selection_rationale="integration test config",
    )
    cal_cfg = CalibrationConfig(
        schema_version=1,
        selected_method=method,
        fallback_to_identity=(method is CalibratorMethod.IDENTITY),
        selection_rule_version="eval_doc_sec3_2_v1",
        selection_rationale="integration test cal config",
        model_config_id=config_id,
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


def _passing_leakage_runner(repo_root: Path) -> tuple[bool, str, dict[str, Any]]:
    return True, "synthetic leakage suite passed", {"repo_root": str(repo_root), "exit_code": 0}


def _failing_leakage_runner(repo_root: Path) -> tuple[bool, str, dict[str, Any]]:
    return False, "synthetic leakage failure", {"repo_root": str(repo_root), "exit_code": 1}


@pytest.mark.integration
def test_mlflow3_atomic_challenger_promotion_gate_blocking_and_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Poison ambient MLflow env vars to confirm scoped SQLite URI isolation.
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "file:///poisoned/registry")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:///poisoned/tracking")

    db_uri = "sqlite:///registry_int/mlflow.db"
    tracker = Mlflow3SqliteTracker(db_uri, base_dir=tmp_path)
    model_name = "flight-disruption-t2h-int"
    dataset = _build_integration_dataset()
    manifest_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)
    git_lineage = resolve_git_lineage(REPO_ROOT)

    synthetic_floors = PromotionMetricFloors(
        min_roc_auc=0.55,
        min_pr_auc=0.10,
        max_brier=0.35,
        min_bss_causal_prior=-0.50,
        max_ece_uniform_10=0.25,
        min_precision_at_5pct_pooled=0.10,
    )
    passing_gate_cfg = PromotionGateConfig(
        metric_floors=synthetic_floors,
        max_p95_latency_ms=25.0,
        latency_sample_count=25,
        latency_warmup_count=5,
        latency_num_threads=1,
        run_pytest_leakage_suite=True,
    )

    # ------------------------------------------------------------------
    # 1. Register v1 (Platt) -> passes all 4 gates -> promoted to @champion
    # ------------------------------------------------------------------
    m_cfg_v1, c_cfg_v1 = _make_configs(
        config_id="cand_v1_platt",
        method=CalibratorMethod.PLATT,
        seed=101,
        num_boost_round=14,
    )
    rep_v1 = register_and_promote_champion_on_dataset(
        dataset=dataset,
        model_config=m_cfg_v1,
        calibration_config=c_cfg_v1,
        data_manifest_lineage=manifest_lineage,
        git_lineage=git_lineage,
        tracker=tracker,
        repo_root=REPO_ROOT,
        model_name=model_name,
        gate_config=passing_gate_cfg,
        leakage_suite_runner=_passing_leakage_runner,
    )
    assert rep_v1.registered_version == "1"
    assert rep_v1.promoted is True
    assert rep_v1.active_champion_version == "1"
    assert rep_v1.previous_champion_version is None
    assert rep_v1.gate_report.passed is True
    assert {c.name for c in rep_v1.gate_report.checks} == {
        "leakage_suite",
        "metric_floors",
        "latency",
        "schema_compatibility",
    }

    # Verify atomic load via models:/<name>@champion and version lineage tags.
    loaded_v1 = load_atomic_bundle_by_alias(tracker, model_name, alias=CHAMPION_ALIAS)
    assert loaded_v1.version_info.version == "1"
    assert loaded_v1.version_info.current_stage == "None"
    assert CHAMPION_ALIAS in loaded_v1.version_info.aliases
    assert CHALLENGER_ALIAS in loaded_v1.version_info.aliases
    assert loaded_v1.bundle.metadata.feature_registry_version == FEATURE_REGISTRY_V1.version
    assert loaded_v1.bundle.metadata.calibrator_method == "platt"
    assert (
        loaded_v1.version_info.tags["lineage.data_manifest_sha256"]
        == manifest_lineage.manifest_sha256
    )
    assert loaded_v1.version_info.tags["lineage.git_commit"] == git_lineage.commit
    assert "2023-01-01..2024-12-29" in loaded_v1.version_info.tags["lineage.training_window"]
    assert "2025-01-01..2025-12-29" in loaded_v1.version_info.tags["lineage.calibration_window"]

    sample_rows = (
        dataset.aligned_df.select(list(m_cfg_v1.selected_feature_columns)).head(15).to_dicts()
    )
    v1_probs_direct = loaded_v1.bundle.predict_batch_proba(sample_rows)
    with tracker.scoped_mlflow_uris() as mlflow_mod:
        pyfunc_v1 = mlflow_mod.pyfunc.load_model(f"models:/{model_name}@{CHAMPION_ALIAS}")
        v1_probs_pyfunc = np.asarray(pyfunc_v1.predict(sample_rows), dtype=np.float64)
    assert np.max(np.abs(v1_probs_direct - v1_probs_pyfunc)) < 1e-12

    # ------------------------------------------------------------------
    # 2. Register v2 with failing leakage + impossible metric floor -> blocked!
    # ------------------------------------------------------------------
    failing_gate_cfg = PromotionGateConfig(
        metric_floors=PromotionMetricFloors(min_roc_auc=0.9999),
        max_p95_latency_ms=25.0,
        latency_sample_count=20,
        latency_warmup_count=3,
        latency_num_threads=1,
        run_pytest_leakage_suite=True,
    )
    m_cfg_v2, c_cfg_v2 = _make_configs(
        config_id="cand_v2_blocked",
        method=CalibratorMethod.IDENTITY,
        seed=202,
        num_boost_round=8,
    )
    rep_v2 = register_and_promote_champion_on_dataset(
        dataset=dataset,
        model_config=m_cfg_v2,
        calibration_config=c_cfg_v2,
        data_manifest_lineage=manifest_lineage,
        git_lineage=git_lineage,
        tracker=tracker,
        repo_root=REPO_ROOT,
        model_name=model_name,
        gate_config=failing_gate_cfg,
        leakage_suite_runner=_failing_leakage_runner,
    )
    assert rep_v2.registered_version == "2"
    assert rep_v2.promoted is False
    assert rep_v2.active_champion_version == "1"
    assert set(rep_v2.gate_report.failed_check_names) == {"leakage_suite", "metric_floors"}

    v2_info = get_version_info(tracker, model_name, "2")
    assert v2_info.tags["promotion.status"] == "rejected"
    assert v2_info.current_stage == "None"
    challenger_after_v2 = get_version_info_by_alias(tracker, model_name, alias=CHALLENGER_ALIAS)
    champion_after_v2 = get_version_info_by_alias(tracker, model_name, alias=CHAMPION_ALIAS)
    assert challenger_after_v2 is not None
    assert challenger_after_v2.version == "2"
    assert champion_after_v2 is not None
    assert champion_after_v2.version == "1"

    # ------------------------------------------------------------------
    # 3. Register v3 (Identity, distinct trees) -> passes -> @champion moves to v3
    # ------------------------------------------------------------------
    m_cfg_v3, c_cfg_v3 = _make_configs(
        config_id="cand_v3_identity",
        method=CalibratorMethod.IDENTITY,
        seed=303,
        num_boost_round=20,
    )
    rep_v3 = register_and_promote_champion_on_dataset(
        dataset=dataset,
        model_config=m_cfg_v3,
        calibration_config=c_cfg_v3,
        data_manifest_lineage=manifest_lineage,
        git_lineage=git_lineage,
        tracker=tracker,
        repo_root=REPO_ROOT,
        model_name=model_name,
        gate_config=passing_gate_cfg,
        leakage_suite_runner=_passing_leakage_runner,
    )
    assert rep_v3.registered_version == "3"
    assert rep_v3.promoted is True
    assert rep_v3.previous_champion_version == "1"
    assert rep_v3.active_champion_version == "3"

    loaded_v3 = load_atomic_bundle_by_alias(tracker, model_name, alias=CHAMPION_ALIAS)
    assert loaded_v3.version_info.version == "3"
    assert loaded_v3.version_info.tags["promotion.previous_champion_version"] == "1"
    assert loaded_v3.bundle.metadata.calibrator_method == "identity"
    v3_probs = loaded_v3.bundle.predict_batch_proba(sample_rows)
    assert float(np.max(np.abs(v3_probs - v1_probs_direct))) > 1e-4

    # ------------------------------------------------------------------
    # 4. Rollback reassigns @champion -> v1 atomically (aliases only, no stages)
    # ------------------------------------------------------------------
    rb = rollback_champion(
        tracker=tracker,
        model_name=model_name,
        reason="integration_rollback_verification",
    )
    assert rb.previous_active_version == "3"
    assert rb.rolled_back_to_version == "1"
    assert rb.verified_feature_registry_version == FEATURE_REGISTRY_V1.version
    assert rb.verified_calibrator_method == "platt"

    reloaded_after_rb = load_atomic_bundle_by_alias(tracker, model_name, alias=CHAMPION_ALIAS)
    assert reloaded_after_rb.version_info.version == "1"
    assert reloaded_after_rb.bundle.metadata.calibrator_method == "platt"
    assert reloaded_after_rb.version_info.tags["promotion.rollback_from_version"] == "3"
    assert (
        reloaded_after_rb.version_info.tags["promotion.rollback_reason"]
        == "integration_rollback_verification"
    )
    rb_probs = reloaded_after_rb.bundle.predict_batch_proba(sample_rows)
    assert np.max(np.abs(rb_probs - v1_probs_direct)) < 1e-12

    # Confirm zero deprecated stages were ever used on any version.
    for ver in ("1", "2", "3"):
        info = get_version_info(tracker, model_name, ver)
        assert info.current_stage == "None"

    # ------------------------------------------------------------------
    # 5. CLI rollback-champion back to v3 with explicit --to-version
    # ------------------------------------------------------------------
    rc = eval_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "rollback-champion",
            "--tracking-uri",
            db_uri,
            "--model-name",
            model_name,
            "--to-version",
            "3",
            "--reason",
            "cli_restore_v3",
        ]
    )
    assert rc == 0
    restored = get_version_info_by_alias(tracker, model_name, alias=CHAMPION_ALIAS)
    assert restored is not None
    assert restored.version == "3"
