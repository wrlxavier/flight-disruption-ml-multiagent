"""Anti-leakage and boundary-purge tests for the M1-12 atomic champion fitting protocol.

Verifies fail-closed compliance with ``docs/EVALUATION.md`` Section 4:
1. Champion booster trains strictly on dual-purged ``2023-2024``
   (``build_initial_train_purge_spec()``; ``0`` arrivals in ``2025+``).
2. Champion ``FrozenEstimator`` calibrator fits strictly on the single
   ``2023-2024`` booster's out-of-sample predictions over ``2025`` purged via
   ``build_2025_2026_boundary_purge_spec()`` (``0`` arrivals in ``2026+``).
3. Perturbing labels on ``2024-12-30..31`` BRT, ``2024`` arrival-tail rows
   landing in ``2025``, ``2025-12-30..31`` BRT, and ``2025`` arrival-tail rows
   landing in ``2026`` leaves both the fitted booster and fitted calibrator
   **bit-identical**.
4. Serving-path champion bundle and registry loader modules never contain
   ``HoldoutFirewall`` forbidden-caller segments and never import offline
   ``flight_ml.infrastructure.evaluation`` modules.
"""

from __future__ import annotations

import ast
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from flight_ml.application.holdout_firewall import FORBIDDEN_CALLER_MODULE_SEGMENTS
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
    fit_atomic_champion_on_dataset,
)
from flight_ml.infrastructure.evaluation.rolling_origin import validate_development_frames
from flight_ml.infrastructure.ml.champion_bundle import AtomicChampionMetadata
from flight_ml.infrastructure.mlops.lineage import (
    load_data_manifest_lineage,
    resolve_git_lineage,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_MANIFEST_PATH = REPO_ROOT / DEFAULT_MANIFEST_REL_PATH


def _build_boundary_adversarial_dataset(
    *,
    boundary_label_value: int,
    seed: int = 123,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build 2023-2025 dataset with adversarial 2024/2025 & 2025/2026 boundary rows."""
    rng = np.random.default_rng(seed)
    all_cols = FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    cat_cols = {c for c in all_cols if FEATURE_REGISTRY_V1.get(c).is_categorical}

    n_train = 180
    n_cal = 140

    # Normal eligible 2023-2024 rows (< 2024-12-30 BRT, arriving well before 2025).
    rows_meta: list[tuple[str, Any, Any, int]] = []
    for i in range(n_train):
        dep = brt_wall_to_utc(2023, 3, 1, 9, 0) + timedelta(days=i * 3)
        arr = dep + timedelta(hours=2)
        y = 1 if i % 6 == 0 else 0
        rows_meta.append((f"TR_{i:04d}", dep, arr, y))

    # 2024/2025 boundary rows that MUST be purged from booster training:
    # (a) 48h departure window (2024-12-30 12:00 BRT)
    rows_meta.append(
        (
            "PURGE_2024_DEP",
            brt_wall_to_utc(2024, 12, 30, 12, 0),
            brt_wall_to_utc(2024, 12, 30, 14, 0),
            boundary_label_value,
        )
    )
    # (b) Extreme +2,880 min arrival tail departing 2024-12-29 22:00 BRT, arriving 2025-01-01 01:00
    rows_meta.append(
        (
            "PURGE_2024_ARR_TAIL",
            brt_wall_to_utc(2024, 12, 29, 22, 0),
            brt_wall_to_utc(2025, 1, 1, 1, 0),
            boundary_label_value,
        )
    )

    # Normal eligible 2025 calibration rows (< 2025-12-30 BRT, arriving well before 2026).
    for i in range(n_cal):
        dep = brt_wall_to_utc(2025, 1, 15, 9, 0) + timedelta(days=i * 2)
        arr = dep + timedelta(hours=2)
        y = 1 if i % 5 == 0 else 0
        rows_meta.append((f"CAL_{i:04d}", dep, arr, y))

    # 2025/2026 boundary rows that MUST be purged from FrozenEstimator calibration:
    # (a) 48h departure window (2025-12-30 15:00 BRT)
    rows_meta.append(
        (
            "PURGE_2025_DEP",
            brt_wall_to_utc(2025, 12, 30, 15, 0),
            brt_wall_to_utc(2025, 12, 30, 17, 0),
            boundary_label_value,
        )
    )
    # (b) Extreme +2,880 min arrival tail departing 2025-12-29 22:00 BRT, arriving 2026-01-01 01:00
    rows_meta.append(
        (
            "PURGE_2025_ARR_TAIL",
            brt_wall_to_utc(2025, 12, 29, 22, 0),
            brt_wall_to_utc(2026, 1, 1, 1, 0),
            boundary_label_value,
        )
    )

    total = len(rows_meta)
    keys = [r[0] for r in rows_meta]
    deps = [r[1] for r in rows_meta]
    arrs = [r[2] for r in rows_meta]
    ys = np.array([r[3] for r in rows_meta], dtype=np.int8)

    feat_data: dict[str, Any] = {FLIGHT_KEY_COLUMN: keys}
    for col in all_cols:
        if col in cat_cols:
            feat_data[col] = ["SBGR" if i % 2 == 0 else "SBSP" for i in range(total)]
        elif col == "orig_dep_mean_delay_2h":
            # Predictive feature correlated with eligible labels only.
            base = rng.normal(0.0, 1.0, size=total)
            base[:n_train] += 2.0 * ys[:n_train]
            base[n_train + 2 : n_train + 2 + n_cal] += 2.0 * ys[n_train + 2 : n_train + 2 + n_cal]
            feat_data[col] = base.astype(np.float64)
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
    return features_df, targets_df


@pytest.mark.leakage
def test_champion_booster_and_calibrator_purge_boundaries_are_invariant_to_purged_rows() -> None:
    all_cols = FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    model_cfg = Step3ModelConfig(
        schema_version=1,
        config_id="leakage_boundary_test",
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
        num_boost_round=12,
        seed=20261226,
        num_threads=1,
        selection_rationale="leakage boundary invariance check",
    )
    cal_cfg = CalibrationConfig(
        schema_version=1,
        selected_method=CalibratorMethod.PLATT,
        fallback_to_identity=False,
        selection_rule_version="eval_doc_sec3_2_v1",
        selection_rationale="leakage boundary invariance check",
        model_config_id=model_cfg.config_id,
        target_column=TargetName.Y_SEV60,
        feature_registry_version=FEATURE_REGISTRY_V1.version,
        feature_registry_schema_hash=FEATURE_REGISTRY_V1.schema_hash,
        evaluated_fold_range="2025-02..2025-12",
        evaluated_fold_count=11,
        evaluated_rows=140,
        active_brt_days=10,
        pooled_forward_metrics={"ece_quantile_10": 0.001, "brier": 0.025},
    )
    manifest_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)
    git_lineage = resolve_git_lineage(REPO_ROOT)

    f0, t0 = _build_boundary_adversarial_dataset(boundary_label_value=0)
    f1, t1 = _build_boundary_adversarial_dataset(boundary_label_value=1)

    ds0 = validate_development_frames(
        f0, t0, feature_columns=all_cols, target_column=TargetName.Y_SEV60
    )
    ds1 = validate_development_frames(
        f1, t1, feature_columns=all_cols, target_column=TargetName.Y_SEV60
    )

    fit0 = fit_atomic_champion_on_dataset(
        dataset=ds0,
        model_config=model_cfg,
        calibration_config=cal_cfg,
        data_manifest_lineage=manifest_lineage,
        git_lineage=git_lineage,
        sample_count=15,
    )
    fit1 = fit_atomic_champion_on_dataset(
        dataset=ds1,
        model_config=model_cfg,
        calibration_config=cal_cfg,
        data_manifest_lineage=manifest_lineage,
        git_lineage=git_lineage,
        sample_count=15,
    )

    # Exact row counts & purges at BOTH 2024/2025 and 2025/2026 boundaries.
    assert fit0.train_rows == 180
    assert fit0.train_purged_by_departure == 1
    assert fit0.train_purged_by_arrival_tail == 1
    assert fit0.bundle.metadata.train_arrivals_in_2025_or_later == 0

    assert fit0.calibration_rows == 140
    assert fit0.calibration_purged_by_departure == 1
    assert fit0.calibration_purged_by_arrival_tail == 1
    assert fit0.bundle.metadata.calibration_arrivals_in_2026_or_later == 0
    assert fit0.bundle.metadata.holdout_rows_accessed == 0

    # Bit-identical booster & Platt calibrator parameters when purged boundary labels flip!
    assert fit0.bundle.booster.model_to_string() == fit1.bundle.booster.model_to_string()
    assert fit0.calibrator.platt_a == fit1.calibrator.platt_a
    assert fit0.calibrator.platt_b == fit1.calibrator.platt_b
    assert np.array_equal(fit0.sample_expected_probs, fit1.sample_expected_probs)


@pytest.mark.leakage
def test_atomic_champion_metadata_rejects_nonzero_leakage_counters() -> None:
    base_kwargs: dict[str, Any] = {
        "schema_version": 1,
        "model_config_id": "cfg",
        "target_column": "y_sev60",
        "feature_step": "step_3_weather_metar",
        "feature_registry_version": FEATURE_REGISTRY_V1.version,
        "feature_registry_schema_hash": FEATURE_REGISTRY_V1.schema_hash,
        "feature_list_sha256": "a" * 64,
        "feature_columns": ("airline_icao",),
        "categorical_columns": ("airline_icao",),
        "calibrator_method": "platt",
        "num_trees": 10,
        "num_leaves": 7,
        "training_window": "2023-2024",
        "training_window_start_utc": "2023-01-01T03:00:00+00:00",
        "training_window_end_utc": "2024-12-30T03:00:00+00:00",
        "training_arrival_cutoff_utc": "2025-01-01T01:00:00+00:00",
        "training_rows": 100,
        "train_arrivals_in_2025_or_later": 0,
        "calibration_window": "2025",
        "calibration_window_start_utc": "2025-01-01T03:00:00+00:00",
        "calibration_window_end_utc": "2025-12-30T03:00:00+00:00",
        "calibration_arrival_cutoff_utc": "2026-01-01T01:00:00+00:00",
        "calibration_rows": 50,
        "calibration_arrivals_in_2026_or_later": 0,
        "holdout_rows_accessed": 0,
        "data_manifest_sha256": "b" * 64,
        "git_commit": "c" * 40,
        "git_dirty": "false",
    }
    _ = AtomicChampionMetadata(**base_kwargs)

    with pytest.raises(ValueError, match="holdout_rows_accessed == 0"):
        AtomicChampionMetadata(**{**base_kwargs, "holdout_rows_accessed": 1})

    with pytest.raises(ValueError, match="0 arrivals in 2025"):
        AtomicChampionMetadata(**{**base_kwargs, "train_arrivals_in_2025_or_later": 1})

    with pytest.raises(ValueError, match="0 arrivals in 2026"):
        AtomicChampionMetadata(**{**base_kwargs, "calibration_arrivals_in_2026_or_later": 1})


@pytest.mark.leakage
def test_serving_champion_and_registry_modules_are_isolated_from_firewall_forbidden_segments() -> (
    None
):
    serving_files = (
        REPO_ROOT / "src/flight_ml/infrastructure/ml/champion_bundle.py",
        REPO_ROOT / "src/flight_ml/infrastructure/mlops/model_registry.py",
    )
    for file_path in serving_files:
        rel_parts = [
            p.lower() for p in file_path.relative_to(REPO_ROOT / "src").with_suffix("").parts
        ]
        for seg in rel_parts:
            assert seg not in FORBIDDEN_CALLER_MODULE_SEGMENTS, (
                f"Serving module {file_path} uses HoldoutFirewall forbidden segment {seg!r}."
            )
            assert not any(seg.startswith(f"{tok}_") for tok in FORBIDDEN_CALLER_MODULE_SEGMENTS)

        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("flight_ml.infrastructure.evaluation"), (
                    f"Serving module {file_path.name} must not import offline evaluation ({mod})."
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("flight_ml.infrastructure.evaluation"), (
                        f"Serving module {file_path.name} must not import {alias.name}."
                    )
