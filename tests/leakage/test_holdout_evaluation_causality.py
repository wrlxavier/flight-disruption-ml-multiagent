"""Anti-leakage, causal perturbation, firewall, and anti-mutation tests for M1-14.

All tests execute 100% offline against synthetic datasets and temporary MLflow 3
SQLite stores (zero real ANAC/IEM data accessed).
"""

from __future__ import annotations

import ast
import copy
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from tests.unit.test_holdout_evaluation import (
    _build_synthetic_champion_bundle,
    _build_synthetic_interim_dataset,
    _register_and_promote_synthetic_champion,
)

from flight_ml.application.holdout_firewall import (
    FORBIDDEN_CALLER_FUNCTION_PREFIXES,
    FORBIDDEN_CALLER_MODULE_SEGMENTS,
)
from flight_ml.domain import (
    HoldoutFirewallError,
    SplitLeakageError,
    VersionedThresholdPolicy,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
    METAR_BR_FILENAME,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.splits import load_development_splits
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
)
from flight_ml.infrastructure.evaluation.holdout_evaluation import (
    evaluate_blind_holdout_frames,
    inspect_prior_holdout_evaluations,
    run_blind_holdout_evaluation_from_interim,
)
from flight_ml.infrastructure.ml.threshold_policy import (
    DEFAULT_DECISION_THRESHOLDS_REL_PATH,
    load_versioned_threshold_policy,
)
from flight_ml.infrastructure.mlops.lineage import (
    load_data_manifest_lineage,
    resolve_git_lineage,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker
from flight_ml.infrastructure.mlops.model_registry import (
    LoadedChampionArtifact,
    RegisteredModelVersionInfo,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_MANIFEST_PATH = REPO_ROOT / DEFAULT_MANIFEST_REL_PATH
REAL_POLICY_PATH = REPO_ROOT / DEFAULT_DECISION_THRESHOLDS_REL_PATH
HOLDOUT_EVAL_MODULE_PATH = (
    REPO_ROOT / "src" / "flight_ml" / "infrastructure" / "evaluation" / "holdout_evaluation.py"
)


@pytest.mark.leakage
def test_holdout_evaluation_blocks_missing_confirmation_and_training_ancestors(
    tmp_path: Path,
) -> None:
    interim_dir = tmp_path / "data" / "interim"
    processed_dir = tmp_path / "data" / "processed"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = tmp_path / "mlartifacts"
    model_name = "flight-disruption-t2h-fw"

    _build_synthetic_interim_dataset(interim_dir)
    tracker = Mlflow3SqliteTracker(tracking_uri, base_dir=tmp_path, artifact_root=artifact_root)
    bundle = _build_synthetic_champion_bundle(seed=11)
    _register_and_promote_synthetic_champion(
        tracker,
        model_name=model_name,
        bundle=bundle,
        run_name="fw_v1",
    )

    # 1. Missing explicit confirmation raises HoldoutFirewallError immediately.
    with pytest.raises(HoldoutFirewallError, match="confirm_final_evaluation=True"):
        run_blind_holdout_evaluation_from_interim(
            repo_root=REPO_ROOT,
            confirm_final_evaluation=False,
            interim_dir=interim_dir,
            processed_dir=processed_dir,
            manifest_path=REAL_MANIFEST_PATH,
            policy_path=REAL_POLICY_PATH,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            model_name=model_name,
            output_report_path=tmp_path / "report.json",
        )

    # 2. Invoking holdout evaluation from a training/tuning ancestor MUST be blocked
    #    by the runtime sys._getframe() Holdout Firewall!
    def train_model_using_holdout() -> Any:
        return run_blind_holdout_evaluation_from_interim(
            repo_root=REPO_ROOT,
            confirm_final_evaluation=True,
            interim_dir=interim_dir,
            processed_dir=processed_dir,
            manifest_path=REAL_MANIFEST_PATH,
            policy_path=REAL_POLICY_PATH,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            model_name=model_name,
            output_report_path=tmp_path / "report_train.json",
        )

    def tune_thresholds_using_holdout() -> Any:
        return run_blind_holdout_evaluation_from_interim(
            repo_root=REPO_ROOT,
            confirm_final_evaluation=True,
            interim_dir=interim_dir,
            processed_dir=processed_dir,
            manifest_path=REAL_MANIFEST_PATH,
            policy_path=REAL_POLICY_PATH,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            model_name=model_name,
            output_report_path=tmp_path / "report_tune.json",
        )

    with pytest.raises(HoldoutFirewallError, match="Holdout firewall blocked access"):
        train_model_using_holdout()

    with pytest.raises(HoldoutFirewallError, match="Holdout firewall blocked access"):
        tune_thresholds_using_holdout()


@pytest.mark.leakage
def test_holdout_evaluation_invariant_to_future_2026_and_post_holdout_perturbations(
    tmp_path: Path,
) -> None:
    """Altering post-June 2026 and post-holdout Nov 2026 rows leaves earlier months identical."""
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)

    clean_all = pl.read_parquet(interim_dir / VRA_CLEAN_FILENAME)
    sched_all = pl.read_parquet(interim_dir / VRA_SCHEDULED_FILENAME)
    metar_all = pl.read_parquet(interim_dir / METAR_BR_FILENAME)
    aero_df = pl.read_parquet(interim_dir / AERODROMES_BR_FILENAME)
    hol_df = pl.read_parquet(interim_dir / HOLIDAYS_BR_FILENAME)

    dev_splits = load_development_splits(clean_all)
    dev_clean = dev_splits.development_df
    dev_sched = sched_all.filter(pl.col("dep_sched_utc") < brt_wall_to_utc(2026, 1, 1))
    holdout_clean = clean_all.filter(
        (pl.col("dep_sched_utc") >= brt_wall_to_utc(2026, 1, 1))
        & (pl.col("dep_sched_utc") < brt_wall_to_utc(2026, 11, 1))
    )
    holdout_sched = sched_all.filter(
        (pl.col("dep_sched_utc") >= brt_wall_to_utc(2026, 1, 1))
        & (pl.col("dep_sched_utc") < brt_wall_to_utc(2026, 11, 1))
    )

    # Perturb EVERY delay, arrival, cancellation, and METAR after 2026-06-01 BRT
    # AND inject post-holdout Nov 2026 METAR observations.
    pivot_utc = brt_wall_to_utc(2026, 6, 1, 0, 0)
    perturbed_holdout_clean = holdout_clean.with_columns(
        pl.when(pl.col("dep_sched_utc") >= pivot_utc)
        .then(pl.lit(2400, dtype=pl.Int64))
        .otherwise(pl.col("arr_delay_min"))
        .alias("arr_delay_min"),
        pl.when(pl.col("dep_sched_utc") >= pivot_utc)
        .then(pl.lit(2400, dtype=pl.Int64))
        .otherwise(pl.col("dep_delay_min"))
        .alias("dep_delay_min"),
    )
    perturbed_holdout_sched = holdout_sched.with_columns(
        pl.when(pl.col("dep_sched_utc") >= pivot_utc)
        .then(pl.lit(True))
        .otherwise(pl.col("is_cancelled"))
        .alias("is_cancelled"),
    )
    post_holdout_metar = metar_all.head(2).with_columns(
        pl.lit(brt_wall_to_utc(2026, 11, 5, 12, 0))
        .cast(pl.Datetime("us", "UTC"))
        .alias("valid_utc"),
        pl.lit(0.01).alias("visibility_sm"),
    )
    perturbed_metar = pl.concat(
        [
            metar_all.with_columns(
                pl.when(pl.col("valid_utc") >= pivot_utc)
                .then(pl.lit(0.05))
                .otherwise(pl.col("visibility_sm"))
                .alias("visibility_sm")
            ),
            post_holdout_metar,
        ],
        how="vertical",
    )

    bundle = _build_synthetic_champion_bundle(seed=55)
    v_info = RegisteredModelVersionInfo(
        model_name="flight-disruption-t2h-synth",
        version="1",
        run_id="run-synth-1",
        source="models:/m-synth",
        aliases=("champion",),
        tags={},
        current_stage="None",
        model_uri="models:/flight-disruption-t2h-synth@champion",
    )
    loaded_champion = LoadedChampionArtifact(
        bundle=bundle,
        version_info=v_info,
        loaded_uri=v_info.model_uri,
    )
    policy = load_versioned_threshold_policy(REAL_POLICY_PATH)
    manifest_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)
    git_lineage = resolve_git_lineage(REPO_ROOT)

    rep_base = evaluate_blind_holdout_frames(
        dev_clean=dev_clean,
        holdout_clean=holdout_clean,
        dev_scheduled=dev_sched,
        holdout_scheduled=holdout_sched,
        metar_df=metar_all,
        aerodromes_df=aero_df,
        holidays_df=hol_df,
        loaded_champion=loaded_champion,
        threshold_policy=policy,
        data_manifest_lineage=manifest_lineage,
        git_lineage=git_lineage,
        causal_prior_train_prevalence=0.031,
        cal_2025_prevalence=0.028,
        confirm_final_evaluation=True,
        evaluated_at_utc="2026-12-30T12:00:00+00:00",
        chunk_size=16,
        num_threads=1,
    )
    rep_pert = evaluate_blind_holdout_frames(
        dev_clean=dev_clean,
        holdout_clean=perturbed_holdout_clean,
        dev_scheduled=dev_sched,
        holdout_scheduled=perturbed_holdout_sched,
        metar_df=perturbed_metar,
        aerodromes_df=aero_df,
        holidays_df=hol_df,
        loaded_champion=loaded_champion,
        threshold_policy=policy,
        data_manifest_lineage=manifest_lineage,
        git_lineage=git_lineage,
        causal_prior_train_prevalence=0.031,
        cal_2025_prevalence=0.028,
        confirm_final_evaluation=True,
        evaluated_at_utc="2026-12-30T12:00:00+00:00",
        chunk_size=16,
        num_threads=1,
    )

    # Every pre-June 2026 month (2026-01 and 2026-04) MUST be bit-for-bit identical!
    base_by_month = {
        m.slice_id: m.to_dict(include_calibration_curves=True) for m in rep_base.monthly
    }
    pert_by_month = {
        m.slice_id: m.to_dict(include_calibration_curves=True) for m in rep_pert.monthly
    }
    for earlier_month in ("2026-01", "2026-04"):
        assert base_by_month[earlier_month] == pert_by_month[earlier_month]

    # Confirm post-June perturbation actually took effect on 2026-06/09/10.
    assert base_by_month["2026-06"] != pert_by_month["2026-06"]


@pytest.mark.leakage
def test_silent_post_holdout_threshold_or_feature_mutation_under_same_version_is_rejected(
    tmp_path: Path,
) -> None:
    bundle = _build_synthetic_champion_bundle(seed=71)
    v_info = RegisteredModelVersionInfo(
        model_name="flight-disruption-t2h-synth",
        version="1",
        run_id="run-v1",
        source="models:/m-v1",
        aliases=("champion",),
        tags={},
        current_stage="None",
        model_uri="models:/flight-disruption-t2h-synth@champion",
    )
    policy = load_versioned_threshold_policy(REAL_POLICY_PATH)
    manifest_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)

    # Create a prior ledger recording champion v1 with the original policy SHA-256.
    ledger_path = tmp_path / "holdout_ledger.json"
    ledger_payload = {
        "evaluation_history": [
            {
                "champion_model_name": v_info.model_name,
                "champion_run_id": v_info.run_id,
                "champion_version": "1",
                "data_manifest_sha256": manifest_lineage.manifest_sha256,
                "evaluated_at_utc": "2026-12-30T10:00:00+00:00",
                "feature_registry_schema_hash": bundle.metadata.feature_registry_schema_hash,
                "feature_registry_version": bundle.metadata.feature_registry_version,
                "holdout_blind_status": "blind_first_evaluation",
                "is_holdout_still_blind": True,
                "is_rerun": False,
                "mlflow_run_id": "mlflow-run-1",
                "run_sequence_for_version": 1,
                "threshold_policy_sha256": policy.canonical_sha256(),
                "threshold_policy_version": policy.policy_version,
            }
        ]
    }
    ledger_path.write_text(json.dumps(ledger_payload, indent=2), encoding="utf-8")

    # 1. Mutate threshold policy without bumping champion version -> HoldoutFirewallError!
    raw_policy: dict[str, Any] = copy.deepcopy(policy.to_dict())
    raw_policy["levels"]["routine"]["cost_fn"] = 5.0
    raw_policy["levels"]["routine"]["threshold"] = 1.0 / 6.0
    raw_policy["levels"]["routine"]["sensitivity_candidates"][1]["is_selected"] = False
    raw_policy["levels"]["routine"]["sensitivity_candidates"][2]["is_selected"] = True
    mutated_policy = VersionedThresholdPolicy.from_dict(raw_policy)
    assert mutated_policy.canonical_sha256() != policy.canonical_sha256()

    with pytest.raises(HoldoutFirewallError, match="Decision threshold policy changed"):
        inspect_prior_holdout_evaluations(
            model_name=v_info.model_name,
            version_info=v_info,
            bundle=bundle,
            threshold_policy=mutated_policy,
            existing_report_path=ledger_path,
        )

    # 2. Mutate feature registry schema hash under same version -> HoldoutFirewallError!
    mutated_feature_ledger = copy.deepcopy(ledger_payload)
    mutated_feature_ledger["evaluation_history"][0]["feature_registry_schema_hash"] = "f" * 64
    mutated_feat_path = tmp_path / "mutated_feat_ledger.json"
    mutated_feat_path.write_text(json.dumps(mutated_feature_ledger, indent=2), encoding="utf-8")

    with pytest.raises(HoldoutFirewallError, match="Feature registry hash changed"):
        inspect_prior_holdout_evaluations(
            model_name=v_info.model_name,
            version_info=v_info,
            bundle=bundle,
            threshold_policy=policy,
            existing_report_path=mutated_feat_path,
        )


@pytest.mark.leakage
def test_holdout_evaluation_rejects_out_of_window_rows_and_dev_overlap(tmp_path: Path) -> None:
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)

    clean_all = pl.read_parquet(interim_dir / VRA_CLEAN_FILENAME)
    sched_all = pl.read_parquet(interim_dir / VRA_SCHEDULED_FILENAME)
    metar_all = pl.read_parquet(interim_dir / METAR_BR_FILENAME)
    aero_df = pl.read_parquet(interim_dir / AERODROMES_BR_FILENAME)
    hol_df = pl.read_parquet(interim_dir / HOLIDAYS_BR_FILENAME)

    dev_clean = load_development_splits(clean_all).development_df
    dev_sched = sched_all.filter(pl.col("dep_sched_utc") < brt_wall_to_utc(2026, 1, 1))
    holdout_sched = sched_all.filter(
        (pl.col("dep_sched_utc") >= brt_wall_to_utc(2026, 1, 1))
        & (pl.col("dep_sched_utc") < brt_wall_to_utc(2026, 11, 1))
    )
    # Include the out-of-scope 2026-11-01 flight inside holdout_clean!
    bad_holdout_clean = clean_all.filter(pl.col("dep_sched_utc") >= brt_wall_to_utc(2026, 1, 1))

    bundle = _build_synthetic_champion_bundle(seed=66)
    v_info = RegisteredModelVersionInfo(
        model_name="flight-disruption-t2h-synth",
        version="1",
        run_id="run-1",
        source="models:/m-1",
        aliases=("champion",),
        tags={},
        current_stage="None",
        model_uri="models:/flight-disruption-t2h-synth@champion",
    )
    loaded_champion = LoadedChampionArtifact(
        bundle=bundle,
        version_info=v_info,
        loaded_uri=v_info.model_uri,
    )
    policy = load_versioned_threshold_policy(REAL_POLICY_PATH)
    manifest_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)
    git_lineage = resolve_git_lineage(REPO_ROOT)

    with pytest.raises(SplitLeakageError, match="outside"):
        evaluate_blind_holdout_frames(
            dev_clean=dev_clean,
            holdout_clean=bad_holdout_clean,
            dev_scheduled=dev_sched,
            holdout_scheduled=holdout_sched,
            metar_df=metar_all,
            aerodromes_df=aero_df,
            holidays_df=hol_df,
            loaded_champion=loaded_champion,
            threshold_policy=policy,
            data_manifest_lineage=manifest_lineage,
            git_lineage=git_lineage,
            causal_prior_train_prevalence=0.031,
            cal_2025_prevalence=0.028,
            confirm_final_evaluation=True,
        )

    # Overlapping flight_key between dev_clean and holdout_clean -> SplitLeakageError!
    good_holdout_clean = clean_all.filter(
        (pl.col("dep_sched_utc") >= brt_wall_to_utc(2026, 1, 1))
        & (pl.col("dep_sched_utc") < brt_wall_to_utc(2026, 11, 1))
    )
    dup_key = good_holdout_clean["flight_key"][0]
    overlapping_dev = pl.concat(
        [
            dev_clean,
            good_holdout_clean.head(1).with_columns(
                pl.lit(dup_key).alias("flight_key"),
                (pl.col("dep_sched_utc") - timedelta(days=365)).alias("dep_sched_utc"),
            ),
        ],
        how="vertical",
    )
    with pytest.raises(SplitLeakageError, match="duplicate flight_key"):
        evaluate_blind_holdout_frames(
            dev_clean=overlapping_dev,
            holdout_clean=good_holdout_clean,
            dev_scheduled=dev_sched,
            holdout_scheduled=holdout_sched,
            metar_df=metar_all,
            aerodromes_df=aero_df,
            holidays_df=hol_df,
            loaded_champion=loaded_champion,
            threshold_policy=policy,
            data_manifest_lineage=manifest_lineage,
            git_lineage=git_lineage,
            causal_prior_train_prevalence=0.031,
            cal_2025_prevalence=0.028,
            confirm_final_evaluation=True,
        )


@pytest.mark.leakage
def test_holdout_evaluation_module_static_ast_isolation() -> None:
    """Assert holdout_evaluation.py never imports training/tuning modules or load_holdout_split."""
    source = HOLDOUT_EVAL_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(HOLDOUT_EVAL_MODULE_PATH))

    forbidden_eval_modules = {
        "ablation",
        "calibration",
        "champion_promotion",
        "rolling_origin",
        "threshold_tuning",
    }

    rel_parts = [
        p.lower()
        for p in HOLDOUT_EVAL_MODULE_PATH.relative_to(REPO_ROOT / "src").with_suffix("").parts
    ]
    for seg in rel_parts:
        assert seg not in FORBIDDEN_CALLER_MODULE_SEGMENTS

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            lower_fn = node.name.lower()
            for prefix in FORBIDDEN_CALLER_FUNCTION_PREFIXES:
                assert lower_fn != prefix, (
                    f"holdout_evaluation.py defines forbidden function name {node.name!r}"
                )
                assert not lower_fn.startswith(f"{prefix}_"), (
                    f"holdout_evaluation.py defines forbidden function name {node.name!r}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imported_names = {alias.name for alias in node.names}
            assert "load_holdout_split" not in imported_names
            for bad_mod in forbidden_eval_modules:
                assert f"evaluation.{bad_mod}" not in mod, (
                    f"holdout_evaluation.py must not import {mod!r}"
                )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                for bad_mod in forbidden_eval_modules:
                    assert f"evaluation.{bad_mod}" not in alias.name
