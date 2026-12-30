"""Offline unit tests for MLflow 3 local SQLite tracking, lineage hashes, and run lifecycle.

All tests run under ``@pytest.mark.unit`` with outbound sockets blocked by
``tests/conftest.py`` and ``MLFLOW_TRUNCATE_LONG_VALUES=false``, proving 100%
offline operation and zero silent parameter/tag truncation.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FeatureStep,
    InvalidFeatureParameterError,
    PostCutoffFeatureError,
    SplitLeakageError,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.manifest import (
    DEFAULT_MANIFEST_REL_PATH,
    DataManifestError,
)
from flight_ml.infrastructure.evaluation.metrics import evaluate_binary_predictions
from flight_ml.infrastructure.mlops.lineage import (
    build_feature_list_lineage,
    load_data_manifest_lineage,
    resolve_git_lineage,
    verify_feature_matrix_manifest,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import (
    DEFAULT_SQLITE_TRACKING_URI,
    Mlflow3SqliteTracker,
    RollingOriginFoldLogRecord,
    log_rolling_origin_run,
    resolve_default_tracking_uri,
    resolve_sqlite_backend,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_MANIFEST_PATH = REPO_ROOT / DEFAULT_MANIFEST_REL_PATH


def _write_synthetic_manifest(path: Path, *, n_files: int = 12) -> Path:
    files: list[dict[str, Any]] = [
        {
            "relative_path": "data/raw/ourairports/airports.csv",
            "retrieved_at": "2026-12-22T00:00:00+00:00",
            "sha256": "a" * 64,
            "size_bytes": 1234,
            "source": "ourairports",
            "source_url": "https://example.test/airports.csv",
        }
    ]
    for idx in range(1, n_files):
        source = "anac_vra" if idx % 2 == 0 else "iem_asos_metar"
        rel = (
            f"data/raw/vra/2025/VRA_2025_{idx:02d}.csv"
            if source == "anac_vra"
            else f"data/raw/iem_asos_metar/SB{idx:02d}.csv"
        )
        files.append(
            {
                "relative_path": rel,
                "retrieved_at": "2026-12-22T00:00:00+00:00",
                "sha256": f"{idx:064x}",
                "size_bytes": 1000 + idx,
                "source": source,
                "source_url": f"https://example.test/{idx}",
            }
        )
    payload = {
        "files": files,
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


@pytest.mark.unit
def test_resolve_sqlite_backend_handles_relative_absolute_and_rejects_invalid(
    tmp_path: Path,
) -> None:
    # 1. Relative URI creates nested parent dirs and explicit local artifact root URI.
    rel_backend = resolve_sqlite_backend("sqlite:///nested/mlflow.db", base_dir=tmp_path)
    expected_db = (tmp_path / "nested" / "mlflow.db").resolve()
    expected_artifacts = (tmp_path / "nested" / "mlartifacts").resolve()
    assert rel_backend.sqlite_path == expected_db
    assert rel_backend.tracking_uri == f"sqlite:///{expected_db.as_posix()}"
    assert rel_backend.registry_uri == rel_backend.tracking_uri
    assert rel_backend.artifact_root == expected_artifacts
    assert rel_backend.artifact_location_uri == expected_artifacts.as_uri()
    assert expected_db.parent.is_dir()
    assert expected_artifacts.is_dir()

    # 2. Absolute SQLite URI (four slashes on POSIX).
    abs_db = (tmp_path / "abs_store" / "track.db").resolve()
    abs_artifacts = (tmp_path / "custom_artifacts").resolve()
    abs_backend = resolve_sqlite_backend(
        f"sqlite:///{abs_db.as_posix()}",
        artifact_root=abs_artifacts,
    )
    assert abs_backend.sqlite_path == abs_db
    assert abs_backend.tracking_uri == f"sqlite:///{abs_db.as_posix()}"
    assert abs_backend.artifact_root == abs_artifacts
    assert abs_backend.artifact_location_uri == abs_artifacts.as_uri()

    # 3. Reject non-SQLite URIs, :memory:, and malformed paths.
    for bad_uri, pattern in (
        ("", "non-empty"),
        ("file:///tmp/mlruns", "SQLite"),
        ("http://localhost:5000", "SQLite"),
        ("postgresql://user:pass@localhost/mlflow", "SQLite"),
        ("sqlite:///:memory:", "In-memory"),
        ("sqlite:////tmp/mlflow.db?mode=memory", "In-memory"),
        ("sqlite://host/mlflow.db", "empty netloc"),
        ("sqlite:///", "missing a database path"),
    ):
        with pytest.raises(ValueError, match=pattern):
            resolve_sqlite_backend(bad_uri, base_dir=tmp_path)


@pytest.mark.unit
def test_resolve_default_tracking_uri_aligns_with_env_and_dotenv(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("MLFLOW_TRACKING_URI=sqlite:///from_dotenv.db\n", encoding="utf-8")

    assert resolve_default_tracking_uri(repo_root=tmp_path, environ={}) == (
        "sqlite:///from_dotenv.db"
    )
    assert (
        resolve_default_tracking_uri(
            repo_root=tmp_path,
            environ={"MLFLOW_TRACKING_URI": "sqlite:///from_env.db"},
        )
        == "sqlite:///from_env.db"
    )
    assert resolve_default_tracking_uri(repo_root=tmp_path / "no_env", environ={}) == (
        DEFAULT_SQLITE_TRACKING_URI
    )


@pytest.mark.unit
def test_data_manifest_feature_list_and_git_lineage_extraction(tmp_path: Path) -> None:
    # 1. Real committed data/manifest.json (140+ files -> zero truncation check).
    real_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)
    assert real_lineage.files_count > 50
    assert real_lineage.vra_files_count == 46
    assert real_lineage.ourairports_files_count == 1
    assert real_lineage.metar_files_count >= 1
    assert len(real_lineage.manifest_sha256) == 64
    tags = real_lineage.to_tags()
    assert all(len(v) <= 64 for v in tags.values())
    artifact = real_lineage.to_artifact_dict()
    assert len(artifact["files"]) == real_lineage.files_count
    assert artifact["holiday_calendar"]["package"] == "holidays"
    assert artifact["holiday_calendar"]["country"] == "BR"

    # 2. Missing manifest fails fast.
    with pytest.raises(DataManifestError, match="Manifest file not found"):
        load_data_manifest_lineage(tmp_path / "missing_manifest.json")

    # 3. Feature list lineage rejects forbidden/helper columns and join key.
    feat_lineage = build_feature_list_lineage(
        FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR),
        step=FeatureStep.STEP_3_WEATHER_METAR,
    )
    assert len(feat_lineage.feature_columns) == FEATURE_REGISTRY_V1.total_feature_count
    assert len(feat_lineage.categorical_columns) == 4
    with pytest.raises(PostCutoffFeatureError):
        build_feature_list_lineage(
            ["airline_icao", "arr_delay_min"], step=FeatureStep.STEP_3_WEATHER_METAR
        )
    with pytest.raises(InvalidFeatureParameterError):
        build_feature_list_lineage(["flight_key"], step=FeatureStep.STEP_1_SCHEDULE_HISTORY)

    # 4. Git lineage works on repo root and degrades safely to 'unknown' outside Git.
    repo_git = resolve_git_lineage(REPO_ROOT)
    assert repo_git.commit != "unknown"
    assert len(repo_git.commit) == 40
    outside_git = resolve_git_lineage(tmp_path)
    assert outside_git.commit == "unknown"
    assert outside_git.dirty == "unknown"


@pytest.mark.unit
def test_verify_feature_matrix_manifest_catches_leakage_and_staleness(tmp_path: Path) -> None:
    base_payload = {
        "bridge_matrix": {"content_sha256": "b" * 64},
        "data_manifest_sha256": "d" * 64,
        "feature_registry_schema_hash": FEATURE_REGISTRY_V1.schema_hash,
        "feature_registry_version": FEATURE_REGISTRY_V1.version,
        "forbidden_columns_in_feature_matrices": 0,
        "holdout_rows_accessed": 0,
        "initial_train_arrival_leaks": 0,
        "targets_table": {"content_sha256": "t" * 64},
        "train_matrix": {"content_sha256": "1" * 64},
        "val_2025_matrix": {"content_sha256": "2" * 64},
    }
    manifest_path = tmp_path / "feature_matrix_manifest.json"
    manifest_path.write_text(json.dumps(base_payload), encoding="utf-8")

    ok = verify_feature_matrix_manifest(
        manifest_path,
        expected_data_manifest_sha256="d" * 64,
    )
    assert ok.holdout_rows_accessed == 0
    assert ok.train_content_sha256 == "1" * 64

    # Non-zero holdout_rows_accessed -> SplitLeakageError.
    bad_holdout = {**base_payload, "holdout_rows_accessed": 1}
    manifest_path.write_text(json.dumps(bad_holdout), encoding="utf-8")
    with pytest.raises(SplitLeakageError, match="holdout_rows_accessed=1"):
        verify_feature_matrix_manifest(manifest_path, expected_data_manifest_sha256="d" * 64)

    # Stale data_manifest_sha256 -> ValueError.
    manifest_path.write_text(json.dumps(base_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Stale feature matrices"):
        verify_feature_matrix_manifest(manifest_path, expected_data_manifest_sha256="e" * 64)

    # Stale feature_registry_schema_hash -> ValueError.
    bad_reg = {**base_payload, "feature_registry_schema_hash": "0" * 64}
    manifest_path.write_text(json.dumps(bad_reg), encoding="utf-8")
    with pytest.raises(ValueError, match="Stale feature matrices"):
        verify_feature_matrix_manifest(manifest_path, expected_data_manifest_sha256="d" * 64)


@pytest.mark.unit
def test_mlflow3_sqlite_tracker_offline_decoupled_logging_and_failure_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Poison MLFLOW_REGISTRY_URI to prove Mlflow3SqliteTracker passes registry_uri explicitly.
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "file:///poisoned/nonexistent_registry")

    db_uri = "sqlite:///mlops_test/mlflow.db"
    tracker = Mlflow3SqliteTracker(db_uri, base_dir=tmp_path)
    assert tracker.mlflow_version.startswith("3.")
    assert tracker.backend.sqlite_path == (tmp_path / "mlops_test" / "mlflow.db").resolve()

    # 1. Active experiment reuse + FAILED termination on exception inside start_run().
    with (
        pytest.raises(RuntimeError, match="simulated crash"),
        tracker.start_run("unit-test-exp", run_name="failing-run") as (_, failed_run_id),
    ):
        raise RuntimeError("simulated crash")

    failed_run = tracker.client.get_run(failed_run_id)
    assert failed_run.info.status == "FAILED"

    exp_id_1 = tracker.ensure_experiment("unit-test-exp")
    exp_id_2 = tracker.ensure_experiment("unit-test-exp")
    assert exp_id_1 == exp_id_2

    # 2. Full decoupled logging using real committed data/manifest.json (140+ files!)
    #    proving zero truncation even under MLFLOW_TRUNCATE_LONG_VALUES=false!
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0] * 2, dtype=np.int8)
    p = np.array([0.8, 0.2, 0.7, 0.1, 0.15, 0.05, 0.08, 0.04, 0.03, 0.02] * 2, dtype=np.float64)
    days = [date(2025, 1, 5)] * 10 + [date(2025, 1, 6)] * 10
    keys = [f"S0_{i:03d}" for i in range(20)]

    fold_bundle = evaluate_binary_predictions(
        y,
        p,
        causal_reference_prevalence=0.22,
        brt_dates=days,
        tie_breaker_keys=keys,
    )
    fold_records = [
        RollingOriginFoldLogRecord(
            fold_index=m,
            fold_label=f"2025-{m:02d}",
            train_start_utc=brt_wall_to_utc(2023, 1, 1).isoformat(),
            departure_cutoff_utc=brt_wall_to_utc(2025, m, 1).isoformat(),
            arrival_completion_cutoff_utc=brt_wall_to_utc(2025, m, 1).isoformat(),
            val_start_utc=brt_wall_to_utc(2025, m, 1).isoformat(),
            val_end_utc=brt_wall_to_utc(2025, m, 28).isoformat(),
            train_rows=100 + m * 10,
            purged_by_departure=2,
            purged_by_arrival_tail=1,
            train_prevalence=0.22,
            train_seconds=0.05,
            metrics=fold_bundle,
        )
        for m in range(1, 4)
    ]

    manifest_lineage = load_data_manifest_lineage(REAL_MANIFEST_PATH)
    feature_lineage = build_feature_list_lineage(
        ["route_sev60_rate_30d", "airline_sev60_rate_30d"],
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
    )
    git_lineage = resolve_git_lineage(tmp_path)

    logged = log_rolling_origin_run(
        tracker=tracker,
        experiment_name="unit-test-exp",
        run_name="step0-baseline-smoke",
        model_family="step0_causal_historical_rate",
        target_column="y_sev60",
        params={"blend_weight_route": 0.5, "seed": 20261226},
        fold_records=fold_records,
        pooled_metrics=fold_bundle,
        feature_lineage=feature_lineage,
        data_manifest_lineage=manifest_lineage,
        git_lineage=git_lineage,
        extra_tags={"run_purpose": "unit_test_step0"},
        holdout_rows_accessed=0,
    )

    assert logged.experiment_id == exp_id_1
    run_data = tracker.client.get_run(logged.run_id)
    assert run_data.info.status == "FINISHED"
    assert run_data.data.params["model_family"] == "step0_causal_historical_rate"
    assert run_data.data.params["metric_ece_primary_strategy"] == "quantile"
    assert run_data.data.params["metric_bss_primary_reference"] == "causal_prior_train_prevalence"
    assert run_data.data.params["holdout_rows_accessed"] == "0"
    assert run_data.data.tags["mlops.backend_type"] == "sqlite"
    assert run_data.data.tags["mlops.dvc_used"] == "false"
    assert run_data.data.tags["lineage.data_manifest_sha256"] == manifest_lineage.manifest_sha256
    assert run_data.data.tags["lineage.git_commit"] == "unknown"
    assert run_data.data.tags["run_purpose"] == "unit_test_step0"

    # Per-fold metric history recorded at step=1,2,3.
    hist = tracker.client.get_metric_history(logged.run_id, "fold/roc_auc")
    assert [m.step for m in hist] == [1, 2, 3]
    assert "pooled/roc_auc" in run_data.data.metrics
    assert "pooled/ece_quantile_10" in run_data.data.metrics
    assert "pooled/ece_uniform_10" in run_data.data.metrics
    assert "pooled/precision_at_5pct_daily_weighted" in run_data.data.metrics
    assert "fold_summary/roc_auc_mean" in run_data.data.metrics

    # Read back all 7 JSON artifacts from local artifact store and verify zero truncation.
    artifact_dir = Path(tracker.client.download_artifacts(logged.run_id, ""))
    assert str(artifact_dir).startswith(str(tmp_path.resolve()))

    for rel_artifact in logged.artifact_files:
        assert (artifact_dir / rel_artifact).is_file(), f"Missing artifact: {rel_artifact}"

    logged_hashes = json.loads(
        (artifact_dir / "lineage/data_manifest_hashes.json").read_text(encoding="utf-8")
    )
    assert logged_hashes["manifest_sha256"] == manifest_lineage.manifest_sha256
    assert len(logged_hashes["files"]) == manifest_lineage.files_count
    assert logged_hashes["holiday_calendar"]["package"] == "holidays"

    logged_features = json.loads(
        (artifact_dir / "lineage/feature_list.json").read_text(encoding="utf-8")
    )
    assert logged_features["feature_columns"] == [
        "route_sev60_rate_30d",
        "airline_sev60_rate_30d",
    ]

    logged_q_curve = json.loads(
        (artifact_dir / "calibration/raw_calibration_curve_pooled_quantile.json").read_text(
            encoding="utf-8"
        )
    )
    assert logged_q_curve["strategy"] == "quantile"
    assert logged_q_curve["requested_n_bins"] == 10

    logged_u_curve = json.loads(
        (artifact_dir / "calibration/raw_calibration_curve_pooled_uniform.json").read_text(
            encoding="utf-8"
        )
    )
    assert logged_u_curve["strategy"] == "uniform"
    assert logged_u_curve["actual_n_bins"] == 10
