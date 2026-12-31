"""Anti-leakage, temporal purge, lookahead invariance, and offline MLflow tests for M1-10."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from flight_ml.domain import (
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    InvalidSnapshotError,
    SplitLeakageError,
    brt_wall_to_utc,
    build_2025_rolling_origin_fold_specs,
)
from flight_ml.infrastructure.data.manifest import (
    SOURCE_ANAC_VRA,
    SOURCE_IEM_ASOS_METAR,
    SOURCE_OURAIRPORTS,
    compute_sha256,
)
from flight_ml.infrastructure.evaluation.ablation import (
    DEFAULT_STEP3_CONFIG_REL_PATH,
    load_step3_model_config,
)
from flight_ml.infrastructure.evaluation.calibration import (
    CALIBRATOR_METHODS,
    CalibratorMethod,
    load_and_validate_oof_predictions,
    run_walk_forward_calibration_study,
    stable_sigmoid,
)
from flight_ml.infrastructure.evaluation.cli import main as eval_cli_main
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker

REPO_ROOT = Path(__file__).resolve().parents[2]


def _build_synthetic_2025_oof(
    *,
    seed: int = 42,
    inject_boundary_purges: bool = False,
    truncate_fold_labels: bool = False,
) -> pl.DataFrame:
    """Create a realistic 12-month 2025 synthetic OOF DataFrame with BRT dates & timestamps."""
    rng = np.random.default_rng(seed)
    fold_specs = build_2025_rolling_origin_fold_specs()

    keys: list[str] = []
    fold_indices: list[int] = []
    fold_labels: list[str] = []
    dep_utcs: list[datetime] = []
    arr_utcs: list[datetime] = []
    dep_dates: list[str] = []
    y_vals: list[int] = []
    raw_scores: list[float] = []
    prior_prevs: list[float] = []

    seq = 0
    for spec in fold_specs:
        month = spec.fold_index
        for k in range(40):
            seq += 1
            day = 2 + (k % 24)
            dep_utc = brt_wall_to_utc(2025, month, day, 8 + (k % 12), 15)
            score = float(rng.normal(-2.2, 1.4))
            prob_true = float(stable_sigmoid(np.array([1.1 * score + 0.25]))[0])
            y_val = 1 if (k % 6 == 0 or rng.random() < prob_true) else 0
            # Guarantee at least a few 0s and 1s per fold cleanly.
            if k in (0, 1, 2):
                y_val = 1
                score = abs(score) + 0.5
            elif k in (3, 4, 5):
                y_val = 0
                score = -abs(score) - 1.5
            arr_delay = 90 if y_val == 1 else 5
            keys.append(f"SYN25_M{month:02d}_{seq:05d}")
            fold_indices.append(month)
            fold_labels.append("2" if truncate_fold_labels else spec.fold_label)
            dep_utcs.append(dep_utc)
            arr_utcs.append(dep_utc + timedelta(minutes=90 + arr_delay))
            dep_dates.append(f"2025-{month:02d}-{day:02d}")
            y_vals.append(y_val)
            raw_scores.append(score)
            prior_prevs.append(0.031)

        # Optionally inject BOTH a 48h departure-window flight AND a 49h/+2,880-min arrival-tail
        # flight right before the NEXT month boundary (months 1..11 -> boundaries 2..12).
        if inject_boundary_purges and month < 12:
            next_start = fold_specs[month].val_start_utc
            # 1) 48h departure-window flight (departs 24h before next_start)
            dep_p = next_start - timedelta(hours=24)
            dep_p_brt = (dep_p - timedelta(hours=3)).date().isoformat()
            keys.append(f"DEP_PURGE_BEFORE_M{month + 1:02d}")
            fold_indices.append(month)
            fold_labels.append("2" if truncate_fold_labels else spec.fold_label)
            dep_utcs.append(dep_p)
            arr_utcs.append(dep_p + timedelta(hours=1))
            dep_dates.append(dep_p_brt)
            y_vals.append(1)
            raw_scores.append(-8.0)  # extreme adversarial outlier if leaked!
            prior_prevs.append(0.031)

            # 2) +2,880-min arrival-tail flight (departs 49h before next_start, lands +1h AFTER!)
            dep_t = next_start - timedelta(hours=49)
            dep_t_brt = (dep_t - timedelta(hours=3)).date().isoformat()
            keys.append(f"ARR_TAIL_BEFORE_M{month + 1:02d}")
            fold_indices.append(month)
            fold_labels.append("2" if truncate_fold_labels else spec.fold_label)
            dep_utcs.append(dep_t)
            arr_utcs.append(next_start + timedelta(hours=1))
            dep_dates.append(dep_t_brt)
            y_vals.append(1)
            raw_scores.append(-8.0)  # extreme adversarial outlier if leaked!
            prior_prevs.append(0.031)

    raw_score_arr = np.asarray(raw_scores, dtype=np.float64)
    raw_prob_arr = stable_sigmoid(raw_score_arr)

    return pl.DataFrame(
        {
            FLIGHT_KEY_COLUMN: pl.Series(FLIGHT_KEY_COLUMN, keys, dtype=pl.String),
            "fold_index": pl.Series("fold_index", fold_indices, dtype=pl.Int16),
            "fold_label": pl.Series("fold_label", fold_labels, dtype=pl.String),
            "dep_sched_utc": pl.Series("dep_sched_utc", dep_utcs, dtype=pl.Datetime("us", "UTC")),
            "arr_act_utc": pl.Series("arr_act_utc", arr_utcs, dtype=pl.Datetime("us", "UTC")),
            "dep_date_brt": pl.Series("dep_date_brt", dep_dates, dtype=pl.String),
            "y_true": pl.Series("y_true", y_vals, dtype=pl.Int8),
            "raw_prob": pl.Series("raw_prob", raw_prob_arr, dtype=pl.Float64),
            "raw_score": pl.Series("raw_score", raw_score_arr, dtype=pl.Float64),
            "prior_train_prevalence": pl.Series(
                "prior_train_prevalence", prior_prevs, dtype=pl.Float64
            ),
        }
    )


def _write_synthetic_manifest(tmp_path: Path) -> Path:
    manifest_path = tmp_path / "data" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_file = tmp_path / "dummy.txt"
    dummy_file.write_text("synthetic-calibration-manifest\n", encoding="utf-8")
    digest = compute_sha256(dummy_file)
    payload = {
        "files": [
            {
                "relative_path": "data/raw/vra/2025/VRA_2025_01.csv",
                "retrieved_at": "2026-12-26T00:00:00+00:00",
                "sha256": digest,
                "size_bytes": 100,
                "source": SOURCE_ANAC_VRA,
                "source_url": "https://example.invalid/vra.csv",
            },
            {
                "relative_path": "data/raw/iem_asos_metar/SBGR.csv",
                "retrieved_at": "2026-12-26T00:00:00+00:00",
                "sha256": digest,
                "size_bytes": 100,
                "source": SOURCE_IEM_ASOS_METAR,
                "source_url": "https://example.invalid/metar.csv",
            },
            {
                "relative_path": "data/raw/ourairports/airports.csv",
                "retrieved_at": "2026-12-26T00:00:00+00:00",
                "sha256": digest,
                "size_bytes": 100,
                "source": SOURCE_OURAIRPORTS,
                "source_url": "https://example.invalid/airports.csv",
            },
        ],
        "holiday_calendar": {
            "country": "BR",
            "license": "MIT",
            "package": "holidays",
            "source_type": "python_package",
            "url": "https://pypi.org/project/holidays/",
            "version": "0.111",
        },
        "schema_version": 1,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path


@pytest.mark.leakage
def test_walk_forward_dual_purge_excludes_48h_departure_and_2880_min_arrival_tail() -> None:
    oof_df = _build_synthetic_2025_oof(inject_boundary_purges=True, truncate_fold_labels=True)
    model_cfg = load_step3_model_config(REPO_ROOT / DEFAULT_STEP3_CONFIG_REL_PATH)

    report = run_walk_forward_calibration_study(
        oof_df,
        model_config=model_cfg,
        repo_root=REPO_ROOT,
        tracking_uri=None,
    )

    assert report.holdout_rows_accessed == 0
    assert report.evaluated_fold_range == "2025-02..2025-12"
    assert report.evaluated_fold_count == 11

    # Fold 01 must NEVER be mixed into the M1-13 calibrated OOF handoff table.
    assert sorted(report.calibrated_oof_df["fold_index"].unique().to_list()) == list(range(2, 13))
    assert sorted(report.calibrated_oof_df["fold_label"].unique().to_list()) == [
        f"2025-{m:02d}" for m in range(2, 13)
    ]
    assert report.evaluated_rows == report.calibrated_oof_df.height
    assert report.fold1_seed_rows + report.evaluated_rows == oof_df.height

    for method in CALIBRATOR_METHODS:
        cand = report.candidates[method]
        assert len(cand.fold_records) == 11
        assert cand.hard_gates_passed is True
        prev_fit_rows = 0
        for rec in cand.fold_records:
            # Both the 48h departure-window flight AND the 49h/+2880-min arrival-tail flight
            # must be purged at EVERY monthly boundary!
            assert rec.purged_by_departure >= 1
            assert rec.purged_by_arrival_tail >= 1
            assert rec.fit_rows > prev_fit_rows
            prev_fit_rows = rec.fit_rows


@pytest.mark.leakage
def test_future_fold_perturbation_leaves_earlier_fold_calibrators_bit_identical() -> None:
    oof_orig = _build_synthetic_2025_oof(seed=99, inject_boundary_purges=True)
    # Adversarially corrupt ALL labels and raw scores in Folds >= 6 (2025-06 .. 2025-12).
    oof_perturbed = oof_orig.with_columns(
        pl.when(pl.col("fold_index") >= 6)
        .then(1 - pl.col("y_true"))
        .otherwise(pl.col("y_true"))
        .cast(pl.Int8)
        .alias("y_true"),
        pl.when(pl.col("fold_index") >= 6)
        .then(pl.col("raw_score") + 3.5)
        .otherwise(pl.col("raw_score"))
        .cast(pl.Float64)
        .alias("raw_score"),
    )
    oof_perturbed = oof_perturbed.with_columns(
        pl.Series(
            "raw_prob",
            stable_sigmoid(oof_perturbed["raw_score"].to_numpy()),
            dtype=pl.Float64,
        )
    )

    model_cfg = load_step3_model_config(REPO_ROOT / DEFAULT_STEP3_CONFIG_REL_PATH)
    rep_orig = run_walk_forward_calibration_study(
        oof_orig,
        model_config=model_cfg,
        repo_root=REPO_ROOT,
        tracking_uri=None,
    )
    rep_pert = run_walk_forward_calibration_study(
        oof_perturbed,
        model_config=model_cfg,
        repo_root=REPO_ROOT,
        tracking_uri=None,
    )

    # Folds 02..05 (strictly before the perturbation boundary Fold 06) must be bit-identical!
    for method in CALIBRATOR_METHODS:
        for idx in range(4):  # Folds 02, 03, 04, 05
            rec_a = rep_orig.candidates[method].fold_records[idx]
            rec_b = rep_pert.candidates[method].fold_records[idx]
            assert rec_a.fold_index == idx + 2
            assert rec_a.calibrator_params == rec_b.calibrator_params
            assert rec_a.metrics.brier == rec_b.metrics.brier
            assert rec_a.metrics.ece_quantile_10 == rec_b.metrics.ece_quantile_10

    early_a = rep_orig.calibrated_oof_df.filter(pl.col("fold_index") < 6)
    early_b = rep_pert.calibrated_oof_df.filter(pl.col("fold_index") < 6)
    for col in ("prob_identity", "prob_platt", "prob_isotonic"):
        np.testing.assert_array_equal(early_a[col].to_numpy(), early_b[col].to_numpy())


@pytest.mark.leakage
def test_oof_loader_rejects_2026_holdout_pre_2025_and_inconsistent_scores_fail_closed() -> None:
    base = _build_synthetic_2025_oof(seed=11, truncate_fold_labels=True)

    # Canonicalizes truncated "2" fold labels cleanly.
    validated = load_and_validate_oof_predictions(base)
    assert sorted(validated["fold_label"].unique().to_list()) == [
        f"2025-{m:02d}" for m in range(1, 13)
    ]

    # 1. Inject a 2026 holdout row -> SplitLeakageError fail-closed.
    holdout_row = pl.DataFrame(
        {
            FLIGHT_KEY_COLUMN: ["HOLDOUT_2026_LEAK"],
            "fold_index": pl.Series([12], dtype=pl.Int16),
            "fold_label": ["2025-12"],
            "dep_sched_utc": pl.Series([HOLDOUT_START_UTC], dtype=pl.Datetime("us", "UTC")),
            "arr_act_utc": pl.Series(
                [HOLDOUT_START_UTC + timedelta(hours=2)], dtype=pl.Datetime("us", "UTC")
            ),
            "dep_date_brt": ["2026-01-01"],
            "y_true": pl.Series([0], dtype=pl.Int8),
            "raw_prob": pl.Series([0.05], dtype=pl.Float64),
            "raw_score": pl.Series([float(np.log(0.05 / 0.95))], dtype=pl.Float64),
            "prior_train_prevalence": pl.Series([0.03], dtype=pl.Float64),
        }
    )
    with pytest.raises(SplitLeakageError, match="Holdout firewall violation"):
        load_and_validate_oof_predictions(pl.concat([base, holdout_row]))

    # 2. Inject a pre-2025 row -> SplitLeakageError fail-closed.
    pre_2025_row = holdout_row.with_columns(
        pl.lit("PRE_2025_LEAK").alias(FLIGHT_KEY_COLUMN),
        pl.lit(1, dtype=pl.Int16).alias("fold_index"),
        pl.lit(brt_wall_to_utc(2024, 12, 31, 23, 0))
        .cast(pl.Datetime("us", "UTC"))
        .alias("dep_sched_utc"),
        pl.lit(brt_wall_to_utc(2025, 1, 1, 1, 0))
        .cast(pl.Datetime("us", "UTC"))
        .alias("arr_act_utc"),
    )
    with pytest.raises(SplitLeakageError, match="pre-2025"):
        load_and_validate_oof_predictions(pl.concat([base, pre_2025_row]))

    # 3. Misaligned fold_index (put a January flight into fold_index=2) -> SplitLeakageError.
    bad_fold = base.with_columns(
        pl.when(pl.col(FLIGHT_KEY_COLUMN) == base[FLIGHT_KEY_COLUMN][0])
        .then(pl.lit(2, dtype=pl.Int16))
        .otherwise(pl.col("fold_index"))
        .alias("fold_index")
    )
    with pytest.raises(SplitLeakageError, match="outside"):
        load_and_validate_oof_predictions(bad_fold)

    # 4. Tampered raw_prob inconsistent with sigmoid(raw_score) -> InvalidSnapshotError.
    bad_prob = base.with_columns(pl.lit(0.5, dtype=pl.Float64).alias("raw_prob"))
    with pytest.raises(InvalidSnapshotError, match="inconsistent"):
        load_and_validate_oof_predictions(bad_prob)


@pytest.mark.leakage
def test_offline_end_to_end_cli_mlflow_logging_and_report_determinism(tmp_path: Path) -> None:
    oof_df = _build_synthetic_2025_oof(seed=77, inject_boundary_purges=True)
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    oof_path = processed_dir / "oof_step3_selected_2025.parquet"
    oof_df.write_parquet(oof_path)

    manifest_path = _write_synthetic_manifest(tmp_path)
    config_src = REPO_ROOT / DEFAULT_STEP3_CONFIG_REL_PATH
    config_dst = tmp_path / DEFAULT_STEP3_CONFIG_REL_PATH
    config_dst.parent.mkdir(parents=True, exist_ok=True)
    config_dst.write_text(config_src.read_text(encoding="utf-8"), encoding="utf-8")

    db_path = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    report_a = tmp_path / "report_a.json"
    report_b = tmp_path / "report_b.json"
    cal_cfg_a = tmp_path / "cal_cfg_a.json"
    cal_cfg_b = tmp_path / "cal_cfg_b.json"

    rc1 = eval_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "calibrate",
            "--config",
            str(config_dst),
            "--oof-parquet",
            str(oof_path),
            "--processed-dir",
            str(processed_dir),
            "--manifest",
            str(manifest_path),
            "--tracking-uri",
            tracking_uri,
            "--output-report",
            str(report_a),
            "--output-config",
            str(cal_cfg_a),
        ]
    )
    assert rc1 == 0

    rc2 = eval_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "calibrate",
            "--config",
            str(config_dst),
            "--oof-parquet",
            str(oof_path),
            "--processed-dir",
            str(processed_dir),
            "--manifest",
            str(manifest_path),
            "--no-mlflow",
            "--output-report",
            str(report_b),
            "--output-config",
            str(cal_cfg_b),
        ]
    )
    assert rc2 == 0

    # Deterministic aggregated report and frozen config must be byte-identical across runs.
    assert report_a.read_bytes() == report_b.read_bytes()
    assert cal_cfg_a.read_bytes() == cal_cfg_b.read_bytes()

    # Forward-calibrated OOF handoff contains strictly Folds 02..12 (never Fold 01).
    cal_oof = pl.read_parquet(processed_dir / "oof_step3_calibrated_2025.parquet")
    assert sorted(cal_oof["fold_index"].unique().to_list()) == list(range(2, 13))
    for col in ("prob_identity", "prob_platt", "prob_isotonic", "calibrated_prob"):
        vals = cal_oof[col].to_numpy()
        assert np.all(np.isfinite(vals))
        assert float(np.min(vals)) >= 0.0
        assert float(np.max(vals)) <= 1.0

    # Verify MLflow 3 SQLite recorded all 3 candidate runs cleanly with zero holdout access.
    tracker = Mlflow3SqliteTracker(tracking_uri, base_dir=tmp_path)
    exp = tracker.client.get_experiment_by_name("m1-10-calibration")
    assert exp is not None
    runs = tracker.client.search_runs([exp.experiment_id])
    assert len(runs) == 3
    logged_methods = {r.data.tags["calibration.method"] for r in runs}
    assert logged_methods == {m.value for m in CalibratorMethod}
    for r in runs:
        assert r.info.status == "FINISHED"
        assert r.data.params["holdout_rows_accessed"] == "0"
        assert r.data.tags["causality.holdout_rows_accessed"] == "0"
        assert r.data.metrics["pooled/holdout_rows_accessed"] == 0.0
        # Confirm per-fold history logged across Folds 02..12 (11 steps).
        history = tracker.client.get_metric_history(r.info.run_id, "fold/ece_quantile_10")
        assert sorted(m.step for m in history) == list(range(2, 13))
