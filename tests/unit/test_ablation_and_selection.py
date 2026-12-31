"""Unit tests for M1-09 target profiling, selection rules, config validation, and governance JSON.

Executes 100% offline with zero real data and outbound sockets blocked.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FeatureStep,
    InvalidFeatureParameterError,
    InvalidSnapshotError,
    PostCutoffFeatureError,
    SplitLeakageError,
    TargetName,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.evaluation.ablation import (
    DEFAULT_ABLATION_REPORT_REL_PATH,
    DEFAULT_STEP3_CONFIG_REL_PATH,
    STEP0_LAG0D_RUNG_ID,
    STEP0_LAG27D_RUNG_ID,
    STEP1_CHECKOUT_RUNG_ID,
    STEP1_LIVE_RUNG_ID,
    STEP2_RUNG_ID,
    STEP3_HYPERPARAM_CANDIDATES,
    STEP3_RUNG_ID,
    SelectionCandidateOutcome,
    Step3ModelConfig,
    build_checkout_discard_rationale,
    build_feature_subset_candidates,
    build_step1_checkout_vs_scope_summary,
    compute_target_empirical_profiles,
    evaluate_m1_step3_gates,
    load_step3_model_config,
    save_step3_model_config,
    select_best_feature_subset,
    select_best_hyperparam_candidate,
)
from flight_ml.infrastructure.evaluation.metrics import (
    CalibrationCurve,
    DailyPrecisionSummary,
    EvaluationMetricBundle,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_metric_bundle(
    *,
    roc_auc: float = 0.74,
    pr_auc: float = 0.135,
    log_loss: float = 0.114,
    brier: float = 0.0256,
    bss_causal_prior: float = 0.054,
    bss_realized: float = 0.053,
    ece_quantile_10: float = 0.0018,
    ece_uniform_10: float = 0.0013,
    precision_at_5pct_pooled: float = 0.15,
) -> EvaluationMetricBundle:
    dummy_curve = CalibrationCurve(
        strategy="quantile",
        requested_n_bins=10,
        actual_n_bins=1,
        non_empty_bins=1,
        total_count=100,
        ece=ece_quantile_10,
        mce=ece_quantile_10,
        bins=(),
    )
    dummy_uni = CalibrationCurve(
        strategy="uniform",
        requested_n_bins=10,
        actual_n_bins=1,
        non_empty_bins=1,
        total_count=100,
        ece=ece_uniform_10,
        mce=ece_uniform_10,
        bins=(),
    )
    daily = DailyPrecisionSummary(
        top_fraction=0.05,
        day_count=10,
        total_rows=100,
        total_alerts=10,
        total_hits=1,
        mean_daily_queue_size=1.0,
        unweighted_mean=0.10,
        queue_weighted_mean=0.10,
        median=0.10,
        std=0.0,
        p10=0.10,
        p90=0.10,
        min_precision=0.10,
        max_precision=0.10,
    )
    return EvaluationMetricBundle(
        row_count=100,
        positive_count=3,
        prevalence=0.03,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        pr_auc_lift=pr_auc / 0.03,
        log_loss=log_loss,
        brier=brier,
        bss_causal_prior=bss_causal_prior,
        bss_realized=bss_realized,
        ece_quantile_10=ece_quantile_10,
        mce_quantile_10=ece_quantile_10,
        ece_uniform_10=ece_uniform_10,
        mce_uniform_10=ece_uniform_10,
        top_fraction=0.05,
        top_k_count=5,
        precision_at_5pct_pooled=precision_at_5pct_pooled,
        recall_at_5pct_pooled=0.30,
        daily_precision=daily,
        calibration_curve_quantile=dummy_curve,
        calibration_curve_uniform=dummy_uni,
    )


def _make_candidate(
    candidate_id: str,
    *,
    stage: str = "hyperparams",
    feature_columns: tuple[str, ...] | None = None,
    roc_auc: float = 0.74,
    pr_auc: float = 0.135,
    log_loss: float = 0.114,
    brier: float = 0.0256,
    bss_causal_prior: float = 0.054,
    bss_realized: float = 0.053,
    ece_quantile_10: float = 0.0018,
    ece_uniform_10: float = 0.0013,
    precision_at_5pct_pooled: float = 0.15,
) -> SelectionCandidateOutcome:
    metrics = _make_metric_bundle(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        log_loss=log_loss,
        brier=brier,
        bss_causal_prior=bss_causal_prior,
        bss_realized=bss_realized,
        ece_quantile_10=ece_quantile_10,
        ece_uniform_10=ece_uniform_10,
        precision_at_5pct_pooled=precision_at_5pct_pooled,
    )
    cols = (
        feature_columns
        if feature_columns is not None
        else FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    )
    return SelectionCandidateOutcome(
        candidate_id=candidate_id,
        stage=stage,
        hypothesis="unit-test candidate",
        feature_columns=cols,
        num_boost_round=200,
        lgbm_params={"learning_rate": 0.05},
        pooled_metrics=metrics,
        fold_dispersion={},
        m1_gates=evaluate_m1_step3_gates(metrics),
        top_decile_signed_gap=-0.002,
        elapsed_seconds=1.0,
    )


@pytest.mark.unit
def test_target_empirical_profiles_exact_boundaries_and_holdout_rejection() -> None:
    # Exact boundary delays in 2025: 15, 16, 31, 32, 45, 46, 60, 61, 119, 120, 121 (11 rows)
    # plus 2 training rows in 2024 that MUST be excluded from 2025 prevalence counts.
    delays_2025 = [15, 16, 31, 32, 45, 46, 60, 61, 119, 120, 121]
    delays_2024 = [200, 300]
    all_delays = delays_2024 + delays_2025
    dep_utcs = [
        brt_wall_to_utc(2024, 6, 1, 10, 0),
        brt_wall_to_utc(2024, 7, 1, 10, 0),
        *[brt_wall_to_utc(2025, 1, 1 + i, 10, 0) for i in range(len(delays_2025))],
    ]
    targets_df = pl.DataFrame(
        {
            "dep_sched_utc": pl.Series("dep_sched_utc", dep_utcs, dtype=pl.Datetime("us", "UTC")),
            "arr_delay_min": pl.Series("arr_delay_min", all_delays, dtype=pl.Int64),
            "y_del15": pl.Series(
                "y_del15", [1 if d > 15 else 0 for d in all_delays], dtype=pl.Int8
            ),
            "y_sev45": pl.Series(
                "y_sev45", [1 if d > 45 else 0 for d in all_delays], dtype=pl.Int8
            ),
            "y_sev60": pl.Series(
                "y_sev60", [1 if d > 60 else 0 for d in all_delays], dtype=pl.Int8
            ),
        }
    )

    profiles = compute_target_empirical_profiles(targets_df)

    # y_del15 (> 15): 16, 31, 32, 45, 46, 60, 61, 119, 120, 121 -> 10/11 positives.
    # >= 120: 120, 121 -> 2/10 = 20%. [16, 31]: 16, 31 -> 2/10 = 20%.
    p15 = profiles[TargetName.Y_DEL15]
    assert p15.row_count == 11
    assert p15.positive_count == 10
    assert math.isclose(p15.prevalence, 10 / 11, abs_tol=1e-12)
    assert p15.ge_120_count == 2
    assert math.isclose(p15.p_ge_120_given_positive, 0.2, abs_tol=1e-12)
    assert p15.delay_16_to_31_count == 2
    assert p15.delay_16_to_31_share is not None
    assert math.isclose(p15.delay_16_to_31_share, 0.2, abs_tol=1e-12)

    # y_sev45 (> 45): 46, 60, 61, 119, 120, 121 -> 6/11 positives, 2/6 >= 120.
    p45 = profiles[TargetName.Y_SEV45]
    assert p45.positive_count == 6
    assert p45.ge_120_count == 2
    assert math.isclose(p45.p_ge_120_given_positive, 2 / 6, abs_tol=1e-12)
    assert p45.delay_16_to_31_share is None

    # y_sev60 (> 60, strictly NOT 60!): 61, 119, 120, 121 -> 4/11 positives, 2/4 = 50% >= 120.
    p60 = profiles[TargetName.Y_SEV60]
    assert p60.positive_count == 4
    assert p60.ge_120_count == 2
    assert math.isclose(p60.p_ge_120_given_positive, 0.5, abs_tol=1e-12)

    # Negative test: corrupt y_sev60 (treating 60 as severe) must fail closed!
    bad_y = targets_df.with_columns((pl.col("arr_delay_min") >= 60).cast(pl.Int8).alias("y_sev60"))
    with pytest.raises(InvalidSnapshotError, match="disagrees with domain rule"):
        compute_target_empirical_profiles(bad_y)

    # Adversarial test: injecting a single 2026 holdout row must fail with SplitLeakageError!
    holdout_row = targets_df.head(1).with_columns(
        pl.lit(brt_wall_to_utc(2026, 1, 1, 0, 0), dtype=pl.Datetime("us", "UTC")).alias(
            "dep_sched_utc"
        )
    )
    with pytest.raises(SplitLeakageError, match="2026 holdout"):
        compute_target_empirical_profiles(pl.concat([targets_df, holdout_row], how="vertical"))


@pytest.mark.unit
def test_selection_rules_enforce_hard_m1_gates_and_parsimony() -> None:
    # 1. Candidate with better log_loss but failing ECE (> 0.002) MUST be rejected!
    h0 = _make_candidate("H0_default", log_loss=0.1140, brier=0.02564, pr_auc=0.1360)
    h_bad_ece = _make_candidate(
        "H_bad_ece",
        log_loss=0.1110,
        brier=0.02540,
        pr_auc=0.1420,
        ece_uniform_10=0.0025,  # violates <= 0.002!
    )
    h_good = _make_candidate(
        "H2_slow_shrinkage",
        log_loss=0.1125,
        brier=0.02555,
        pr_auc=0.1390,
        ece_uniform_10=0.0011,
    )
    winner, reason = select_best_hyperparam_candidate([h0, h_bad_ece, h_good])
    assert winner.candidate_id == "H2_slow_shrinkage"
    assert "H2_slow_shrinkage" in reason

    # 2. If NO candidate passes M1 gates, raise ValueError (never silently relax gates!).
    with pytest.raises(ValueError, match="No hyperparameter candidate passed"):
        select_best_hyperparam_candidate([h_bad_ece])

    # 3. Feature-subset parsimony rule:
    full_cols = FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    f0 = _make_candidate(
        "F0_full_77",
        stage="feature_subset",
        feature_columns=full_cols,
        log_loss=0.11250,
        brier=0.02555,
        pr_auc=0.1390,
        ece_quantile_10=0.0015,
    )
    # Slightly worse pruned subset (> 5e-5 log_loss degradation) -> retain F0_full_77!
    f_worse = _make_candidate(
        "F1_origin_weather_only",
        stage="feature_subset",
        feature_columns=full_cols[:68],
        log_loss=0.11310,
        brier=0.02562,
        pr_auc=0.1360,
        ece_quantile_10=0.0016,
    )
    sub_win, _ = select_best_feature_subset([f0, f_worse])
    assert sub_win.candidate_id == "F0_full_77"

    # Strictly better pruned subset -> selected!
    f_better = _make_candidate(
        "F3_pruned_low_gain",
        stage="feature_subset",
        feature_columns=full_cols[:65],
        log_loss=0.11220,
        brier=0.02550,
        pr_auc=0.1395,
        ece_quantile_10=0.0014,
    )
    sub_win_2, reason_2 = select_best_feature_subset([f0, f_worse, f_better])
    assert sub_win_2.candidate_id == "F3_pruned_low_gain"
    assert "v1.1.0" in reason_2

    # Parity pruned subset with >= 10% fewer features (<= 69 features) -> selected!
    f_parsimonious = _make_candidate(
        "F3_pruned_low_gain",
        stage="feature_subset",
        feature_columns=full_cols[:68],
        log_loss=0.11253,  # +3e-5 <= 5e-5
        brier=0.025555,  # +5e-6 <= 1e-5
        pr_auc=0.1388,  # -2e-4 >= -5e-4
        ece_quantile_10=0.0015,
    )
    sub_win_3, _ = select_best_feature_subset([f0, f_parsimonious])
    assert sub_win_3.candidate_id == "F3_pruned_low_gain"


@pytest.mark.unit
def test_feature_subset_builder_and_step3_model_config_validation(tmp_path: Path) -> None:
    assert len(STEP3_HYPERPARAM_CANDIDATES) == 7

    full_cols = FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
    gains = dict.fromkeys(full_cols, 0.02)
    # Force two non-protected features below 0.001 AND force metar_missing below 0.001
    # to prove ContextSnapshot-designated columns are ALWAYS protected from pruning.
    gains["is_codeshare"] = 0.0001
    gains["is_bridge_day_brt"] = 0.0002
    gains["metar_missing"] = 0.00001
    gains["route_cancel_rate_30d"] = 0.00001

    subsets = {
        cid: cols
        for cid, _, cols in build_feature_subset_candidates(
            full_cols,
            mean_normalized_gain=gains,
        )
    }
    assert len(subsets["F0_full_77"]) == 77
    assert len(subsets["F1_origin_weather_only"]) == 68
    assert "dest_icao" in subsets["F1_origin_weather_only"]
    assert "dest_arr_mean_delay_2h" in subsets["F1_origin_weather_only"]
    assert "dest_visibility_sm" not in subsets["F1_origin_weather_only"]
    assert len(subsets["F2_no_cancel_history"]) == 73
    assert "F3_pruned_low_gain" in subsets
    assert "is_codeshare" not in subsets["F3_pruned_low_gain"]
    assert "is_bridge_day_brt" not in subsets["F3_pruned_low_gain"]
    assert "metar_missing" in subsets["F3_pruned_low_gain"]
    assert "route_cancel_rate_30d" in subsets["F3_pruned_low_gain"]

    # Round-trip Step3ModelConfig save/load & step subsetting.
    cfg = Step3ModelConfig(
        config_id="H2_slow_shrinkage__F0_full_77",
        selected_feature_columns=full_cols,
        num_boost_round=300,
        lgbm_params={"learning_rate": 0.03, "num_leaves": 31, "lambda_l2": 5.0},
        num_threads=8,
        selection_rationale="Unit test rationale",
    )
    assert len(cfg.feature_columns_for_step(FeatureStep.STEP_1_SCHEDULE_HISTORY)) == 38
    assert len(cfg.feature_columns_for_step(FeatureStep.STEP_2_NETWORK_CASCADE)) == 58
    assert len(cfg.feature_columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)) == 77

    out_path = tmp_path / "step3_model_config.json"
    save_step3_model_config(cfg, out_path)
    reloaded = load_step3_model_config(out_path)
    assert reloaded == cfg

    # Negative config tests: forbidden feature column, peeking param, wrong registry hash.
    with pytest.raises(PostCutoffFeatureError):
        Step3ModelConfig(
            config_id="bad_feat",
            selected_feature_columns=(*full_cols[:-1], "arr_delay_min"),
        )
    with pytest.raises(ValueError, match="forbidden"):
        Step3ModelConfig(
            config_id="bad_peek",
            selected_feature_columns=full_cols,
            lgbm_params={"early_stopping_rounds": 10},
        )
    with pytest.raises(ValueError, match="registry mismatch"):
        Step3ModelConfig(
            config_id="bad_hash",
            selected_feature_columns=full_cols,
            feature_registry_schema_hash="0" * 64,
        )
    with pytest.raises(InvalidFeatureParameterError, match="retains 0 features"):
        Step3ModelConfig(
            config_id="missing_step1",
            selected_feature_columns=("orig_dep_mean_delay_2h", "origin_visibility_sm"),
        )

    assert timedelta(days=27).total_seconds() / 86_400.0 == 27.0
    assert np.isfinite(json.loads(out_path.read_text(encoding="utf-8"))["num_boost_round"])


@pytest.mark.unit
def test_committed_step3_config_and_ablation_governance_report_contracts() -> None:
    # 1. Committed frozen Step 3 configuration validates against FEATURE_REGISTRY_V1.
    cfg_path = REPO_ROOT / DEFAULT_STEP3_CONFIG_REL_PATH
    assert cfg_path.is_file(), f"Missing committed Step 3 config: {cfg_path}"
    cfg = load_step3_model_config(cfg_path)
    assert cfg.target_column is TargetName.Y_SEV60
    assert cfg.feature_registry_version == FEATURE_REGISTRY_V1.version
    assert cfg.feature_registry_schema_hash == FEATURE_REGISTRY_V1.schema_hash
    assert len(cfg.selected_feature_columns) == 77

    # 2. Committed aggregated ablation governance report (for M4-07 & docs/EVALUATION.md).
    report_path = REPO_ROOT / DEFAULT_ABLATION_REPORT_REL_PATH
    assert report_path.is_file(), f"Missing committed ablation report: {report_path}"
    raw_text = report_path.read_text(encoding="utf-8")
    payload = json.loads(raw_text)

    assert payload["schema_version"] == 1
    assert payload["holdout_rows_accessed"] == 0
    assert payload["governance_notes"]["contains_row_level_data"] is False
    assert payload["governance_notes"]["dual_step1_persisted"] == [
        STEP1_CHECKOUT_RUNG_ID,
        STEP1_LIVE_RUNG_ID,
    ]
    assert payload["ablation_rung_ids"] == [
        STEP0_LAG27D_RUNG_ID,
        STEP0_LAG0D_RUNG_ID,
        STEP1_CHECKOUT_RUNG_ID,
        STEP1_LIVE_RUNG_ID,
        STEP2_RUNG_ID,
        STEP3_RUNG_ID,
    ]

    # Zero row-level keys or volatile run identifiers in committed JSON.
    assert "flight_key" not in raw_text
    assert "mlflow_run" not in raw_text
    assert "train_seconds" not in raw_text

    # Target comparison contains all three domain targets.
    targets = {entry["target_column"]: entry for entry in payload["target_comparison"]}
    assert set(targets.keys()) == {"y_del15", "y_sev45", "y_sev60"}
    assert targets["y_sev60"]["empirical_profile"]["p_ge_120_given_positive"] > 0.30
    assert targets["y_sev45"]["empirical_profile"]["p_ge_120_given_positive"] > 0.20
    assert targets["y_del15"]["empirical_profile"]["delay_16_to_31_share"] > 0.45

    # MILESTONES.md M1 Step 3 gates all pass.
    step3_cmp = payload["reference_comparisons"]["step3_vs_scope_and_milestones"]
    assert step3_cmp["milestone_m1_gates"]["all_passed"] is True

    # Deterministic rationale matches helper output identically.
    by_id = {entry["rung_id"]: entry for entry in payload["ablation_ladder"]}
    s1_entry = by_id[STEP1_CHECKOUT_RUNG_ID]
    expected_s1_cmp = build_step1_checkout_vs_scope_summary(
        pooled_metrics=s1_entry["pooled_metrics"],
        per_fold=s1_entry["per_fold"],
    )
    assert payload["reference_comparisons"]["step1_checkout_vs_scope"] == expected_s1_cmp
    assert payload["governance_notes"]["checkout_model_discard_rationale"] == (
        build_checkout_discard_rationale(expected_s1_cmp, step3_cmp)
    )


@pytest.mark.unit
def test_mlflow_tracking_imports_cleanly_in_fresh_interpreter_without_circular_import() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import flight_ml.infrastructure.mlops.mlflow_tracking as mt; "
                "import flight_ml.infrastructure.evaluation as ev; "
                "assert hasattr(mt, 'Mlflow3SqliteTracker'); "
                "assert hasattr(ev, 'Step3ModelConfig')"
            ),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
