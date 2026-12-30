"""Unit, monotonicity, serialization parity, and selection-rule tests for M1-10 calibration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from flight_ml.domain import InvalidProbabilityError
from flight_ml.infrastructure.evaluation.calibration import (
    CALIBRATOR_METHODS,
    DEFAULT_CALIBRATION_CONFIG_REL_PATH,
    DEFAULT_CALIBRATION_REPORT_REL_PATH,
    SKLEARN_PARITY_TOLERANCE,
    CalibrationCandidateResult,
    CalibrationConfig,
    CalibratorMethod,
    RawScorePassthroughClassifier,
    ScoreCalibrator,
    compute_tail_discretization_diagnostics,
    load_calibration_config,
    save_calibration_config,
    select_calibration_method,
    stable_sigmoid,
)
from flight_ml.infrastructure.evaluation.metrics import (
    CalibrationBin,
    CalibrationCurve,
    DailyPrecisionSummary,
    EvaluationMetricBundle,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_well_behaved_calibration_data(
    *,
    n: int = 1200,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw_scores = rng.normal(-3.2, 1.3, size=n).astype(np.float64)
    # True probabilities slightly steeper than raw sigmoid so calibration has signal.
    true_probs = stable_sigmoid(1.15 * raw_scores + 0.35)
    y_true = (rng.random(n) < true_probs).astype(np.int8)
    return raw_scores, y_true


def _make_dummy_bundle(
    *,
    ece_q: float,
    ece_u: float = 0.001,
    brier: float = 0.025,
    log_loss: float = 0.113,
) -> EvaluationMetricBundle:
    dummy_bin = CalibrationBin(
        bin_index=0,
        lower_edge=0.0,
        upper_edge=1.0,
        count=100,
        fraction=1.0,
        mean_predicted_prob=0.03,
        empirical_positive_rate=0.03,
        abs_calibration_gap=0.0,
        signed_calibration_gap=0.0,
    )
    q_curve = CalibrationCurve(
        strategy="quantile",
        requested_n_bins=10,
        actual_n_bins=1,
        non_empty_bins=1,
        total_count=100,
        ece=ece_q,
        mce=ece_q,
        bins=(dummy_bin,),
    )
    u_curve = CalibrationCurve(
        strategy="uniform",
        requested_n_bins=10,
        actual_n_bins=1,
        non_empty_bins=1,
        total_count=100,
        ece=ece_u,
        mce=ece_u,
        bins=(dummy_bin,),
    )
    daily = DailyPrecisionSummary(
        top_fraction=0.05,
        day_count=10,
        total_rows=100,
        total_alerts=10,
        total_hits=2,
        mean_daily_queue_size=1.0,
        unweighted_mean=0.2,
        queue_weighted_mean=0.2,
        median=0.2,
        std=0.0,
        p10=0.2,
        p90=0.2,
        min_precision=0.2,
        max_precision=0.2,
    )
    return EvaluationMetricBundle(
        row_count=100,
        positive_count=3,
        prevalence=0.03,
        roc_auc=0.75,
        pr_auc=0.14,
        pr_auc_lift=4.67,
        log_loss=log_loss,
        brier=brier,
        bss_causal_prior=0.05,
        bss_realized=0.05,
        ece_quantile_10=ece_q,
        mce_quantile_10=ece_q,
        ece_uniform_10=ece_u,
        mce_uniform_10=ece_u,
        top_fraction=0.05,
        top_k_count=5,
        precision_at_5pct_pooled=0.15,
        recall_at_5pct_pooled=0.25,
        daily_precision=daily,
        calibration_curve_quantile=q_curve,
        calibration_curve_uniform=u_curve,
    )


def _make_dummy_candidate(
    method: CalibratorMethod,
    *,
    ece_q: float,
    brier: float,
    log_loss: float,
    hard_gates_passed: bool = True,
) -> CalibrationCandidateResult:
    bundle = _make_dummy_bundle(ece_q=ece_q, brier=brier, log_loss=log_loss)
    tail = compute_tail_discretization_diagnostics(np.linspace(0.01, 0.2, 20))
    return CalibrationCandidateResult(
        method=method,
        fold_records=(),
        pooled_metrics=bundle,
        fold_dispersion={},
        tail_diagnostics=tail,
        ex_december_metrics=bundle,
        ex_december_tail_diagnostics=tail,
        all_folds_in_bounds=hard_gates_passed,
        all_folds_monotonic=hard_gates_passed,
        pooled_in_bounds=hard_gates_passed,
        hard_gates_passed=hard_gates_passed,
        max_sklearn_parity_abs_diff=0.0,
    )


@pytest.mark.unit
@pytest.mark.parametrize("method", CALIBRATOR_METHODS)
def test_calibrators_output_bounds_and_monotonic_non_decreasing_in_raw_score(
    method: CalibratorMethod,
) -> None:
    raw_scores, y_true = _make_well_behaved_calibration_data()
    cal = ScoreCalibrator.fit_from_raw_scores(raw_scores, y_true, method=method)

    # Dense sorted grid including extreme tails, duplicates, and out-of-range scores.
    grid = np.concatenate(
        [
            np.array([-100.0, -50.0, -10.0, -10.0, 0.0, 0.0, 10.0, 50.0, 100.0]),
            np.linspace(-12.0, 8.0, 500),
        ]
    )
    grid_sorted = np.sort(grid)
    probs = cal.predict_proba(grid_sorted)

    assert np.all(np.isfinite(probs))
    assert float(np.min(probs)) >= 0.0
    assert float(np.max(probs)) <= 1.0
    assert np.all(np.diff(probs) >= 0.0), f"{method.value} violated monotonicity in raw_score"

    gate = cal.check_bounds_and_monotonicity(raw_scores)
    assert gate.passed is True
    assert gate.in_bounds is True
    assert gate.analytical_monotonic is True
    assert gate.grid_monotonic is True
    assert gate.max_negative_step == 0.0
    assert gate.failure_reason is None


@pytest.mark.unit
def test_score_calibrator_json_roundtrip_and_sklearn_frozen_estimator_parity() -> None:
    raw_scores, y_true = _make_well_behaved_calibration_data(n=1500, seed=2025)
    eval_scores = np.linspace(-8.0, 4.0, 300, dtype=np.float64)

    # Confirm RawScorePassthroughClassifier exposes decision_function only (no predict_proba).
    passthrough = RawScorePassthroughClassifier()
    assert hasattr(passthrough, "decision_function")
    assert not hasattr(passthrough, "predict_proba")

    for method in CALIBRATOR_METHODS:
        cal = ScoreCalibrator.fit_from_raw_scores(raw_scores, y_true, method=method)
        assert cal.sklearn_parity_max_abs_diff < SKLEARN_PARITY_TOLERANCE

        # Pickle-free JSON round-trip must produce bit-identical predictions.
        serialized = json.dumps(cal.to_dict(), sort_keys=True)
        restored = ScoreCalibrator.from_dict(json.loads(serialized))
        p_orig = cal.predict_proba(eval_scores)
        p_restored = restored.predict_proba(eval_scores)
        np.testing.assert_array_equal(p_orig, p_restored)

        # Direct comparison against scikit-learn CalibratedClassifierCV(FrozenEstimator).
        if method.sklearn_method is not None:
            sk_cal = CalibratedClassifierCV(
                FrozenEstimator(RawScorePassthroughClassifier()),
                method=method.sklearn_method,
                cv=2,
            )
            sk_cal.fit(raw_scores.reshape(-1, 1), y_true)
            p_sk = sk_cal.predict_proba(eval_scores.reshape(-1, 1))[:, 1]
            assert float(np.max(np.abs(p_orig - p_sk))) < SKLEARN_PARITY_TOLERANCE
        else:
            np.testing.assert_array_equal(p_orig, stable_sigmoid(eval_scores))

    # Also verify M1-12 fit_from_frozen_estimator helper with a custom 2-feature linear model.
    class _LinearLogOddsClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
        def __init__(self) -> None:
            self.classes_ = np.array([0, 1], dtype=np.int8)

        def __sklearn_is_fitted__(self) -> bool:
            return True

        def fit(self, X: Any, y: Any = None) -> _LinearLogOddsClassifier:  # noqa: N803
            del X, y
            return self

        def decision_function(self, X: Any) -> np.ndarray:  # noqa: N803
            arr = np.asarray(X, dtype=np.float64)
            return np.asarray(arr[:, 0] + 0.5 * arr[:, 1], dtype=np.float64)

        def predict(self, X: Any) -> np.ndarray:  # noqa: N803
            return (self.decision_function(X) >= 0.0).astype(np.int8)

    x_2f = np.column_stack([raw_scores, np.zeros_like(raw_scores)])
    cal_m12 = ScoreCalibrator.fit_from_frozen_estimator(
        _LinearLogOddsClassifier(),
        x_2f,
        y_true,
        method=CalibratorMethod.PLATT,
    )
    assert cal_m12.sklearn_parity_max_abs_diff < SKLEARN_PARITY_TOLERANCE
    assert cal_m12.check_bounds_and_monotonicity(raw_scores).passed is True


@pytest.mark.unit
def test_adversarial_non_monotonic_platt_and_invalid_inputs_fail_closed() -> None:
    # Adversarial inverted labels -> Platt fits platt_a > 0 (decreasing in raw_score).
    rng = np.random.default_rng(7)
    scores = rng.normal(0.0, 2.0, size=600).astype(np.float64)
    inverted_y = (rng.random(600) < stable_sigmoid(-1.8 * scores)).astype(np.int8)

    bad_platt = ScoreCalibrator.fit_from_raw_scores(
        scores,
        inverted_y,
        method=CalibratorMethod.PLATT,
    )
    assert bad_platt.platt_a is not None
    assert bad_platt.platt_a > 0.0
    assert bad_platt.is_analytically_monotonic() is False

    check = bad_platt.check_bounds_and_monotonicity(scores)
    assert check.passed is False
    assert check.analytical_monotonic is False
    assert check.grid_monotonic is False
    assert check.max_negative_step > 0.0
    assert check.failure_reason is not None
    assert "platt_a" in check.failure_reason

    # Non-finite raw scores are rejected fail-closed.
    ident = ScoreCalibrator.identity()
    for bad_arr in (np.array([0.0, np.nan]), np.array([0.0, np.inf]), np.array([-np.inf])):
        with pytest.raises(InvalidProbabilityError):
            ident.predict_proba(bad_arr)

    # Single-class targets rejected when fitting Platt/Isotonic.
    with pytest.raises(ValueError, match="at least 2 sample"):
        ScoreCalibrator.fit_from_raw_scores(
            np.linspace(-2.0, 2.0, 20),
            np.zeros(20, dtype=np.int8),
            method=CalibratorMethod.PLATT,
        )

    # Tampered JSON payloads rejected fail-closed.
    with pytest.raises(InvalidProbabilityError, match=r"\[0\.0, 1\.0\]"):
        ScoreCalibrator.from_dict(
            {
                "isotonic_x_thresholds": [-2.0, 2.0],
                "isotonic_y_thresholds": [0.1, 1.05],
                "method": "isotonic",
                "schema_version": 1,
            }
        )
    with pytest.raises(ValueError, match="sorted"):
        ScoreCalibrator.from_dict(
            {
                "isotonic_x_thresholds": [2.0, -2.0],
                "isotonic_y_thresholds": [0.1, 0.5],
                "method": "isotonic",
                "schema_version": 1,
            }
        )
    with pytest.raises(ValueError, match="schema_version"):
        ScoreCalibrator.from_dict({"method": "identity", "schema_version": 99})


@pytest.mark.unit
def test_pre_registered_selection_rule_covers_all_branches_and_identity_fallback() -> None:
    raw = _make_dummy_candidate(
        CalibratorMethod.IDENTITY, ece_q=0.0020, brier=0.02560, log_loss=0.1135
    )

    # 1. Platt wins on lower ece_quantile_10 with non-degraded Brier.
    decision_platt = select_calibration_method(
        {
            CalibratorMethod.IDENTITY: raw,
            CalibratorMethod.PLATT: _make_dummy_candidate(
                CalibratorMethod.PLATT, ece_q=0.0012, brier=0.02555, log_loss=0.1133
            ),
            CalibratorMethod.ISOTONIC: _make_dummy_candidate(
                CalibratorMethod.ISOTONIC, ece_q=0.0015, brier=0.02558, log_loss=0.1140
            ),
        }
    )
    assert decision_platt.selected_method is CalibratorMethod.PLATT
    assert decision_platt.fallback_to_identity is False

    # 2. Tie on ece_quantile_10 breaks on brier, then on log_loss.
    decision_tie_brier = select_calibration_method(
        {
            CalibratorMethod.IDENTITY: raw,
            CalibratorMethod.PLATT: _make_dummy_candidate(
                CalibratorMethod.PLATT, ece_q=0.0012, brier=0.02558, log_loss=0.1130
            ),
            CalibratorMethod.ISOTONIC: _make_dummy_candidate(
                CalibratorMethod.ISOTONIC, ece_q=0.0012, brier=0.02552, log_loss=0.1145
            ),
        }
    )
    assert decision_tie_brier.selected_method is CalibratorMethod.ISOTONIC

    decision_tie_ll = select_calibration_method(
        {
            CalibratorMethod.IDENTITY: raw,
            CalibratorMethod.PLATT: _make_dummy_candidate(
                CalibratorMethod.PLATT, ece_q=0.0012, brier=0.02555, log_loss=0.1131
            ),
            CalibratorMethod.ISOTONIC: _make_dummy_candidate(
                CalibratorMethod.ISOTONIC, ece_q=0.0012, brier=0.02555, log_loss=0.1142
            ),
        }
    )
    assert decision_tie_ll.selected_method is CalibratorMethod.PLATT

    # 3. Honest fallback to identity when candidates degrade Brier or fail to improve ECE.
    decision_fallback = select_calibration_method(
        {
            CalibratorMethod.IDENTITY: raw,
            CalibratorMethod.PLATT: _make_dummy_candidate(
                CalibratorMethod.PLATT, ece_q=0.0011, brier=0.02561, log_loss=0.1132
            ),
            CalibratorMethod.ISOTONIC: _make_dummy_candidate(
                CalibratorMethod.ISOTONIC, ece_q=0.0023, brier=0.02559, log_loss=0.1150
            ),
        }
    )
    assert decision_fallback.selected_method is CalibratorMethod.IDENTITY
    assert decision_fallback.fallback_to_identity is True
    assert "identity" in decision_fallback.rationale.lower()

    # 4. Candidate failing hard monotonicity gate is disqualified even with best ECE & Brier.
    decision_disq = select_calibration_method(
        {
            CalibratorMethod.IDENTITY: raw,
            CalibratorMethod.PLATT: _make_dummy_candidate(
                CalibratorMethod.PLATT,
                ece_q=0.0005,
                brier=0.02500,
                log_loss=0.1100,
                hard_gates_passed=False,
            ),
            CalibratorMethod.ISOTONIC: _make_dummy_candidate(
                CalibratorMethod.ISOTONIC, ece_q=0.0025, brier=0.02570, log_loss=0.1160
            ),
        }
    )
    assert decision_disq.selected_method is CalibratorMethod.IDENTITY
    assert decision_disq.fallback_to_identity is True
    platt_summary = next(c for c in decision_disq.candidates if c.method is CalibratorMethod.PLATT)
    assert platt_summary.hard_gates_passed is False
    assert platt_summary.qualifies_over_raw is False


@pytest.mark.unit
def test_tail_diagnostics_and_calibration_config_roundtrip(tmp_path: Path) -> None:
    diag = compute_tail_discretization_diagnostics(np.array([0.0, 0.0, 0.05, 0.25, 1.0]))
    assert diag.row_count == 5
    assert diag.unique_prob_count == 4
    assert diag.exact_zero_count == 2
    assert diag.exact_one_count == 1
    assert diag.min_prob == 0.0
    assert diag.max_prob == 1.0

    cfg = CalibrationConfig(
        selected_method=CalibratorMethod.IDENTITY,
        fallback_to_identity=True,
        model_config_id="H6_high_cap_deep_conv__F0_full_77",
        target_column="y_sev60",
        feature_registry_version="v1.0.0",
        feature_registry_schema_hash="abc123",
        evaluated_fold_range="2025-02..2025-12",
        evaluated_fold_count=11,
        evaluated_rows=701_949,
        active_brt_days=334,
        selection_rule_version="eval_doc_sec3_2_v1",
        selection_rationale="Test rationale",
        pooled_forward_metrics={"brier": 0.0256, "ece_quantile_10": 0.0018},
    )
    out = tmp_path / "calibration_config.json"
    save_calibration_config(cfg, out)
    loaded = load_calibration_config(out)
    assert loaded == cfg


@pytest.mark.unit
def test_committed_calibration_config_and_governance_report_contracts() -> None:
    config_path = REPO_ROOT / DEFAULT_CALIBRATION_CONFIG_REL_PATH
    report_path = REPO_ROOT / DEFAULT_CALIBRATION_REPORT_REL_PATH

    assert config_path.is_file(), "config/calibration_config.json must be committed."
    assert report_path.is_file(), "docs/reports/calibration_2025.json must be committed."

    cfg = load_calibration_config(config_path)
    assert cfg.evaluated_fold_range == "2025-02..2025-12"
    assert cfg.evaluated_fold_count == 11
    assert cfg.evaluated_rows == 701_949
    assert cfg.active_brt_days == 334

    raw_text = report_path.read_text(encoding="utf-8")
    assert "flight_key" not in raw_text, "Committed governance report must contain zero row data."

    payload = json.loads(raw_text)
    assert payload["holdout_rows_accessed"] == 0
    assert payload["evaluated_fold_range"] == "2025-02..2025-12"
    assert payload["evaluated_fold_count"] == 11
    assert payload["evaluated_rows"] == 701_949
    assert payload["active_brt_days"] == 334
    assert payload["selection"]["selected_method"] == cfg.selected_method.value
    for method in ("identity", "platt", "isotonic"):
        cand = payload["candidates"][method]
        assert len(cand["folds"]) == 11
        assert "calibration_curve_quantile" in cand["pooled_metrics"]
        assert "calibration_curve_uniform" in cand["pooled_metrics"]
        assert "ex_december_diagnostic" in cand
        assert "tail_diagnostics" in cand
