"""Hand-computed unit tests for pure-NumPy binary classification and calibration metrics."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest

from flight_ml.domain import brt_wall_to_utc, utc_to_brt
from flight_ml.infrastructure.evaluation.metrics import (
    DEFAULT_ECE_N_BINS,
    DEFAULT_LOG_LOSS_EPS,
    DEFAULT_PRECISION_AT_K_FRACTION,
    PRIMARY_ECE_STRATEGY,
    brier_score,
    brier_skill_score,
    compute_calibration_curve,
    daily_precision_at_k_summary,
    evaluate_binary_predictions,
    expected_calibration_error,
    log_loss_binary,
    mean_daily_precision_at_k_fraction,
    pr_auc_average_precision,
    pr_auc_lift,
    precision_at_k_fraction,
    recall_at_k_fraction,
    roc_auc_score_binary,
)


@pytest.mark.unit
def test_roc_auc_score_binary_untied_and_tied_mid_ranks() -> None:
    # Perfect ranking -> 1.0; inverted -> 0.0.
    assert roc_auc_score_binary([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc_score_binary([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0

    # Hand-computed tied mid-ranks:
    # sorted scores: [0.1 (y=0, r=1), 0.5 (y=1, r=2.5), 0.5 (y=0, r=2.5), 0.9 (y=1, r=4)]
    # pos_rank_sum = 2.5 + 4.0 = 6.5; AUC = (6.5 - 3.0) / 4.0 = 0.875.
    auc_a = roc_auc_score_binary([0, 1, 0, 1], [0.1, 0.5, 0.5, 0.9])
    auc_b = roc_auc_score_binary([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9])
    assert math.isclose(auc_a, 0.875, abs_tol=1e-12)
    assert math.isclose(auc_b, 0.875, abs_tol=1e-12)

    # All scores identical -> exact 0.5.
    assert math.isclose(roc_auc_score_binary([1, 0, 0, 1, 0], [0.25] * 5), 0.5, abs_tol=1e-12)

    # Single-class degenerate inputs must raise ValueError.
    with pytest.raises(ValueError, match="undefined when only one class"):
        roc_auc_score_binary([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="undefined when only one class"):
        roc_auc_score_binary([1, 1], [0.4, 0.8])


@pytest.mark.unit
def test_pr_auc_step_function_average_precision_and_lift_with_ties() -> None:
    # 1. Untied hand-computed step-function AP:
    # desc scores: [0.9 (y=1), 0.8 (y=0), 0.7 (y=1), 0.2 (y=0)], n_pos = 2
    # k=1 (0.9): TP=1, N=1 -> P=1.0, R=0.5 -> dR*P = 0.5 * 1.0 = 0.5
    # k=2 (0.8): TP=1, N=2 -> P=0.5, R=0.5 -> dR*P = 0.0
    # k=3 (0.7): TP=2, N=3 -> P=2/3, R=1.0 -> dR*P = 0.5 * (2/3) = 1/3
    # k=4 (0.2): TP=2, N=4 -> P=0.5, R=1.0 -> dR*P = 0.0
    # Total AP = 0.5 + 1/3 = 5/6.
    ap_untied = pr_auc_average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.2])
    assert math.isclose(ap_untied, 5.0 / 6.0, abs_tol=1e-12)
    # Prevalence = 0.5 -> lift = (5/6) / 0.5 = 5/3.
    assert math.isclose(pr_auc_lift(ap_untied, 0.5), 5.0 / 3.0, abs_tol=1e-12)

    # 2. Constant cold-start score ties:
    # All 4 rows tied at 0.25 with 1 positive -> step-function AP MUST equal exact prevalence 0.25
    # regardless of whether positive appears first or last (never trapezoidal 0.625!).
    ap_first = pr_auc_average_precision([1, 0, 0, 0], [0.25, 0.25, 0.25, 0.25])
    ap_last = pr_auc_average_precision([0, 0, 0, 1], [0.25, 0.25, 0.25, 0.25])
    assert math.isclose(ap_first, 0.25, abs_tol=1e-12)
    assert math.isclose(ap_last, 0.25, abs_tol=1e-12)
    assert math.isclose(pr_auc_lift(ap_first, 0.25), 1.0, abs_tol=1e-12)

    # 3. Interior tied score group:
    ap_tie_1 = pr_auc_average_precision([1, 0, 1, 0], [0.9, 0.5, 0.5, 0.1])
    ap_tie_2 = pr_auc_average_precision([1, 1, 0, 0], [0.9, 0.5, 0.5, 0.1])
    assert math.isclose(ap_tie_1, 5.0 / 6.0, abs_tol=1e-12)
    assert math.isclose(ap_tie_2, 5.0 / 6.0, abs_tol=1e-12)

    # Zero-positive slice and invalid lift parameters must raise.
    with pytest.raises(ValueError, match="n_pos == 0"):
        pr_auc_average_precision([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="prevalence"):
        pr_auc_lift(0.5, 0.0)


@pytest.mark.unit
def test_log_loss_binary_hand_computed_and_boundary_clipping() -> None:
    # Hand-computed: y=[1, 0, 1, 0], p=[0.8, 0.2, 0.5, 0.1]
    # loss = -(ln(0.8) + ln(0.8) + ln(0.5) + ln(0.9)) / 4
    expected = -(math.log(0.8) + math.log(0.8) + math.log(0.5) + math.log(0.9)) / 4.0
    actual = log_loss_binary([1, 0, 1, 0], [0.8, 0.2, 0.5, 0.1])
    assert math.isclose(actual, expected, abs_tol=1e-12)

    # Exact 0.0 / 1.0 boundary probabilities must clip cleanly to [eps, 1 - eps] without inf/NaN:
    # Correct certainty -> -ln(1 - 1e-15) ~= 1e-15
    ll_perfect = log_loss_binary([1, 0], [1.0, 0.0], eps=DEFAULT_LOG_LOSS_EPS)
    assert math.isfinite(ll_perfect)
    assert math.isclose(ll_perfect, -math.log(1.0 - DEFAULT_LOG_LOSS_EPS), abs_tol=1e-15)

    # Wrong certainty -> -ln(1e-15)
    ll_wrong = log_loss_binary([1, 0], [0.0, 1.0], eps=1e-12)
    assert math.isfinite(ll_wrong)
    assert math.isclose(ll_wrong, -math.log(1e-12), abs_tol=1e-12)

    with pytest.raises(ValueError, match="eps"):
        log_loss_binary([1, 0], [0.5, 0.5], eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        log_loss_binary([1, 0], [0.5, 0.5], eps=0.5)


@pytest.mark.unit
def test_brier_and_brier_skill_score_scalar_and_vector_reference() -> None:
    y = [1, 0, 0, 0]
    p = [0.6, 0.2, 0.1, 0.1]
    # Squared errors: 0.4^2 + 0.2^2 + 0.1^2 + 0.1^2 = 0.22 -> mean = 0.055.
    bs = brier_score(y, p)
    assert math.isclose(bs, 0.055, abs_tol=1e-12)

    # Scalar realized prevalence reference = 0.25 -> ref Brier = 0.1875.
    bss_scalar = brier_skill_score(y, p, reference_prevalence=0.25)
    assert math.isclose(bss_scalar, 1.0 - (0.055 / 0.1875), abs_tol=1e-12)

    # Per-row causal prior training prevalence vector: [0.2, 0.2, 0.3, 0.3]
    # ref errors: 0.8^2 + 0.2^2 + 0.3^2 + 0.3^2 = 0.86 -> mean = 0.215.
    bss_vec = brier_skill_score(y, p, reference_prevalence=[0.2, 0.2, 0.3, 0.3])
    assert math.isclose(bss_vec, 1.0 - (0.055 / 0.215), abs_tol=1e-12)

    # Zero reference Brier (perfect constant reference on single-class labels) raises ValueError.
    with pytest.raises(ValueError, match="Reference Brier score must be > 0"):
        brier_skill_score([0, 0, 0], [0.1, 0.2, 0.3], reference_prevalence=0.0)


@pytest.mark.unit
def test_calibration_curve_and_ece_uniform_and_quantile_hand_computed() -> None:
    # 1. Uniform 2-bin hand calculation: [0.0, 0.5], (0.5, 1.0]
    # Bin 0 (3 rows): p=[0.0, 0.2, 0.4] (mean=0.2), y=[0, 0, 1] (mean=1/3) -> gap=2/15, signed=-2/15
    # Bin 1 (2 rows): p=[0.7, 1.0] (mean=0.85), y=[1, 0] (mean=0.5) -> gap=0.35, signed=+0.35
    # Weighted ECE = (3/5)*(2/15) + (2/5)*(0.35) = 0.08 + 0.14 = 0.22; MCE = 0.35.
    y = [0, 0, 1, 1, 0]
    p = [0.0, 0.2, 0.4, 0.7, 1.0]
    curve_u = compute_calibration_curve(y, p, n_bins=2, strategy="uniform")
    assert curve_u.strategy == "uniform"
    assert curve_u.requested_n_bins == 2
    assert curve_u.actual_n_bins == 2
    assert curve_u.non_empty_bins == 2
    assert curve_u.total_count == 5
    assert math.isclose(curve_u.ece, 0.22, abs_tol=1e-12)
    assert math.isclose(curve_u.mce, 0.35, abs_tol=1e-12)
    assert math.isclose(
        expected_calibration_error(y, p, n_bins=2, strategy="uniform"),
        curve_u.ece,
        abs_tol=1e-12,
    )
    assert curve_u.bins[0].count == 3
    assert curve_u.bins[0].lower_edge == 0.0
    assert curve_u.bins[0].upper_edge == 0.5
    assert curve_u.bins[1].count == 2
    assert curve_u.bins[1].lower_edge == 0.5
    assert curve_u.bins[1].upper_edge == 1.0
    assert curve_u.bins[0].signed_calibration_gap is not None
    assert math.isclose(curve_u.bins[0].signed_calibration_gap, -2.0 / 15.0, abs_tol=1e-12)
    assert curve_u.bins[1].signed_calibration_gap is not None
    assert math.isclose(curve_u.bins[1].signed_calibration_gap, 0.35, abs_tol=1e-12)

    # Empty uniform bins must remain explicit with count=0 and None rates.
    curve_sparse = compute_calibration_curve([0, 1], [0.05, 0.95], n_bins=10, strategy="uniform")
    assert curve_sparse.actual_n_bins == 10
    assert curve_sparse.non_empty_bins == 2
    assert curve_sparse.bins[5].count == 0
    assert curve_sparse.bins[5].mean_predicted_prob is None
    assert curve_sparse.bins[5].empirical_positive_rate is None
    assert curve_sparse.bins[5].abs_calibration_gap is None
    assert math.isclose(curve_sparse.ece, 0.05, abs_tol=1e-12)
    assert math.isclose(curve_sparse.mce, 0.05, abs_tol=1e-12)

    # 2. Quantile 2-bin hand calculation:
    # probs [0.02, 0.04, 0.06, 0.08] (edges [0.02, 0.05, 0.08]), y=[0, 0, 0, 1]
    # Bin 0 (2 rows <= 0.05): mean_p=0.03, mean_y=0.0 -> abs_gap=0.03 -> 0.5 * 0.03 = 0.015
    # Bin 1 (2 rows >  0.05): mean_p=0.07, mean_y=0.5 -> abs_gap=0.43 -> 0.5 * 0.43 = 0.215
    # Total quantile ECE = 0.230; MCE = 0.430.
    curve_q = compute_calibration_curve(
        [0, 0, 0, 1], [0.02, 0.04, 0.06, 0.08], n_bins=2, strategy="quantile"
    )
    assert curve_q.actual_n_bins == 2
    assert math.isclose(curve_q.ece, 0.230, abs_tol=1e-12)
    assert math.isclose(curve_q.mce, 0.430, abs_tol=1e-12)
    assert math.isclose(
        expected_calibration_error(
            [0, 0, 0, 1], [0.02, 0.04, 0.06, 0.08], n_bins=2, strategy="quantile"
        ),
        0.230,
        abs_tol=1e-12,
    )

    # Verify bin-weighted identity sum_b (frac_b * abs_gap_b) == ece for both strategies.
    for c in (curve_u, curve_sparse, curve_q):
        reconstructed = sum(
            b.fraction * b.abs_calibration_gap
            for b in c.bins
            if b.count > 0 and b.abs_calibration_gap is not None
        )
        assert math.isclose(reconstructed, c.ece, abs_tol=1e-12)

    # 3. Constant / collapsed quantile edges collapse cleanly to 1 bin.
    curve_const = compute_calibration_curve(
        [0, 0, 0, 1], [0.10] * 4, n_bins=10, strategy="quantile"
    )
    assert curve_const.actual_n_bins == 1
    assert curve_const.non_empty_bins == 1
    assert math.isclose(curve_const.ece, 0.15, abs_tol=1e-12)
    assert math.isclose(curve_const.mce, 0.15, abs_tol=1e-12)


@pytest.mark.unit
def test_precision_recall_at_k_and_daily_brt_summary_hand_computed() -> None:
    # 1. Pooled Precision@5% and Recall@5% with deterministic ascending lexical tie-break:
    # N=40, top_fraction=0.05 -> K=2. Total positives = 3 (K_TOP, A_TIE, Z_35).
    # Top score = 0.9 (K_TOP, y=1). Next three tie at 0.5: A_TIE (y=1), B_TIE (y=0), C_TIE (y=0).
    # Ascending lexical tie-break picks A_TIE -> top-2 are (K_TOP, A_TIE) -> 2 hits!
    # Precision@5% = 2/2 = 1.0; Recall@5% = 2/3.
    y = [0, 0, 1, 1] + [0] * 35 + [1]
    s = [0.5, 0.5, 0.5, 0.9] + [0.1] * 36
    keys = ["C_TIE", "B_TIE", "A_TIE", "K_TOP"] + [f"Z_{i:02d}" for i in range(36)]

    assert math.isclose(
        precision_at_k_fraction(y, s, top_fraction=0.05, tie_breaker_keys=keys),
        1.0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        recall_at_k_fraction(y, s, top_fraction=0.05, tie_breaker_keys=keys),
        2.0 / 3.0,
        abs_tol=1e-12,
    )

    # Recall@K must raise ValueError when zero positives exist.
    with pytest.raises(ValueError, match="n_pos == 0"):
        recall_at_k_fraction([0, 0, 0, 0], [0.9, 0.5, 0.2, 0.1], top_fraction=0.5)

    # 2. Daily Precision@5% summary with UNEQUAL day volumes (proving unweighted != weighted
    #    and small-day K_d = max(1, floor(0.05 * N_d)) = 1 floor):
    # - Day 1 (2025-03-01): N=40 -> K=2, top-2 has 1 hit -> daily P@5% = 0.50 (1/2)
    # - Day 2 (2025-03-02): N=20 -> K=1, top-1 has 1 hit -> daily P@5% = 1.00 (1/1)
    # - Day 3 (2025-03-03): N=10 -> K=max(1,0)=1, top-1 has 0 hits -> daily P@5% = 0.00 (0/1)
    # Summary:
    # - total_alerts = 2 + 1 + 1 = 4; total_hits = 1 + 1 + 0 = 2
    # - unweighted_mean = (0.5 + 1.0 + 0.0) / 3 = 0.50
    # - queue_weighted_mean = 2 / 4 = 0.50 ... let's make Day 1 have 2 hits so they DIVERGE!
    # With Day 1 = 2/2 (1.0), Day 2 = 0/1 (0.0), Day 3 = 0/1 (0.0):
    # - unweighted_mean = (1.0 + 0.0 + 0.0) / 3 = 1/3
    # - queue_weighted_mean = (2 + 0 + 0) / (2 + 1 + 1) = 2/4 = 0.50
    # - median = 0.0, mean_daily_queue_size = 4/3, std = sqrt(((2/3)^2 + 2*(1/3)^2)/3) = sqrt(2)/3
    y_days = ([1, 1] + [0] * 38) + ([0, 1] + [0] * 18) + ([0, 1] + [0] * 8)
    s_days = ([0.95, 0.90] + [0.1] * 38) + ([0.95, 0.80] + [0.1] * 18) + ([0.95, 0.80] + [0.1] * 8)
    d_days = [date(2025, 3, 1)] * 40 + [date(2025, 3, 2)] * 20 + [date(2025, 3, 3)] * 10
    k_days = [f"F_{i:03d}" for i in range(70)]

    summary = daily_precision_at_k_summary(
        y_days,
        s_days,
        d_days,
        top_fraction=0.05,
        tie_breaker_keys=k_days,
    )
    assert summary.day_count == 3
    assert summary.total_rows == 70
    assert summary.total_alerts == 4
    assert summary.total_hits == 2
    assert math.isclose(summary.mean_daily_queue_size, 4.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(summary.unweighted_mean, 1.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(summary.queue_weighted_mean, 0.50, abs_tol=1e-12)
    assert math.isclose(summary.median, 0.0, abs_tol=1e-12)
    assert math.isclose(summary.std, math.sqrt(2.0) / 3.0, abs_tol=1e-12)
    assert math.isclose(summary.min_precision, 0.0, abs_tol=1e-12)
    assert math.isclose(summary.max_precision, 1.0, abs_tol=1e-12)
    assert math.isclose(
        mean_daily_precision_at_k_fraction(
            y_days, s_days, d_days, top_fraction=0.05, tie_breaker_keys=k_days
        ),
        summary.unweighted_mean,
        abs_tol=1e-12,
    )


@pytest.mark.unit
def test_daily_precision_groups_late_evening_brazil_flights_by_brt_date_not_utc() -> None:
    # A Brazilian flight departing 2025-03-01 23:30 BRT is 2025-03-02 02:30 UTC!
    # Under BRT grouping, both flights belong to 2025-03-01 (1 day, K=1, top=0.9 -> y=1 -> 1.0).
    # Under UTC grouping (BUG), they would split into 2 days -> mean (1.0 + 0.0) / 2 = 0.5.
    ts_utc = [
        brt_wall_to_utc(2025, 3, 1, 10, 0),  # 2025-03-01 13:00 UTC -> BRT 2025-03-01
        brt_wall_to_utc(2025, 3, 1, 23, 30),  # 2025-03-02 02:30 UTC -> BRT 2025-03-01
    ]
    brt_dates = [utc_to_brt(t).date() for t in ts_utc]
    utc_dates = [t.date() for t in ts_utc]

    assert brt_dates == [date(2025, 3, 1), date(2025, 3, 1)]
    assert utc_dates == [date(2025, 3, 1), date(2025, 3, 2)]

    brt_summary = daily_precision_at_k_summary([1, 0], [0.9, 0.2], brt_dates, top_fraction=0.05)
    utc_summary = daily_precision_at_k_summary([1, 0], [0.9, 0.2], utc_dates, top_fraction=0.05)
    assert brt_summary.day_count == 1
    assert math.isclose(brt_summary.unweighted_mean, 1.0, abs_tol=1e-12)
    assert utc_summary.day_count == 2
    assert math.isclose(utc_summary.unweighted_mean, 0.5, abs_tol=1e-12)


@pytest.mark.unit
def test_evaluate_binary_predictions_bundle_matches_individual_metrics() -> None:
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    p = np.array([0.80, 0.60, 0.50, 0.30, 0.20, 0.15, 0.10, 0.08, 0.05, 0.02], dtype=np.float64)
    prior_ref = np.full(10, 0.25, dtype=np.float64)
    days = [date(2025, 5, 1)] * 5 + [date(2025, 5, 2)] * 5
    keys = [f"FK_{i:02d}" for i in range(10)]

    bundle = evaluate_binary_predictions(
        y,
        p,
        causal_reference_prevalence=prior_ref,
        brt_dates=days,
        tie_breaker_keys=keys,
        top_fraction=DEFAULT_PRECISION_AT_K_FRACTION,
        ece_n_bins=DEFAULT_ECE_N_BINS,
    )
    assert bundle.row_count == 10
    assert bundle.positive_count == 2
    assert math.isclose(bundle.prevalence, 0.20, abs_tol=1e-12)
    assert math.isclose(bundle.roc_auc, roc_auc_score_binary(y, p), abs_tol=1e-12)
    assert math.isclose(bundle.pr_auc, pr_auc_average_precision(y, p), abs_tol=1e-12)
    assert math.isclose(bundle.pr_auc_lift, bundle.pr_auc / 0.20, abs_tol=1e-12)
    assert math.isclose(bundle.log_loss, log_loss_binary(y, p), abs_tol=1e-12)
    assert math.isclose(bundle.brier, brier_score(y, p), abs_tol=1e-12)
    assert math.isclose(
        bundle.bss_causal_prior,
        brier_skill_score(y, p, reference_prevalence=prior_ref),
        abs_tol=1e-12,
    )
    assert math.isclose(
        bundle.bss_realized,
        brier_skill_score(y, p, reference_prevalence=0.20),
        abs_tol=1e-12,
    )
    assert bundle.calibration_curve_quantile.strategy == PRIMARY_ECE_STRATEGY
    assert bundle.calibration_curve_uniform.strategy == "uniform"
    assert math.isclose(
        bundle.ece_quantile_10, bundle.calibration_curve_quantile.ece, abs_tol=1e-12
    )
    assert math.isclose(bundle.ece_uniform_10, bundle.calibration_curve_uniform.ece, abs_tol=1e-12)
    assert bundle.top_k_count == 1  # max(1, floor(0.05 * 10))
    assert math.isclose(bundle.precision_at_5pct_pooled, 1.0, abs_tol=1e-12)
    assert math.isclose(bundle.recall_at_5pct_pooled, 0.5, abs_tol=1e-12)

    flat = bundle.to_flat_metrics(prefix="pooled")
    assert "pooled/bss_causal_prior" in flat
    assert "pooled/bss_realized" in flat
    assert "pooled/ece_quantile_10" in flat
    assert "pooled/ece_uniform_10" in flat
    assert "pooled/precision_at_5pct_daily_weighted" in flat
    serialized = bundle.to_dict(include_calibration_curves=True)
    assert "calibration_curve_quantile" in serialized
    assert "calibration_curve_uniform" in serialized


@pytest.mark.unit
def test_metric_input_validation_rejects_nan_inf_bounds_and_invalid_params() -> None:
    with pytest.raises(ValueError, match="finite"):
        brier_score([0, 1], [0.2, float("nan")])
    with pytest.raises(ValueError, match="finite"):
        roc_auc_score_binary([0, 1], [0.2, float("inf")])
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        brier_score([0, 1], [-0.01, 0.5])
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        expected_calibration_error([0, 1], [0.5, 1.01])
    with pytest.raises(ValueError, match="binary"):
        brier_score([0, 2], [0.2, 0.8])
    with pytest.raises(ValueError, match="n_bins"):
        compute_calibration_curve([0, 1], [0.2, 0.8], n_bins=0)
    with pytest.raises(ValueError, match="strategy"):
        compute_calibration_curve([0, 1], [0.2, 0.8], strategy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_fraction"):
        precision_at_k_fraction([0, 1], [0.2, 0.8], top_fraction=0.0)
    with pytest.raises(ValueError, match="top_fraction"):
        precision_at_k_fraction([0, 1], [0.2, 0.8], top_fraction=1.5)
