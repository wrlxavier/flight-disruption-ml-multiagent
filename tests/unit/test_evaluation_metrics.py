"""Hand-computed unit tests for pure-NumPy binary classification and calibration metrics."""

from __future__ import annotations

import math
from datetime import date

import pytest

from flight_ml.infrastructure.evaluation.metrics import (
    brier_score,
    brier_skill_score,
    expected_calibration_error,
    mean_daily_precision_at_k_fraction,
    pr_auc_average_precision,
    precision_at_k_fraction,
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
def test_pr_auc_step_function_average_precision_with_ties_and_cold_start() -> None:
    # 1. Untied hand-computed step-function AP:
    # desc scores: [0.9 (y=1), 0.8 (y=0), 0.7 (y=1), 0.2 (y=0)], n_pos = 2
    # k=1 (0.9): TP=1, N=1 -> P=1.0, R=0.5 -> dR*P = 0.5 * 1.0 = 0.5
    # k=2 (0.8): TP=1, N=2 -> P=0.5, R=0.5 -> dR*P = 0.0
    # k=3 (0.7): TP=2, N=3 -> P=2/3, R=1.0 -> dR*P = 0.5 * (2/3) = 1/3
    # k=4 (0.2): TP=2, N=4 -> P=0.5, R=1.0 -> dR*P = 0.0
    # Total AP = 0.5 + 1/3 = 5/6.
    ap_untied = pr_auc_average_precision([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.2])
    assert math.isclose(ap_untied, 5.0 / 6.0, abs_tol=1e-12)

    # 2. Constant cold-start score ties:
    # All 4 rows tied at 0.25 with 1 positive -> step-function AP MUST equal exact prevalence 0.25
    # regardless of whether positive appears first or last (never trapezoidal 0.625!).
    ap_first = pr_auc_average_precision([1, 0, 0, 0], [0.25, 0.25, 0.25, 0.25])
    ap_last = pr_auc_average_precision([0, 0, 0, 1], [0.25, 0.25, 0.25, 0.25])
    assert math.isclose(ap_first, 0.25, abs_tol=1e-12)
    assert math.isclose(ap_last, 0.25, abs_tol=1e-12)

    # 3. Interior tied score group:
    # scores [0.9, 0.5, 0.5, 0.1], labels [1, 0, 1, 0] vs [1, 1, 0, 0] at tied 0.5:
    # Threshold 0.9: TP=1, N=1 -> P=1.0, R=0.5
    # Threshold 0.5: TP=2, N=3 -> P=2/3, R=1.0
    # AP = 0.5 * 1.0 + 0.5 * (2/3) = 5/6 in BOTH input orders!
    ap_tie_1 = pr_auc_average_precision([1, 0, 1, 0], [0.9, 0.5, 0.5, 0.1])
    ap_tie_2 = pr_auc_average_precision([1, 1, 0, 0], [0.9, 0.5, 0.5, 0.1])
    assert math.isclose(ap_tie_1, 5.0 / 6.0, abs_tol=1e-12)
    assert math.isclose(ap_tie_2, 5.0 / 6.0, abs_tol=1e-12)


@pytest.mark.unit
def test_brier_and_brier_skill_score_scalar_and_vector_reference() -> None:
    y = [1, 0, 0, 0]
    p = [0.6, 0.2, 0.1, 0.1]
    # Squared errors: (0.4)^2 + (0.2)^2 + (0.1)^2 + (0.1)^2 = 0.16 + 0.04 + 0.01 + 0.01 = 0.22
    # Mean Brier = 0.22 / 4 = 0.055.
    bs = brier_score(y, p)
    assert math.isclose(bs, 0.055, abs_tol=1e-12)

    # Scalar realized prevalence reference = 0.25 -> ref Brier = (0.75^2 + 3 * 0.25^2)/4 = 0.1875.
    bss_scalar = brier_skill_score(y, p, reference_prevalence=0.25)
    assert math.isclose(bss_scalar, 1.0 - (0.055 / 0.1875), abs_tol=1e-12)

    # Per-row causal prior training prevalence vector: [0.2, 0.2, 0.3, 0.3]
    # ref errors: 0.8^2 + 0.2^2 + 0.3^2 + 0.3^2 = 0.64 + 0.04 + 0.09 + 0.09 = 0.86 -> mean 0.215.
    bss_vec = brier_skill_score(y, p, reference_prevalence=[0.2, 0.2, 0.3, 0.3])
    assert math.isclose(bss_vec, 1.0 - (0.055 / 0.215), abs_tol=1e-12)


@pytest.mark.unit
def test_expected_calibration_error_uniform_and_quantile_strategies() -> None:
    # 5 samples across 2 uniform bins ([0.0, 0.5], (0.5, 1.0]):
    # Bin 0 (3 rows): p=[0.1, 0.2, 0.3] (mean=0.2), y=[0, 0, 1] (mean=1/3) -> 0.4/5 = 0.08
    # Bin 1 (2 rows): p=[0.7, 0.9] (mean=0.8), y=[1, 0] (mean=0.5) -> 0.6/5 = 0.12
    # Total ECE = 0.08 + 0.12 = 0.20.
    y = [0, 0, 1, 1, 0]
    p = [0.1, 0.2, 0.3, 0.7, 0.9]
    ece_uni = expected_calibration_error(y, p, n_bins=2, strategy="uniform")
    assert math.isclose(ece_uni, 0.20, abs_tol=1e-12)

    # Quantile strategy on 4 distinct values with n_bins=2:
    # probs [0.02, 0.04, 0.06, 0.08] (median = 0.05), y=[0, 0, 0, 1]
    # Bin 0 (2 samples <= 0.05): mean_p=0.03, mean_y=0.0 -> 2/4 * 0.03 = 0.015
    # Bin 1 (2 samples >  0.05): mean_p=0.07, mean_y=0.5 -> 2/4 * |0.07 - 0.5| = 0.215
    # Total quantile ECE = 0.230 (vs 2-bin uniform putting all 4 in [0, 0.5] -> 0.200).
    ece_q = expected_calibration_error(
        [0, 0, 0, 1], [0.02, 0.04, 0.06, 0.08], n_bins=2, strategy="quantile"
    )
    assert math.isclose(ece_q, 0.230, abs_tol=1e-12)

    # Tied constant probabilities with quantile strategy must collapse duplicate edges cleanly.
    ece_const_q = expected_calibration_error(
        [0, 0, 0, 1], [0.10] * 4, n_bins=10, strategy="quantile"
    )
    assert math.isclose(ece_const_q, 0.15, abs_tol=1e-12)


@pytest.mark.unit
def test_precision_at_k_fraction_and_daily_brt_deterministic_tie_break() -> None:
    # N=40, top_fraction=0.05 -> K = floor(2.0) = 2.
    # Top score = 0.9 (y=1, key="K_TOP"). Next three rows TIE at score 0.5:
    #   key="A_TIE" (y=1), key="B_TIE" (y=0), key="C_TIE" (y=0)
    # Regardless of input shuffling, ascending lexical tie-break on flight_key MUST pick "A_TIE"
    # alongside "K_TOP", giving Precision@5% = 2 / 2 = 1.0!
    y = [0, 0, 1, 1] + [0] * 36
    s = [0.5, 0.5, 0.5, 0.9] + [0.1] * 36
    keys = ["C_TIE", "B_TIE", "A_TIE", "K_TOP"] + [f"Z_{i:02d}" for i in range(36)]

    p5 = precision_at_k_fraction(y, s, top_fraction=0.05, tie_breaker_keys=keys)
    assert p5 == 1.0

    # When "A_TIE" has y=0 and "C_TIE" has y=1, ascending tie-break still picks "A_TIE" -> 0.5.
    y_flipped = [1, 0, 0, 1] + [0] * 36
    p5_flipped = precision_at_k_fraction(
        y_flipped,
        s,
        top_fraction=0.05,
        tie_breaker_keys=keys,
    )
    assert p5_flipped == 0.5

    # Mean daily Precision@K grouped by BRT date:
    # Day 1 (20 rows -> K=1): top flight is positive -> 1.0
    # Day 2 (20 rows -> K=1): top flight is negative -> 0.0
    # Mean daily P@5% = 0.5.
    y_two_days = [1] + [0] * 19 + [0, 1] + [0] * 18
    s_two_days = [0.9] + [0.1] * 19 + [0.9, 0.8] + [0.1] * 18
    d_two_days = [date(2025, 3, 1)] * 20 + [date(2025, 3, 2)] * 20
    k_two_days = [f"F_{i:03d}" for i in range(40)]

    daily_p5 = mean_daily_precision_at_k_fraction(
        y_two_days,
        s_two_days,
        d_two_days,
        top_fraction=0.05,
        tie_breaker_keys=k_two_days,
    )
    assert math.isclose(daily_p5, 0.5, abs_tol=1e-12)
