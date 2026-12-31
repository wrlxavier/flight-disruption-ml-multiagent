"""Unit tests for M1-03 trip criticality levels and t* asymmetric cost thresholds."""

from __future__ import annotations

import math
from typing import Any

import pytest

from flight_ml.domain import (
    CRITICALITY_ORDER,
    CostParameters,
    CriticalityThresholdPolicy,
    DecisionThreshold,
    InvalidCostError,
    InvalidCriticalityError,
    InvalidProbabilityError,
    InvalidThresholdPolicyError,
    TripCriticality,
    compute_optimal_threshold,
    validate_probability,
)


@pytest.mark.unit
def test_criticality_levels_order_metadata_and_parsing() -> None:
    assert CRITICALITY_ORDER == (
        TripCriticality.ROUTINE,
        TripCriticality.TIGHT_CONNECTION,
        TripCriticality.NON_POSTPONABLE_COMMITMENT,
    )
    ranks = [level.rank for level in CRITICALITY_ORDER]
    assert ranks == [1, 2, 3]
    assert all(level.description.strip() for level in CRITICALITY_ORDER)

    assert TripCriticality.ROUTINE.is_top_criticality is False
    assert TripCriticality.TIGHT_CONNECTION.is_top_criticality is False
    assert TripCriticality.NON_POSTPONABLE_COMMITMENT.is_top_criticality is True

    assert TripCriticality.from_str("routine") is TripCriticality.ROUTINE
    assert TripCriticality.from_str("  Tight_Connection ") is TripCriticality.TIGHT_CONNECTION
    assert (
        TripCriticality.from_str("NON_POSTPONABLE_COMMITMENT")
        is TripCriticality.NON_POSTPONABLE_COMMITMENT
    )


@pytest.mark.unit
@pytest.mark.parametrize("bad_value", ["", "   ", "vip", "high", "tight-connection", 123, None])
def test_criticality_from_str_rejects_unknown_or_invalid_values(bad_value: Any) -> None:
    with pytest.raises(InvalidCriticalityError) as exc_info:
        TripCriticality.from_str(bad_value)
    assert exc_info.value.code == "INVALID_CRITICALITY"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("cost_fp", "cost_fn", "expected"),
    [
        (1.0, 1.0, 0.5),
        (1.0, 9.0, 0.1),
        (10.0, 90.0, 0.1),
        (1.0, 19.0, 0.05),
        (3.0, 7.0, 0.3),
        (1, 3, 0.25),
        (1e308, 1e308, 0.5),
        (5e307, 1.5e308, 0.25),
    ],
)
def test_compute_optimal_threshold_formula_and_overflow_safety(
    cost_fp: float,
    cost_fn: float,
    expected: float,
) -> None:
    result = compute_optimal_threshold(cost_fp, cost_fn)
    assert math.isclose(result, expected, rel_tol=1e-12)
    assert 0.0 < result < 1.0

    costs = CostParameters(cost_fp=cost_fp, cost_fn=cost_fn)
    assert math.isclose(costs.optimal_threshold, expected, rel_tol=1e-12)
    assert math.isclose(costs.fn_to_fp_ratio, cost_fn / cost_fp, rel_tol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("cost_fp", "cost_fn"),
    [
        (0, 10),
        (0.0, 10.0),
        (-0.0, 10.0),
        (-1.0, 10.0),
        (10, 0),
        (10.0, 0.0),
        (10.0, -0.0),
        (10.0, -5.0),
        (-1.0, -1.0),
        (0.0, 0.0),
        (math.nan, 10.0),
        (10.0, math.nan),
        (math.inf, 10.0),
        (10.0, math.inf),
        (-math.inf, 10.0),
        (True, 10.0),
        (10.0, False),
        ("1.0", 10.0),
        (1.0, None),
        # Extreme ratios collapsing IEEE-754 float64 t* onto degenerate endpoints 0.0 or 1.0.
        (1e-300, 1e300),
        (1e20, 1.0),
    ],
)
def test_compute_optimal_threshold_rejects_non_positive_or_invalid_costs(
    cost_fp: Any,
    cost_fn: Any,
) -> None:
    with pytest.raises(InvalidCostError) as exc_info:
        compute_optimal_threshold(cost_fp, cost_fn)
    assert exc_info.value.code == "INVALID_COST"

    with pytest.raises(InvalidCostError):
        CostParameters(cost_fp=cost_fp, cost_fn=cost_fn)


@pytest.mark.unit
def test_decision_threshold_triggering_and_consistency() -> None:
    dt = DecisionThreshold.from_costs(
        TripCriticality.TIGHT_CONNECTION,
        cost_fp=1.0,
        cost_fn=9.0,
    )
    assert dt.criticality is TripCriticality.TIGHT_CONNECTION
    assert dt.cost_fp == 1.0
    assert dt.cost_fn == 9.0
    assert math.isclose(dt.threshold, 0.1, rel_tol=1e-12)

    assert dt.should_proceed(0.0) is False
    assert dt.should_proceed(0.0999999999) is False
    assert dt.should_proceed(0.1) is True  # Exact equality proceeds (M3-08 invariant).
    assert dt.should_proceed(0.1000000001) is True
    assert dt.should_proceed(1.0) is True

    # Reject tampered threshold inconsistent with C_FP / (C_FP + C_FN).
    with pytest.raises(InvalidCostError, match="does not match"):
        DecisionThreshold(
            criticality=TripCriticality.TIGHT_CONNECTION,
            costs=CostParameters(cost_fp=1.0, cost_fn=9.0),
            threshold=0.2,
        )

    # Reject non-TripCriticality.
    with pytest.raises(InvalidCriticalityError):
        DecisionThreshold.from_costs(
            "tight_connection",  # type: ignore[arg-type]
            cost_fp=1.0,
            cost_fn=9.0,
        )


@pytest.mark.unit
@pytest.mark.parametrize("bad_prob", [-0.0001, -1.0, 1.0001, 2.0, math.nan, math.inf, True, None])
def test_probability_validation_rejects_out_of_range_or_invalid_values(bad_prob: Any) -> None:
    with pytest.raises(InvalidProbabilityError) as exc_info:
        validate_probability(bad_prob)
    assert exc_info.value.code == "INVALID_PROBABILITY"

    dt = DecisionThreshold.from_costs(TripCriticality.ROUTINE, cost_fp=1.0, cost_fn=4.0)
    with pytest.raises(InvalidProbabilityError):
        dt.should_proceed(bad_prob)


@pytest.mark.unit
def test_criticality_threshold_policy_monotonicity_and_immutability() -> None:
    policy = CriticalityThresholdPolicy.from_cost_map(
        {
            TripCriticality.ROUTINE: (1.0, 4.0),  # t* = 0.20
            TripCriticality.TIGHT_CONNECTION: (1.0, 9.0),  # t* = 0.10
            TripCriticality.NON_POSTPONABLE_COMMITMENT: (1.0, 19.0),  # t* = 0.05
        }
    )

    t_routine = policy.for_criticality(TripCriticality.ROUTINE).threshold
    t_tight = policy.for_criticality(TripCriticality.TIGHT_CONNECTION).threshold
    t_exec = policy.for_criticality(TripCriticality.NON_POSTPONABLE_COMMITMENT).threshold
    assert t_routine > t_tight > t_exec

    with pytest.raises(TypeError):
        policy.thresholds[TripCriticality.ROUTINE] = DecisionThreshold.from_costs(  # type: ignore[index]
            TripCriticality.ROUTINE,
            cost_fp=1.0,
            cost_fn=1.0,
        )

    with pytest.raises(InvalidCriticalityError):
        policy.for_criticality("routine")  # type: ignore[arg-type]


@pytest.mark.unit
def test_criticality_threshold_policy_rejects_incomplete_equal_or_inverted_thresholds() -> None:
    # Missing level.
    with pytest.raises(InvalidThresholdPolicyError, match="missing") as exc_info:
        CriticalityThresholdPolicy.from_cost_map(
            {
                TripCriticality.ROUTINE: (1.0, 4.0),
                TripCriticality.TIGHT_CONNECTION: (1.0, 9.0),
            }
        )
    assert exc_info.value.code == "INVALID_THRESHOLD_POLICY"

    # Equal thresholds (must be strictly lower for higher criticality).
    with pytest.raises(InvalidThresholdPolicyError, match="strictly lower"):
        CriticalityThresholdPolicy.from_cost_map(
            {
                TripCriticality.ROUTINE: (1.0, 9.0),  # t* = 0.10
                TripCriticality.TIGHT_CONNECTION: (1.0, 9.0),  # t* = 0.10
                TripCriticality.NON_POSTPONABLE_COMMITMENT: (1.0, 19.0),  # t* = 0.05
            }
        )

    # Inverted thresholds.
    with pytest.raises(InvalidThresholdPolicyError, match="strictly lower"):
        CriticalityThresholdPolicy.from_cost_map(
            {
                TripCriticality.ROUTINE: (1.0, 4.0),  # t* = 0.20
                TripCriticality.TIGHT_CONNECTION: (1.0, 19.0),  # t* = 0.05
                TripCriticality.NON_POSTPONABLE_COMMITMENT: (1.0, 9.0),  # t* = 0.10
            }
        )

    # Mismatched entry criticality vs dictionary key.
    with pytest.raises(InvalidThresholdPolicyError, match="mismatch"):
        CriticalityThresholdPolicy(
            thresholds={
                TripCriticality.ROUTINE: DecisionThreshold.from_costs(
                    TripCriticality.TIGHT_CONNECTION,
                    cost_fp=1.0,
                    cost_fn=4.0,
                ),
                TripCriticality.TIGHT_CONNECTION: DecisionThreshold.from_costs(
                    TripCriticality.TIGHT_CONNECTION,
                    cost_fp=1.0,
                    cost_fn=9.0,
                ),
                TripCriticality.NON_POSTPONABLE_COMMITMENT: DecisionThreshold.from_costs(
                    TripCriticality.NON_POSTPONABLE_COMMITMENT,
                    cost_fp=1.0,
                    cost_fn=19.0,
                ),
            }
        )
