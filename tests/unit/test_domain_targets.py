"""Unit tests for M1-03 delay-severity target definitions and strict boundaries."""

from __future__ import annotations

import math
from typing import Any

import pytest

from flight_ml.domain import (
    BENCHMARK_TARGET_DEL15,
    BENCHMARK_TARGET_SEV45,
    BENCHMARK_TARGETS,
    DELAY_15_THRESHOLD_MIN,
    PRIMARY_TARGET,
    SEVERE_DELAY_45_THRESHOLD_MIN,
    SEVERE_DELAY_60_THRESHOLD_MIN,
    TARGET_DEFINITIONS,
    InvalidTargetValueError,
    TargetDefinition,
    TargetName,
    TargetOutcomes,
    TargetRole,
    evaluate_target,
    get_target_definition,
    is_delayed_15,
    is_severe_delay_45,
    is_severe_delay_60,
)


@pytest.mark.unit
def test_target_registry_roles_and_immutability() -> None:
    assert PRIMARY_TARGET.name is TargetName.Y_SEV60
    assert PRIMARY_TARGET.threshold_minutes == SEVERE_DELAY_60_THRESHOLD_MIN == 60
    assert PRIMARY_TARGET.role is TargetRole.PRIMARY
    assert PRIMARY_TARGET.is_primary is True

    assert BENCHMARK_TARGET_SEV45.name is TargetName.Y_SEV45
    assert BENCHMARK_TARGET_SEV45.threshold_minutes == SEVERE_DELAY_45_THRESHOLD_MIN == 45
    assert BENCHMARK_TARGET_SEV45.role is TargetRole.BENCHMARK
    assert BENCHMARK_TARGET_SEV45.is_primary is False

    assert BENCHMARK_TARGET_DEL15.name is TargetName.Y_DEL15
    assert BENCHMARK_TARGET_DEL15.threshold_minutes == DELAY_15_THRESHOLD_MIN == 15
    assert BENCHMARK_TARGET_DEL15.role is TargetRole.BENCHMARK
    assert BENCHMARK_TARGET_DEL15.is_primary is False

    assert BENCHMARK_TARGETS == (BENCHMARK_TARGET_SEV45, BENCHMARK_TARGET_DEL15)
    assert set(TARGET_DEFINITIONS.keys()) == {
        TargetName.Y_SEV60,
        TargetName.Y_SEV45,
        TargetName.Y_DEL15,
    }
    assert sum(defn.is_primary for defn in TARGET_DEFINITIONS.values()) == 1

    # Registry mapping is immutable.
    with pytest.raises(TypeError):
        TARGET_DEFINITIONS[TargetName.Y_SEV60] = BENCHMARK_TARGET_DEL15  # type: ignore[index]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("arr_delay_min", "expected_sev60", "expected_sev45", "expected_del15"),
    [
        (-120, False, False, False),
        (0, False, False, False),
        (14, False, False, False),
        (15, False, False, False),
        (15.0, False, False, False),
        (15.0001, False, False, True),
        (16, False, False, True),
        (44, False, False, True),
        (45, False, False, True),
        (45.0, False, False, True),
        (45.0001, False, True, True),
        (46, False, True, True),
        (59, False, True, True),
        (59.9999, False, True, True),
        (60, False, True, True),
        (60.0, False, True, True),
        (60.0001, True, True, True),
        (61, True, True, True),
        (120, True, True, True),
        (2880, True, True, True),
    ],
)
def test_strict_inequality_boundaries_across_all_targets(
    arr_delay_min: int | float,
    expected_sev60: bool,
    expected_sev45: bool,
    expected_del15: bool,
) -> None:
    assert is_severe_delay_60(arr_delay_min) is expected_sev60
    assert is_severe_delay_45(arr_delay_min) is expected_sev45
    assert is_delayed_15(arr_delay_min) is expected_del15

    assert evaluate_target(TargetName.Y_SEV60, arr_delay_min) is expected_sev60
    assert evaluate_target(TargetName.Y_SEV45, arr_delay_min) is expected_sev45
    assert evaluate_target(TargetName.Y_DEL15, arr_delay_min) is expected_del15

    assert PRIMARY_TARGET.label(arr_delay_min) == int(expected_sev60)
    assert BENCHMARK_TARGET_SEV45.label(arr_delay_min) == int(expected_sev45)
    assert BENCHMARK_TARGET_DEL15.label(arr_delay_min) == int(expected_del15)

    outcomes = TargetOutcomes.from_arrival_delay(arr_delay_min)
    assert outcomes.arr_delay_min == float(arr_delay_min)
    assert outcomes.y_sev60 is expected_sev60
    assert outcomes.y_sev45 is expected_sev45
    assert outcomes.y_del15 is expected_del15
    assert outcomes.as_binary_labels() == {
        TargetName.Y_SEV60: int(expected_sev60),
        TargetName.Y_SEV45: int(expected_sev45),
        TargetName.Y_DEL15: int(expected_del15),
    }


@pytest.mark.unit
def test_exactly_60_minutes_is_not_severe() -> None:
    assert is_severe_delay_60(60) is False
    assert is_severe_delay_60(60.0) is False
    assert PRIMARY_TARGET.label(60) == 0
    assert is_severe_delay_60(61) is True
    assert PRIMARY_TARGET.label(61) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid_delay",
    [
        None,  # Cancelled / censored flights must never be mapped to delay targets.
        True,
        False,
        math.nan,
        math.inf,
        -math.inf,
        "61",
    ],
)
def test_target_evaluation_rejects_invalid_arrival_delay(invalid_delay: Any) -> None:
    with pytest.raises(InvalidTargetValueError) as exc_info:
        is_severe_delay_60(invalid_delay)
    assert exc_info.value.code == "INVALID_TARGET_VALUE"

    with pytest.raises(InvalidTargetValueError):
        TargetOutcomes.from_arrival_delay(invalid_delay)


@pytest.mark.unit
def test_target_outcomes_rejects_inconsistent_flags() -> None:
    with pytest.raises(InvalidTargetValueError, match="inconsistent"):
        TargetOutcomes(arr_delay_min=60.0, y_sev60=True, y_sev45=True, y_del15=True)

    with pytest.raises(InvalidTargetValueError, match="inconsistent"):
        TargetOutcomes(arr_delay_min=61.0, y_sev60=False, y_sev45=True, y_del15=True)

    with pytest.raises(InvalidTargetValueError, match="booleans"):
        TargetOutcomes(
            arr_delay_min=61.0,
            y_sev60=1,  # type: ignore[arg-type]
            y_sev45=True,
            y_del15=True,
        )


@pytest.mark.unit
def test_target_definition_and_lookup_reject_invalid_inputs() -> None:
    with pytest.raises(InvalidTargetValueError):
        get_target_definition("y_sev60")  # type: ignore[arg-type]

    with pytest.raises(InvalidTargetValueError):
        TargetDefinition(
            name=TargetName.Y_SEV60,
            threshold_minutes=0,
            role=TargetRole.PRIMARY,
            description="Invalid zero threshold",
        )

    with pytest.raises(InvalidTargetValueError):
        TargetDefinition(
            name=TargetName.Y_SEV60,
            threshold_minutes=True,
            role=TargetRole.PRIMARY,
            description="Bool threshold rejected",
        )

    with pytest.raises(InvalidTargetValueError):
        TargetDefinition(
            name=TargetName.Y_SEV60,
            threshold_minutes=60,
            role=TargetRole.PRIMARY,
            description="   ",
        )
