"""Delay-severity target definitions and strict threshold evaluation.

Targets are defined strictly on operated flights (``REALIZADO``) using a strict
greater-than comparison on arrival delay in minutes:

- ``y_sev60`` (primary): ``arr_delay_min > 60`` (exactly 60 min is **not** severe)
- ``y_sev45`` (benchmark only): ``arr_delay_min > 45``
- ``y_del15`` (benchmark only): ``arr_delay_min > 15``

Cancelled flights are censored (never merged into the operated delay target)
and therefore do not have a valid ``arr_delay_min`` target value.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from flight_ml.domain.errors import InvalidTargetValueError

SEVERE_DELAY_60_THRESHOLD_MIN: int = 60
SEVERE_DELAY_45_THRESHOLD_MIN: int = 45
DELAY_15_THRESHOLD_MIN: int = 15


class TargetName(StrEnum):
    """Canonical binary target identifiers for modeling and ablation benchmarks."""

    Y_SEV60 = "y_sev60"
    Y_SEV45 = "y_sev45"
    Y_DEL15 = "y_del15"


class TargetRole(StrEnum):
    """Operational role of a target in the ML pipeline."""

    PRIMARY = "primary"
    BENCHMARK = "benchmark"


def _validate_arrival_delay_minutes(arr_delay_min: int | float) -> float:
    if isinstance(arr_delay_min, bool) or not isinstance(arr_delay_min, (int, float)):
        raise InvalidTargetValueError(
            "arr_delay_min must be a finite real number for an operated flight "
            f"(cancellations are censored); got {type(arr_delay_min).__name__}."
        )
    delay = float(arr_delay_min)
    if not math.isfinite(delay):
        raise InvalidTargetValueError(f"arr_delay_min must be finite; got {arr_delay_min!r}.")
    return delay


@dataclass(frozen=True, slots=True)
class TargetDefinition:
    """Immutable specification of a binary arrival-delay target."""

    name: TargetName
    threshold_minutes: int
    role: TargetRole
    description: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, TargetName):
            raise InvalidTargetValueError(
                f"name must be a TargetName; got {type(self.name).__name__}."
            )
        if (
            isinstance(self.threshold_minutes, bool)
            or not isinstance(self.threshold_minutes, int)
            or self.threshold_minutes <= 0
        ):
            raise InvalidTargetValueError(
                f"threshold_minutes must be a positive integer; got {self.threshold_minutes!r}."
            )
        if not isinstance(self.role, TargetRole):
            raise InvalidTargetValueError(
                f"role must be a TargetRole; got {type(self.role).__name__}."
            )
        if not isinstance(self.description, str) or not self.description.strip():
            raise InvalidTargetValueError("description must be a non-empty string.")
        object.__setattr__(self, "description", self.description.strip())

    @property
    def is_primary(self) -> bool:
        """Return True iff this target is the primary operational target."""
        return self.role is TargetRole.PRIMARY

    def evaluate(self, arr_delay_min: int | float) -> bool:
        """Evaluate ``arr_delay_min > threshold_minutes`` strictly."""
        delay = _validate_arrival_delay_minutes(arr_delay_min)
        return delay > self.threshold_minutes

    def label(self, arr_delay_min: int | float) -> int:
        """Return ``1`` if positive under strict inequality, else ``0``."""
        return 1 if self.evaluate(arr_delay_min) else 0


PRIMARY_TARGET: TargetDefinition = TargetDefinition(
    name=TargetName.Y_SEV60,
    threshold_minutes=SEVERE_DELAY_60_THRESHOLD_MIN,
    role=TargetRole.PRIMARY,
    description=(
        "Primary operational target: severe arrival delay strictly exceeding 60 minutes "
        "(arr_delay_min > 60) conditioned on the flight being operated."
    ),
)

BENCHMARK_TARGET_SEV45: TargetDefinition = TargetDefinition(
    name=TargetName.Y_SEV45,
    threshold_minutes=SEVERE_DELAY_45_THRESHOLD_MIN,
    role=TargetRole.BENCHMARK,
    description=(
        "Benchmark-only target: arrival delay strictly exceeding 45 minutes "
        "(arr_delay_min > 45) for MLflow comparative evaluation."
    ),
)

BENCHMARK_TARGET_DEL15: TargetDefinition = TargetDefinition(
    name=TargetName.Y_DEL15,
    threshold_minutes=DELAY_15_THRESHOLD_MIN,
    role=TargetRole.BENCHMARK,
    description=(
        "Benchmark-only target: arrival delay strictly exceeding 15 minutes "
        "(arr_delay_min > 15) for MLflow comparative evaluation."
    ),
)

BENCHMARK_TARGETS: tuple[TargetDefinition, ...] = (
    BENCHMARK_TARGET_SEV45,
    BENCHMARK_TARGET_DEL15,
)

TARGET_DEFINITIONS: Mapping[TargetName, TargetDefinition] = MappingProxyType(
    {
        PRIMARY_TARGET.name: PRIMARY_TARGET,
        BENCHMARK_TARGET_SEV45.name: BENCHMARK_TARGET_SEV45,
        BENCHMARK_TARGET_DEL15.name: BENCHMARK_TARGET_DEL15,
    }
)


@dataclass(frozen=True, slots=True)
class TargetOutcomes:
    """Consistent set of primary and benchmark binary targets for one operated flight."""

    arr_delay_min: float
    y_sev60: bool
    y_sev45: bool
    y_del15: bool

    def __post_init__(self) -> None:
        delay = _validate_arrival_delay_minutes(self.arr_delay_min)
        expected_sev60 = PRIMARY_TARGET.evaluate(delay)
        expected_sev45 = BENCHMARK_TARGET_SEV45.evaluate(delay)
        expected_del15 = BENCHMARK_TARGET_DEL15.evaluate(delay)
        if (
            not isinstance(self.y_sev60, bool)
            or not isinstance(self.y_sev45, bool)
            or not isinstance(self.y_del15, bool)
        ):
            raise InvalidTargetValueError("Target outcome flags must be booleans.")
        if (self.y_sev60, self.y_sev45, self.y_del15) != (
            expected_sev60,
            expected_sev45,
            expected_del15,
        ):
            raise InvalidTargetValueError(
                f"Target outcomes (y_sev60={self.y_sev60}, y_sev45={self.y_sev45}, "
                f"y_del15={self.y_del15}) are inconsistent with arr_delay_min={delay}."
            )
        object.__setattr__(self, "arr_delay_min", delay)

    @classmethod
    def from_arrival_delay(cls, arr_delay_min: int | float) -> TargetOutcomes:
        """Compute primary and benchmark target flags from an operated arrival delay."""
        delay = _validate_arrival_delay_minutes(arr_delay_min)
        return cls(
            arr_delay_min=delay,
            y_sev60=PRIMARY_TARGET.evaluate(delay),
            y_sev45=BENCHMARK_TARGET_SEV45.evaluate(delay),
            y_del15=BENCHMARK_TARGET_DEL15.evaluate(delay),
        )

    def as_binary_labels(self) -> dict[TargetName, int]:
        """Return integer ``0``/``1`` labels keyed by :class:`TargetName`."""
        return {
            TargetName.Y_SEV60: int(self.y_sev60),
            TargetName.Y_SEV45: int(self.y_sev45),
            TargetName.Y_DEL15: int(self.y_del15),
        }


def get_target_definition(target: TargetName) -> TargetDefinition:
    """Return the canonical :class:`TargetDefinition` for ``target``."""
    if not isinstance(target, TargetName):
        raise InvalidTargetValueError(f"target must be a TargetName; got {type(target).__name__}.")
    return TARGET_DEFINITIONS[target]


def evaluate_target(target: TargetName, arr_delay_min: int | float) -> bool:
    """Evaluate a named target strictly against ``arr_delay_min``."""
    return get_target_definition(target).evaluate(arr_delay_min)


def is_severe_delay_60(arr_delay_min: int | float) -> bool:
    """Return True iff ``arr_delay_min > 60`` (primary target ``y_sev60``)."""
    return PRIMARY_TARGET.evaluate(arr_delay_min)


def is_severe_delay_45(arr_delay_min: int | float) -> bool:
    """Return True iff ``arr_delay_min > 45`` (benchmark target ``y_sev45``)."""
    return BENCHMARK_TARGET_SEV45.evaluate(arr_delay_min)


def is_delayed_15(arr_delay_min: int | float) -> bool:
    """Return True iff ``arr_delay_min > 15`` (benchmark target ``y_del15``)."""
    return BENCHMARK_TARGET_DEL15.evaluate(arr_delay_min)
