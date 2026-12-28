"""Trip criticality levels and asymmetric-cost optimal threshold computation.

Under Bayes decision theory for asymmetric false-positive cost ``C_FP`` and
false-negative cost ``C_FN`` (both strictly positive), the optimal probability
threshold for triggering proactive intervention is:

    t* = C_FP / (C_FP + C_FN)

Higher trip criticality implies a higher relative false-negative cost and
therefore a strictly lower decision threshold ``t*``. Final calibrated cost
ratios per criticality level are configured from 2025 out-of-fold validation
in M1-13; this module defines the framework-free types, formula, and
monotonicity invariants.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from flight_ml.domain.errors import (
    InvalidCostError,
    InvalidCriticalityError,
    InvalidProbabilityError,
    InvalidThresholdPolicyError,
)


class TripCriticality(StrEnum):
    """Corporate travel criticality levels ordered from lowest to highest stakes."""

    ROUTINE = "routine"
    TIGHT_CONNECTION = "tight_connection"
    NON_POSTPONABLE_COMMITMENT = "non_postponable_commitment"

    @property
    def rank(self) -> int:
        """Strictly increasing numeric severity rank (1 = lowest, 3 = highest)."""
        return _CRITICALITY_RANKS[self]

    @property
    def description(self) -> str:
        """Human-readable operational description of the criticality level."""
        return _CRITICALITY_DESCRIPTIONS[self]

    @property
    def is_top_criticality(self) -> bool:
        """Return True iff this level represents the highest operational stakes."""
        return self is TripCriticality.NON_POSTPONABLE_COMMITMENT

    @classmethod
    def from_str(cls, raw: str) -> TripCriticality:
        """Parse a canonical criticality token, raising :class:`InvalidCriticalityError`."""
        if not isinstance(raw, str):
            raise InvalidCriticalityError(
                f"Trip criticality must be a string; got {type(raw).__name__}."
            )
        normalized = raw.strip().lower()
        try:
            return cls(normalized)
        except ValueError as exc:
            allowed = ", ".join(level.value for level in CRITICALITY_ORDER)
            raise InvalidCriticalityError(
                f"Unknown trip criticality {raw!r}; expected one of: {allowed}."
            ) from exc


CRITICALITY_ORDER: tuple[TripCriticality, ...] = (
    TripCriticality.ROUTINE,
    TripCriticality.TIGHT_CONNECTION,
    TripCriticality.NON_POSTPONABLE_COMMITMENT,
)

_CRITICALITY_RANKS: Mapping[TripCriticality, int] = MappingProxyType(
    {
        TripCriticality.ROUTINE: 1,
        TripCriticality.TIGHT_CONNECTION: 2,
        TripCriticality.NON_POSTPONABLE_COMMITMENT: 3,
    }
)

_CRITICALITY_DESCRIPTIONS: Mapping[TripCriticality, str] = MappingProxyType(
    {
        TripCriticality.ROUTINE: (
            "Routine corporate trip with flexible schedule or postponable meetings."
        ),
        TripCriticality.TIGHT_CONNECTION: (
            "Itinerary with a tight onward connection where an arrival delay over "
            "60 minutes risks breaking downstream travel legs."
        ),
        TripCriticality.NON_POSTPONABLE_COMMITMENT: (
            "Non-postponable executive commitment (board meeting, contract closing, "
            "keynote, or legal/regulatory deadline); highest disruption stakes."
        ),
    }
)


def validate_probability(value: float, *, field_name: str = "probability") -> float:
    """Validate that ``value`` is a finite real probability in ``[0.0, 1.0]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidProbabilityError(
            f"{field_name} must be a finite real number in [0.0, 1.0]; got {type(value).__name__}."
        )
    prob = float(value)
    if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
        raise InvalidProbabilityError(f"{field_name} must lie within [0.0, 1.0]; got {value!r}.")
    return prob


def _validate_positive_cost(value: float, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidCostError(
            f"{field_name} must be a strictly positive finite number; got {type(value).__name__}."
        )
    cost = float(value)
    if not math.isfinite(cost) or cost <= 0.0:
        raise InvalidCostError(
            f"{field_name} must be strictly positive (> 0) and finite; got {value!r}."
        )
    return cost


def compute_optimal_threshold(cost_fp: float, cost_fn: float) -> float:
    """Compute the optimal asymmetric-cost threshold ``t* = C_FP / (C_FP + C_FN)``.

    Rejects non-positive, non-finite, or boolean costs, as well as extreme ratios
    whose IEEE-754 representation collapses onto degenerate endpoints ``0.0`` or
    ``1.0``.
    """
    fp = _validate_positive_cost(cost_fp, field_name="cost_fp")
    fn = _validate_positive_cost(cost_fn, field_name="cost_fn")
    total = fp + fn
    if math.isfinite(total):
        threshold = fp / total
    else:
        scale = max(fp, fn)
        scaled_fp = fp / scale
        scaled_fn = fn / scale
        threshold = scaled_fp / (scaled_fp + scaled_fn)

    if not math.isfinite(threshold) or threshold <= 0.0 or threshold >= 1.0:
        raise InvalidCostError(
            f"Cost ratio (cost_fp={fp!r}, cost_fn={fn!r}) collapses t* to degenerate "
            f"value {threshold!r}; t* must lie strictly in (0.0, 1.0)."
        )
    return threshold


@dataclass(frozen=True, slots=True)
class CostParameters:
    """Strictly positive asymmetric false-positive and false-negative costs."""

    cost_fp: float
    cost_fn: float

    def __post_init__(self) -> None:
        fp = _validate_positive_cost(self.cost_fp, field_name="cost_fp")
        fn = _validate_positive_cost(self.cost_fn, field_name="cost_fn")
        # Ensure the pair produces a valid non-degenerate t* in (0.0, 1.0).
        compute_optimal_threshold(fp, fn)
        object.__setattr__(self, "cost_fp", fp)
        object.__setattr__(self, "cost_fn", fn)

    @property
    def optimal_threshold(self) -> float:
        """Return ``t* = C_FP / (C_FP + C_FN)``."""
        return compute_optimal_threshold(self.cost_fp, self.cost_fn)

    @property
    def fn_to_fp_ratio(self) -> float:
        """Return ``C_FN / C_FP``."""
        return self.cost_fn / self.cost_fp


@dataclass(frozen=True, slots=True)
class DecisionThreshold:
    """Asymmetric-cost decision threshold bound to a trip criticality level."""

    criticality: TripCriticality
    costs: CostParameters
    threshold: float

    def __post_init__(self) -> None:
        if not isinstance(self.criticality, TripCriticality):
            raise InvalidCriticalityError(
                f"criticality must be a TripCriticality; got {type(self.criticality).__name__}."
            )
        if not isinstance(self.costs, CostParameters):
            raise InvalidCostError(
                f"costs must be a CostParameters instance; got {type(self.costs).__name__}."
            )
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)):
            raise InvalidCostError(
                "threshold must be a finite float in (0.0, 1.0); "
                f"got {type(self.threshold).__name__}."
            )
        thresh = float(self.threshold)
        expected = self.costs.optimal_threshold
        if not math.isfinite(thresh) or not math.isclose(
            thresh,
            expected,
            rel_tol=1e-12,
            abs_tol=1e-15,
        ):
            raise InvalidCostError(
                f"threshold {thresh!r} does not match C_FP / (C_FP + C_FN) = {expected!r}."
            )
        object.__setattr__(self, "threshold", expected)

    @classmethod
    def from_costs(
        cls,
        criticality: TripCriticality,
        *,
        cost_fp: float,
        cost_fn: float,
    ) -> DecisionThreshold:
        """Construct a :class:`DecisionThreshold` from ``C_FP`` and ``C_FN``."""
        costs = CostParameters(cost_fp=cost_fp, cost_fn=cost_fn)
        return cls(
            criticality=criticality,
            costs=costs,
            threshold=costs.optimal_threshold,
        )

    @property
    def cost_fp(self) -> float:
        """False-positive cost ``C_FP``."""
        return self.costs.cost_fp

    @property
    def cost_fn(self) -> float:
        """False-negative cost ``C_FN``."""
        return self.costs.cost_fn

    def should_proceed(self, calibrated_probability: float) -> bool:
        """Return True iff ``calibrated_probability >= t*`` (equality proceeds)."""
        prob = validate_probability(
            calibrated_probability,
            field_name="calibrated_probability",
        )
        return prob >= self.threshold


@dataclass(frozen=True, slots=True)
class CriticalityThresholdPolicy:
    """Complete, strictly monotonic mapping of criticality levels to decision thresholds.

    Invariants:
        1. Every :class:`TripCriticality` level is configured.
        2. Higher criticality strictly lowers the threshold:
           ``t*(ROUTINE) > t*(TIGHT_CONNECTION) > t*(NON_POSTPONABLE_COMMITMENT)``.
    """

    thresholds: Mapping[TripCriticality, DecisionThreshold]

    def __post_init__(self) -> None:
        if not isinstance(self.thresholds, Mapping):
            raise InvalidThresholdPolicyError(
                f"thresholds must be a Mapping; got {type(self.thresholds).__name__}."
            )
        expected_levels = set(CRITICALITY_ORDER)
        provided_levels = set(self.thresholds.keys())
        missing = [level.value for level in CRITICALITY_ORDER if level not in provided_levels]
        if missing:
            raise InvalidThresholdPolicyError(
                f"Threshold policy is missing criticality level(s): {', '.join(missing)}."
            )
        extra = [repr(key) for key in provided_levels if key not in expected_levels]
        if extra:
            raise InvalidThresholdPolicyError(
                f"Threshold policy contains invalid criticality key(s): {', '.join(extra)}."
            )

        normalized: dict[TripCriticality, DecisionThreshold] = {}
        for level in CRITICALITY_ORDER:
            entry = self.thresholds[level]
            if not isinstance(entry, DecisionThreshold):
                raise InvalidThresholdPolicyError(
                    f"Threshold entry for {level.value!r} must be a DecisionThreshold; "
                    f"got {type(entry).__name__}."
                )
            if entry.criticality is not level:
                raise InvalidThresholdPolicyError(
                    f"Threshold entry mismatch: key is {level.value!r} but "
                    f"DecisionThreshold.criticality is {entry.criticality.value!r}."
                )
            normalized[level] = entry

        for lower_level, higher_level in itertools.pairwise(CRITICALITY_ORDER):
            lower_t = normalized[lower_level].threshold
            higher_t = normalized[higher_level].threshold
            if not (higher_t < lower_t):
                raise InvalidThresholdPolicyError(
                    f"Higher criticality must yield a strictly lower threshold t*: "
                    f"{higher_level.value} (t*={higher_t:.6f}) is not strictly less than "
                    f"{lower_level.value} (t*={lower_t:.6f})."
                )

        object.__setattr__(self, "thresholds", MappingProxyType(normalized))

    @classmethod
    def from_cost_map(
        cls,
        cost_map: Mapping[TripCriticality, tuple[float, float]],
    ) -> CriticalityThresholdPolicy:
        """Build a validated policy from ``{criticality: (cost_fp, cost_fn)}``."""
        if not isinstance(cost_map, Mapping):
            raise InvalidThresholdPolicyError(
                f"cost_map must be a Mapping; got {type(cost_map).__name__}."
            )
        built: dict[TripCriticality, DecisionThreshold] = {}
        for level, pair in cost_map.items():
            if not isinstance(level, TripCriticality):
                raise InvalidThresholdPolicyError(
                    f"Invalid criticality key in cost_map: {level!r}."
                )
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise InvalidCostError(
                    f"Cost entry for {level.value!r} must be a (cost_fp, cost_fn) 2-tuple."
                )
            cost_fp, cost_fn = pair
            built[level] = DecisionThreshold.from_costs(
                level,
                cost_fp=cost_fp,
                cost_fn=cost_fn,
            )
        return cls(thresholds=built)

    def for_criticality(self, criticality: TripCriticality) -> DecisionThreshold:
        """Return the :class:`DecisionThreshold` configured for ``criticality``."""
        if not isinstance(criticality, TripCriticality):
            raise InvalidCriticalityError(
                f"criticality must be a TripCriticality; got {type(criticality).__name__}."
            )
        return self.thresholds[criticality]
