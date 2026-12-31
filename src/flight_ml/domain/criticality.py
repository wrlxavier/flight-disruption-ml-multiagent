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

import hashlib
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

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


THRESHOLD_POLICY_SCHEMA_VERSION: int = 1
DEFAULT_THRESHOLD_COST_UNIT: str = "dimensionless_relative_cost_units"
MIN_SENSITIVITY_RATIOS_PER_LEVEL: int = 3


def _validate_non_empty_text(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidThresholdPolicyError(
            f"{field_name} must be a non-empty string; got {value!r}."
        )
    return value.strip()


@dataclass(frozen=True, slots=True)
class ThresholdLevelConfig:
    """Versioned threshold specification, rationale, and sensitivity grid for one criticality."""

    threshold: DecisionThreshold
    rationale: str
    sensitivity_candidates: tuple[CostParameters, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.threshold, DecisionThreshold):
            raise InvalidThresholdPolicyError(
                f"threshold must be a DecisionThreshold; got {type(self.threshold).__name__}."
            )
        cleaned_rationale = _validate_non_empty_text(
            self.rationale,
            field_name=f"levels[{self.threshold.criticality.value}].rationale",
        )
        raw_candidates: Any = self.sensitivity_candidates
        if not isinstance(raw_candidates, Sequence) or isinstance(raw_candidates, (str, bytes)):
            raise InvalidThresholdPolicyError(
                "sensitivity_candidates must be a sequence of CostParameters."
            )
        candidates: tuple[CostParameters, ...] = tuple(raw_candidates)
        if len(candidates) < MIN_SENSITIVITY_RATIOS_PER_LEVEL:
            raise InvalidThresholdPolicyError(
                f"sensitivity_candidates for {self.threshold.criticality.value!r} must contain "
                f"at least {MIN_SENSITIVITY_RATIOS_PER_LEVEL} cost ratios; got {len(candidates)}."
            )
        for idx, cand in enumerate(candidates):
            if not isinstance(cand, CostParameters):
                raise InvalidCostError(
                    f"sensitivity_candidates[{idx}] must be a CostParameters; "
                    f"got {type(cand).__name__}."
                )

        # Require strictly increasing C_FN / C_FP ratios (strictly decreasing t*).
        for prev_cand, next_cand in itertools.pairwise(candidates):
            if not (next_cand.optimal_threshold < prev_cand.optimal_threshold):
                raise InvalidThresholdPolicyError(
                    f"sensitivity_candidates for {self.threshold.criticality.value!r} must have "
                    "strictly distinct, monotonically increasing C_FN/C_FP ratios "
                    f"(strictly decreasing t*); got t*={prev_cand.optimal_threshold:.6f} "
                    f"followed by t*={next_cand.optimal_threshold:.6f}."
                )

        selected_t = self.threshold.threshold
        if not any(
            math.isclose(cand.optimal_threshold, selected_t, rel_tol=1e-12, abs_tol=1e-15)
            for cand in candidates
        ):
            raise InvalidThresholdPolicyError(
                f"sensitivity_candidates for {self.threshold.criticality.value!r} must include "
                f"the selected cost ratio (t*={selected_t:.6f})."
            )

        object.__setattr__(self, "rationale", cleaned_rationale)
        object.__setattr__(self, "sensitivity_candidates", candidates)

    @property
    def criticality(self) -> TripCriticality:
        """Bound trip criticality level."""
        return self.threshold.criticality

    @property
    def cost_fp(self) -> float:
        """False-positive cost ``C_FP``."""
        return self.threshold.cost_fp

    @property
    def cost_fn(self) -> float:
        """False-negative cost ``C_FN``."""
        return self.threshold.cost_fn

    @property
    def fn_to_fp_ratio(self) -> float:
        """Dimensionless ratio ``C_FN / C_FP``."""
        return self.threshold.costs.fn_to_fp_ratio

    @property
    def optimal_threshold(self) -> float:
        """Optimal Bayes decision threshold ``t* = C_FP / (C_FP + C_FN)``."""
        return self.threshold.threshold

    def to_dict(self) -> dict[str, Any]:
        """Serialize this level configuration into a deterministic JSON-safe dictionary."""
        selected_t = self.threshold.threshold
        return {
            "cost_fp": self.cost_fp,
            "cost_fn": self.cost_fn,
            "fn_to_fp_ratio": self.fn_to_fp_ratio,
            "threshold": selected_t,
            "rationale": self.rationale,
            "sensitivity_candidates": [
                {
                    "cost_fp": cand.cost_fp,
                    "cost_fn": cand.cost_fn,
                    "fn_to_fp_ratio": cand.fn_to_fp_ratio,
                    "threshold": cand.optimal_threshold,
                    "is_selected": math.isclose(
                        cand.optimal_threshold,
                        selected_t,
                        rel_tol=1e-12,
                        abs_tol=1e-15,
                    ),
                }
                for cand in self.sensitivity_candidates
            ],
        }

    @classmethod
    def from_dict(
        cls,
        criticality: TripCriticality,
        payload: Mapping[str, Any],
    ) -> ThresholdLevelConfig:
        """Parse and strictly validate a level entry from a decoded JSON mapping."""
        if not isinstance(criticality, TripCriticality):
            raise InvalidCriticalityError(
                f"criticality must be a TripCriticality; got {type(criticality).__name__}."
            )
        if not isinstance(payload, Mapping):
            raise InvalidThresholdPolicyError(
                f"Level config for {criticality.value!r} must be a mapping."
            )
        if "cost_fp" not in payload or "cost_fn" not in payload:
            raise InvalidCostError(
                f"Level config for {criticality.value!r} must define both 'cost_fp' and 'cost_fn'."
            )
        costs = CostParameters(cost_fp=payload["cost_fp"], cost_fn=payload["cost_fn"])
        if "threshold" in payload:
            decision = DecisionThreshold(
                criticality=criticality,
                costs=costs,
                threshold=payload["threshold"],
            )
        else:
            decision = DecisionThreshold(
                criticality=criticality,
                costs=costs,
                threshold=costs.optimal_threshold,
            )

        raw_candidates = payload.get("sensitivity_candidates")
        if not isinstance(raw_candidates, Sequence) or isinstance(raw_candidates, (str, bytes)):
            raise InvalidThresholdPolicyError(
                f"Level config for {criticality.value!r} must provide 'sensitivity_candidates'."
            )
        parsed_candidates: list[CostParameters] = []
        for idx, item in enumerate(raw_candidates):
            if not isinstance(item, Mapping):
                raise InvalidThresholdPolicyError(
                    f"sensitivity_candidates[{idx}] for {criticality.value!r} must be a mapping."
                )
            if "cost_fp" not in item or "cost_fn" not in item:
                raise InvalidCostError(
                    f"sensitivity_candidates[{idx}] for {criticality.value!r} must define "
                    "'cost_fp' and 'cost_fn'."
                )
            cand_costs = CostParameters(cost_fp=item["cost_fp"], cost_fn=item["cost_fn"])
            if "threshold" in item:
                # Validate declared threshold against formula so tampered JSON fails closed.
                DecisionThreshold(
                    criticality=criticality,
                    costs=cand_costs,
                    threshold=item["threshold"],
                )
            parsed_candidates.append(cand_costs)

        return cls(
            threshold=decision,
            rationale=payload.get("rationale"),  # type: ignore[arg-type]
            sensitivity_candidates=tuple(parsed_candidates),
        )


@dataclass(frozen=True, slots=True)
class VersionedThresholdPolicy:
    """Versioned, rationale-backed criticality threshold policy (framework-free, zero I/O).

    Wraps :class:`CriticalityThresholdPolicy` so every loaded configuration is
    guaranteed to:
    1. Cover 100% of :data:`CRITICALITY_ORDER`.
    2. Satisfy ``t* = C_FP / (C_FP + C_FN)`` with strictly positive costs.
    3. Satisfy strict monotonicity: higher criticality yields strictly lower ``t*``.
    4. Carry a written rationale and ``>= 3`` sensitivity ratios per level.
    """

    schema_version: int
    policy_version: str
    cost_unit: str
    target_column: str
    calibrator_method: str
    calibration_source: str
    policy_rationale: str
    levels: Mapping[TripCriticality, ThresholdLevelConfig]
    policy: CriticalityThresholdPolicy

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != (
            THRESHOLD_POLICY_SCHEMA_VERSION
        ):
            raise InvalidThresholdPolicyError(
                f"Unsupported threshold policy schema_version {self.schema_version!r}; "
                f"expected {THRESHOLD_POLICY_SCHEMA_VERSION}."
            )
        cleaned_version = _validate_non_empty_text(self.policy_version, field_name="policy_version")
        cleaned_unit = _validate_non_empty_text(self.cost_unit, field_name="cost_unit")
        cleaned_target = _validate_non_empty_text(self.target_column, field_name="target_column")
        cleaned_cal = _validate_non_empty_text(
            self.calibrator_method, field_name="calibrator_method"
        )
        cleaned_source = _validate_non_empty_text(
            self.calibration_source, field_name="calibration_source"
        )
        cleaned_rationale = _validate_non_empty_text(
            self.policy_rationale, field_name="policy_rationale"
        )

        if not isinstance(self.levels, Mapping):
            raise InvalidThresholdPolicyError(
                f"levels must be a Mapping; got {type(self.levels).__name__}."
            )
        expected_levels = set(CRITICALITY_ORDER)
        provided_levels = set(self.levels.keys())
        missing = [level.value for level in CRITICALITY_ORDER if level not in provided_levels]
        if missing:
            raise InvalidThresholdPolicyError(
                f"Versioned threshold policy is missing criticality level(s): {', '.join(missing)}."
            )
        extra = [repr(key) for key in provided_levels if key not in expected_levels]
        if extra:
            raise InvalidThresholdPolicyError(
                f"Versioned threshold policy contains invalid criticality key(s): "
                f"{', '.join(extra)}."
            )

        normalized_levels: dict[TripCriticality, ThresholdLevelConfig] = {}
        thresholds_map: dict[TripCriticality, DecisionThreshold] = {}
        for level in CRITICALITY_ORDER:
            spec = self.levels[level]
            if not isinstance(spec, ThresholdLevelConfig):
                raise InvalidThresholdPolicyError(
                    f"Level entry for {level.value!r} must be a ThresholdLevelConfig; "
                    f"got {type(spec).__name__}."
                )
            if spec.criticality is not level:
                raise InvalidThresholdPolicyError(
                    f"Level entry mismatch: key is {level.value!r} but "
                    f"ThresholdLevelConfig.criticality is {spec.criticality.value!r}."
                )
            normalized_levels[level] = spec
            thresholds_map[level] = spec.threshold

        validated_policy = CriticalityThresholdPolicy(thresholds=thresholds_map)
        if not isinstance(self.policy, CriticalityThresholdPolicy) or (
            self.policy != validated_policy
        ):
            raise InvalidThresholdPolicyError(
                "VersionedThresholdPolicy.policy must match the validated levels mapping."
            )

        object.__setattr__(self, "policy_version", cleaned_version)
        object.__setattr__(self, "cost_unit", cleaned_unit)
        object.__setattr__(self, "target_column", cleaned_target)
        object.__setattr__(self, "calibrator_method", cleaned_cal)
        object.__setattr__(self, "calibration_source", cleaned_source)
        object.__setattr__(self, "policy_rationale", cleaned_rationale)
        object.__setattr__(self, "levels", MappingProxyType(normalized_levels))
        object.__setattr__(self, "policy", validated_policy)

    @classmethod
    def create(
        cls,
        *,
        policy_version: str,
        target_column: str,
        calibrator_method: str,
        calibration_source: str,
        policy_rationale: str,
        levels: Mapping[TripCriticality, ThresholdLevelConfig],
        cost_unit: str = DEFAULT_THRESHOLD_COST_UNIT,
        schema_version: int = THRESHOLD_POLICY_SCHEMA_VERSION,
    ) -> VersionedThresholdPolicy:
        """Construct a validated :class:`VersionedThresholdPolicy` from level configs."""
        if not isinstance(levels, Mapping):
            raise InvalidThresholdPolicyError(
                f"levels must be a Mapping; got {type(levels).__name__}."
            )
        missing = [level.value for level in CRITICALITY_ORDER if level not in levels]
        if missing:
            raise InvalidThresholdPolicyError(
                f"Versioned threshold policy is missing criticality level(s): {', '.join(missing)}."
            )
        extra = [repr(k) for k in levels if k not in CRITICALITY_ORDER]
        if extra:
            raise InvalidThresholdPolicyError(
                f"Versioned threshold policy contains invalid criticality key(s): "
                f"{', '.join(extra)}."
            )
        thresholds: dict[TripCriticality, DecisionThreshold] = {}
        for level in CRITICALITY_ORDER:
            entry = levels[level]
            if not isinstance(entry, ThresholdLevelConfig):
                raise InvalidThresholdPolicyError(
                    f"Level entry for {level.value!r} must be a ThresholdLevelConfig; "
                    f"got {type(entry).__name__}."
                )
            thresholds[level] = entry.threshold
        policy = CriticalityThresholdPolicy(thresholds=thresholds)
        return cls(
            schema_version=schema_version,
            policy_version=policy_version,
            cost_unit=cost_unit,
            target_column=target_column,
            calibrator_method=calibrator_method,
            calibration_source=calibration_source,
            policy_rationale=policy_rationale,
            levels=levels,
            policy=policy,
        )

    def for_criticality(self, criticality: TripCriticality) -> DecisionThreshold:
        """Return the :class:`DecisionThreshold` configured for ``criticality``."""
        return self.policy.for_criticality(criticality)

    def level_config(self, criticality: TripCriticality) -> ThresholdLevelConfig:
        """Return the full :class:`ThresholdLevelConfig` for ``criticality``."""
        if not isinstance(criticality, TripCriticality):
            raise InvalidCriticalityError(
                f"criticality must be a TripCriticality; got {type(criticality).__name__}."
            )
        return self.levels[criticality]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the policy to a deterministic JSON-safe dictionary."""
        return {
            "schema_version": self.schema_version,
            "policy_version": self.policy_version,
            "cost_unit": self.cost_unit,
            "target_column": self.target_column,
            "calibrator_method": self.calibrator_method,
            "calibration_source": self.calibration_source,
            "holdout_rows_accessed": 0,
            "policy_rationale": self.policy_rationale,
            "levels": {level.value: self.levels[level].to_dict() for level in CRITICALITY_ORDER},
        }

    def canonical_sha256(self) -> str:
        """Return the SHA-256 hex digest of the canonical JSON policy representation."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VersionedThresholdPolicy:
        """Parse and validate a :class:`VersionedThresholdPolicy` from a JSON mapping."""
        if not isinstance(payload, Mapping):
            raise InvalidThresholdPolicyError("Threshold policy payload must be a JSON object.")

        holdout_rows = payload.get("holdout_rows_accessed", 0)
        if isinstance(holdout_rows, bool) or holdout_rows != 0:
            raise InvalidThresholdPolicyError(
                "Threshold policy must never be tuned on 2026 holdout data; "
                f"got holdout_rows_accessed={holdout_rows!r}."
            )

        raw_levels = payload.get("levels")
        if not isinstance(raw_levels, Mapping):
            raise InvalidThresholdPolicyError("Threshold policy must contain a 'levels' object.")

        parsed_levels: dict[TripCriticality, ThresholdLevelConfig] = {}
        for raw_key, raw_entry in raw_levels.items():
            level = TripCriticality.from_str(raw_key)
            if level in parsed_levels:
                raise InvalidThresholdPolicyError(
                    f"Duplicate criticality level {level.value!r} in threshold policy."
                )
            parsed_levels[level] = ThresholdLevelConfig.from_dict(level, raw_entry)

        return cls.create(
            schema_version=payload.get("schema_version"),  # type: ignore[arg-type]
            policy_version=payload.get("policy_version"),  # type: ignore[arg-type]
            cost_unit=payload.get("cost_unit", DEFAULT_THRESHOLD_COST_UNIT),
            target_column=payload.get("target_column"),  # type: ignore[arg-type]
            calibrator_method=payload.get("calibrator_method"),  # type: ignore[arg-type]
            calibration_source=payload.get("calibration_source"),  # type: ignore[arg-type]
            policy_rationale=payload.get("policy_rationale"),  # type: ignore[arg-type]
            levels=parsed_levels,
        )
