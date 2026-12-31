"""Versioned T-2 h causal feature registry and schema invariants (stdlib only).

Defines the immutable, pure-Python domain catalog of all model features across
the MLflow ablation ladder (Steps 1-3), recording for every feature:
- Authoritative source stream,
- Exact causal availability regime and mathematical cutoff expression
  (explicitly separating operated delay completion ``arr_act_utc <= cutoff_utc -
  history_lag`` from the mandatory 48-hour cancellation resolution buffer
  ``max(dep_sched_utc, arr_sched_utc) <= cutoff_utc - max(history_lag, 48h)``),
- Whether real-time operational telemetry beyond retrospective ANAC VRA is required,
- Expected logical dtype, categorical role, nullability, hard mathematical/physical
  value bounds (avoiding brittle empirical bounds that could break unseen 2026
  holdout rows), physical unit, and human-readable TreeSHAP driver label (``M1-11``).

Join keys (``flight_key``), target/outcome columns, and ``_``-prefixed internal
audit helper columns are structurally excluded from the feature catalog.

Allowed dependencies:
    Python standard library and ``flight_ml.domain`` only. Zero disk I/O.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from flight_ml.domain.entities import FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
from flight_ml.domain.errors import (
    InvalidFeatureParameterError,
    InvalidSnapshotError,
    PostCutoffFeatureError,
)

FEATURE_REGISTRY_VERSION: str = "v1.0.0"
REFERENCE_V1_FEATURE_COUNT: int = 55

# Canonical join key strictly excluded from model feature matrices.
FLIGHT_KEY_COLUMN: str = "flight_key"

# Internal observation-timestamp audit helper columns (never allowed as features).
FORBIDDEN_OBSERVATION_HELPER_COLUMNS: frozenset[str] = frozenset(
    {
        "_origin_metar_valid_utc",
        "_dest_metar_valid_utc",
        "_max_network_dep_act_utc",
        "_max_network_arr_act_utc",
    }
)


class FeatureStep(StrEnum):
    """Cumulative ablation ladder step introducing a feature (aligned with M1-09)."""

    STEP_1_SCHEDULE_HISTORY = "step_1_schedule_history"
    STEP_2_NETWORK_CASCADE = "step_2_network_cascade"
    STEP_3_WEATHER_METAR = "step_3_weather_metar"


_STEP_ORDER: Mapping[FeatureStep, int] = MappingProxyType(
    {
        FeatureStep.STEP_1_SCHEDULE_HISTORY: 1,
        FeatureStep.STEP_2_NETWORK_CASCADE: 2,
        FeatureStep.STEP_3_WEATHER_METAR: 3,
    }
)


class FeatureFamily(StrEnum):
    """Logical domain grouping for reconciliation, governance, and reporting."""

    SCHEDULE_EQUIPMENT = "schedule_equipment"
    ROUTE_AIRPORT = "route_airport"
    CALENDAR_HOLIDAY = "calendar_holiday"
    HISTORICAL_DELAY = "historical_delay"
    HISTORICAL_CANCELLATION = "historical_cancellation"
    NETWORK_DEPARTURE = "network_departure"
    NETWORK_ARRIVAL = "network_arrival"
    WEATHER_ORIGIN = "weather_origin"
    WEATHER_DEST = "weather_dest"
    WEATHER_COMPOSITE = "weather_composite"


class FeatureSource(StrEnum):
    """Authoritative upstream dataset or telemetry stream feeding a feature."""

    ANAC_VRA_SCHEDULE = "anac_vra_schedule"
    OURAIRPORTS_BR = "ourairports_br"
    HOLIDAYS_BR = "holidays_br"
    ANAC_VRA_OPERATED_HISTORY = "anac_vra_operated_history"
    ANAC_VRA_SCHEDULED_HISTORY = "anac_vra_scheduled_history"
    LIVE_FLIGHT_MOVEMENTS_DEP = "live_flight_movements_dep"
    LIVE_FLIGHT_MOVEMENTS_ARR = "live_flight_movements_arr"
    IEM_ASOS_METAR_ORIGIN = "iem_asos_metar_origin"
    IEM_ASOS_METAR_DEST = "iem_asos_metar_dest"
    IEM_ASOS_METAR_COMPOSITE = "iem_asos_metar_composite"


class FeatureAvailability(StrEnum):
    """Causal availability regime proving when a feature's inputs are observable."""

    PUBLISHED_SCHEDULE = "published_schedule"
    STATIC_REFERENCE = "static_reference"
    COMPLETED_OPERATED_HISTORY = "completed_operated_history"
    RESOLVED_SCHEDULED_HISTORY_48H = "resolved_scheduled_history_48h"
    ACTUAL_DEPARTURE_T_MINUS_2H = "actual_departure_t_minus_2h"
    ACTUAL_ARRIVAL_T_MINUS_2H = "actual_arrival_t_minus_2h"
    METAR_ASOF_T_MINUS_2H = "metar_asof_t_minus_2h"


class FeatureDtype(StrEnum):
    """Canonical physical dtype expected in Polars feature matrices."""

    STRING = "string"
    INT8 = "int8"
    INT16 = "int16"
    INT64 = "int64"
    FLOAT64 = "float64"


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Immutable metadata and invariant specification for one causal model feature."""

    name: str
    step: FeatureStep
    family: FeatureFamily
    source: FeatureSource
    availability: FeatureAvailability
    availability_expression: str
    requires_live_feed: bool
    dtype: FeatureDtype
    is_categorical: bool
    nullable: bool
    unit: str
    label: str
    min_value: float | None = None
    max_value: float | None = None
    is_binary_flag: bool = False
    reconciliation_note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise InvalidFeatureParameterError("FeatureSpec.name must be a non-empty string.")
        cleaned_name = self.name.strip()
        if cleaned_name != self.name or any(ch.isspace() for ch in cleaned_name):
            raise InvalidFeatureParameterError(
                f"FeatureSpec.name must not contain leading/trailing or inner whitespace: "
                f"{self.name!r}."
            )
        lowered = cleaned_name.lower()
        if lowered == FLIGHT_KEY_COLUMN:
            raise InvalidFeatureParameterError(
                f"Join key {FLIGHT_KEY_COLUMN!r} must remain outside the model feature registry."
            )
        if (
            lowered in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
            or lowered in FORBIDDEN_OBSERVATION_HELPER_COLUMNS
        ):
            raise PostCutoffFeatureError((cleaned_name,))
        if cleaned_name.startswith("_"):
            raise PostCutoffFeatureError((cleaned_name,))

        if not isinstance(self.step, FeatureStep):
            raise InvalidFeatureParameterError(
                f"FeatureSpec.step must be a FeatureStep; got {type(self.step).__name__}."
            )
        if not isinstance(self.family, FeatureFamily):
            raise InvalidFeatureParameterError(
                f"FeatureSpec.family must be a FeatureFamily; got {type(self.family).__name__}."
            )
        if not isinstance(self.source, FeatureSource):
            raise InvalidFeatureParameterError(
                f"FeatureSpec.source must be a FeatureSource; got {type(self.source).__name__}."
            )
        if not isinstance(self.availability, FeatureAvailability):
            raise InvalidFeatureParameterError(
                "FeatureSpec.availability must be a FeatureAvailability; "
                f"got {type(self.availability).__name__}."
            )
        if (
            not isinstance(self.availability_expression, str)
            or not self.availability_expression.strip()
        ):
            raise InvalidFeatureParameterError(
                f"FeatureSpec[{cleaned_name!r}].availability_expression must be non-empty."
            )
        if not isinstance(self.requires_live_feed, bool):
            raise InvalidFeatureParameterError(
                f"FeatureSpec[{cleaned_name!r}].requires_live_feed must be a bool."
            )
        if not isinstance(self.dtype, FeatureDtype):
            raise InvalidFeatureParameterError(
                f"FeatureSpec.dtype must be a FeatureDtype; got {type(self.dtype).__name__}."
            )
        if not isinstance(self.is_categorical, bool):
            raise InvalidFeatureParameterError(
                f"FeatureSpec[{cleaned_name!r}].is_categorical must be a bool."
            )
        if self.is_categorical and self.dtype is not FeatureDtype.STRING:
            raise InvalidFeatureParameterError(
                f"Categorical feature {cleaned_name!r} must have dtype STRING; got {self.dtype!r}."
            )
        if not isinstance(self.nullable, bool):
            raise InvalidFeatureParameterError(
                f"FeatureSpec[{cleaned_name!r}].nullable must be a bool."
            )
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise InvalidFeatureParameterError(
                f"FeatureSpec[{cleaned_name!r}].unit must be non-empty."
            )
        if not isinstance(self.label, str) or not self.label.strip():
            raise InvalidFeatureParameterError(
                f"FeatureSpec[{cleaned_name!r}].label must be non-empty."
            )
        if not isinstance(self.is_binary_flag, bool):
            raise InvalidFeatureParameterError(
                f"FeatureSpec[{cleaned_name!r}].is_binary_flag must be a bool."
            )

        min_val: float | None = None
        if self.min_value is not None:
            if isinstance(self.min_value, bool) or not isinstance(self.min_value, (int, float)):
                raise InvalidFeatureParameterError(
                    f"FeatureSpec[{cleaned_name!r}].min_value must be a finite number or None."
                )
            min_val = float(self.min_value)
            if not math.isfinite(min_val):
                raise InvalidFeatureParameterError(
                    f"FeatureSpec[{cleaned_name!r}].min_value must be finite."
                )

        max_val: float | None = None
        if self.max_value is not None:
            if isinstance(self.max_value, bool) or not isinstance(self.max_value, (int, float)):
                raise InvalidFeatureParameterError(
                    f"FeatureSpec[{cleaned_name!r}].max_value must be a finite number or None."
                )
            max_val = float(self.max_value)
            if not math.isfinite(max_val):
                raise InvalidFeatureParameterError(
                    f"FeatureSpec[{cleaned_name!r}].max_value must be finite."
                )

        if min_val is not None and max_val is not None and min_val > max_val:
            raise InvalidFeatureParameterError(
                f"FeatureSpec[{cleaned_name!r}] has min_value ({min_val}) > max_value ({max_val})."
            )
        if self.is_categorical and (min_val is not None or max_val is not None):
            raise InvalidFeatureParameterError(
                f"Categorical feature {cleaned_name!r} must not declare numeric bounds."
            )
        if self.is_binary_flag and (min_val != 0.0 or max_val != 1.0):
            raise InvalidFeatureParameterError(
                f"Binary flag feature {cleaned_name!r} must declare bounds [0.0, 1.0]."
            )

        object.__setattr__(self, "availability_expression", self.availability_expression.strip())
        object.__setattr__(self, "unit", self.unit.strip())
        object.__setattr__(self, "label", self.label.strip())
        object.__setattr__(self, "min_value", min_val)
        object.__setattr__(self, "max_value", max_val)
        object.__setattr__(self, "reconciliation_note", self.reconciliation_note.strip())

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible mapping."""
        return {
            "availability": self.availability.value,
            "availability_expression": self.availability_expression,
            "dtype": self.dtype.value,
            "family": self.family.value,
            "is_binary_flag": self.is_binary_flag,
            "is_categorical": self.is_categorical,
            "label": self.label,
            "max_value": self.max_value,
            "min_value": self.min_value,
            "name": self.name,
            "nullable": self.nullable,
            "reconciliation_note": self.reconciliation_note,
            "requires_live_feed": self.requires_live_feed,
            "source": self.source.value,
            "step": self.step.value,
            "unit": self.unit,
        }


@dataclass(frozen=True, slots=True)
class ReconciliationGroup:
    """Honest accounting of a v2.2 feature block against the aggregate 55-feature v1 reference."""

    group_id: str
    step: FeatureStep
    v2_2_feature_count: int
    feature_names: tuple[str, ...]
    rationale: str

    def __post_init__(self) -> None:
        if not isinstance(self.group_id, str) or not self.group_id.strip():
            raise InvalidFeatureParameterError("ReconciliationGroup.group_id must be non-empty.")
        if not isinstance(self.step, FeatureStep):
            raise InvalidFeatureParameterError("ReconciliationGroup.step must be a FeatureStep.")
        if self.v2_2_feature_count != len(self.feature_names):
            raise InvalidFeatureParameterError(
                f"ReconciliationGroup[{self.group_id!r}] count mismatch: "
                f"{self.v2_2_feature_count} != {len(self.feature_names)}."
            )
        if not isinstance(self.rationale, str) or not self.rationale.strip():
            raise InvalidFeatureParameterError("ReconciliationGroup.rationale must be non-empty.")
        object.__setattr__(self, "group_id", self.group_id.strip())
        object.__setattr__(self, "rationale", self.rationale.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "group_id": self.group_id,
            "rationale": self.rationale,
            "step": self.step.value,
            "v2_2_feature_count": self.v2_2_feature_count,
        }


@dataclass(frozen=True)
class FeatureRegistry:
    """Immutable, versioned catalog of causal model features and reconciliation metadata."""

    version: str
    features: tuple[FeatureSpec, ...]
    reference_v1_feature_count: int
    reconciliation_policy: str
    reconciliation_groups: tuple[ReconciliationGroup, ...]
    snapshot_metar_missing_column: str
    snapshot_historical_cancellation_rate_column: str
    _by_name: Mapping[str, FeatureSpec]
    schema_hash: str

    def __init__(
        self,
        *,
        version: str,
        features: Sequence[FeatureSpec],
        reference_v1_feature_count: int = REFERENCE_V1_FEATURE_COUNT,
        reconciliation_policy: str,
        reconciliation_groups: Sequence[ReconciliationGroup],
        snapshot_metar_missing_column: str = "metar_missing",
        snapshot_historical_cancellation_rate_column: str = "route_cancel_rate_30d",
    ) -> None:
        if not isinstance(version, str) or not version.strip():
            raise InvalidFeatureParameterError("FeatureRegistry.version must be non-empty.")
        clean_version = version.strip()

        if (
            isinstance(reference_v1_feature_count, bool)
            or not isinstance(reference_v1_feature_count, int)
            or reference_v1_feature_count <= 0
        ):
            raise InvalidFeatureParameterError(
                "reference_v1_feature_count must be a positive integer."
            )
        if not isinstance(reconciliation_policy, str) or not reconciliation_policy.strip():
            raise InvalidFeatureParameterError("reconciliation_policy must be non-empty.")

        feature_tuple = tuple(features)
        if not feature_tuple:
            raise InvalidFeatureParameterError(
                "FeatureRegistry must contain at least one FeatureSpec."
            )

        by_name: dict[str, FeatureSpec] = {}
        seen_lower: set[str] = set()
        prev_step_rank = 0
        for spec in feature_tuple:
            if not isinstance(spec, FeatureSpec):
                raise InvalidFeatureParameterError(
                    f"Expected FeatureSpec entry; got {type(spec).__name__}."
                )
            lowered = spec.name.lower()
            if lowered in seen_lower:
                raise InvalidFeatureParameterError(
                    f"Duplicate feature name (case-insensitive): {spec.name!r}."
                )
            seen_lower.add(lowered)
            by_name[spec.name] = spec

            step_rank = _STEP_ORDER[spec.step]
            if step_rank < prev_step_rank:
                raise InvalidFeatureParameterError(
                    f"Feature {spec.name!r} ({spec.step.value}) appears after a later ablation "
                    "step; features must be ordered cumulatively by Step 1 -> Step 2 -> Step 3."
                )
            prev_step_rank = step_rank

        if snapshot_metar_missing_column not in by_name:
            raise InvalidFeatureParameterError(
                f"Designated snapshot_metar_missing_column {snapshot_metar_missing_column!r} "
                "is not registered in FeatureRegistry."
            )
        if snapshot_historical_cancellation_rate_column not in by_name:
            raise InvalidFeatureParameterError(
                "Designated snapshot_historical_cancellation_rate_column "
                f"{snapshot_historical_cancellation_rate_column!r} is not registered."
            )

        groups_tuple = tuple(reconciliation_groups)
        reconciled_names: list[str] = []
        for grp in groups_tuple:
            reconciled_names.extend(grp.feature_names)
        if tuple(reconciled_names) != tuple(spec.name for spec in feature_tuple):
            raise InvalidFeatureParameterError(
                "reconciliation_groups must partition all registered features 1-to-1 in order."
            )

        canonical_payload = {
            "features": [spec.to_dict() for spec in feature_tuple],
            "reference_v1_feature_count": reference_v1_feature_count,
            "snapshot_historical_cancellation_rate_column": (
                snapshot_historical_cancellation_rate_column
            ),
            "snapshot_metar_missing_column": snapshot_metar_missing_column,
            "version": clean_version,
        }
        digest = hashlib.sha256(
            json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        object.__setattr__(self, "version", clean_version)
        object.__setattr__(self, "features", feature_tuple)
        object.__setattr__(self, "reference_v1_feature_count", reference_v1_feature_count)
        object.__setattr__(self, "reconciliation_policy", reconciliation_policy.strip())
        object.__setattr__(self, "reconciliation_groups", groups_tuple)
        object.__setattr__(self, "snapshot_metar_missing_column", snapshot_metar_missing_column)
        object.__setattr__(
            self,
            "snapshot_historical_cancellation_rate_column",
            snapshot_historical_cancellation_rate_column,
        )
        object.__setattr__(self, "_by_name", MappingProxyType(by_name))
        object.__setattr__(self, "schema_hash", digest)

    @property
    def total_feature_count(self) -> int:
        """Total number of registered causal model features (Step 3 full set)."""
        return len(self.features)

    @property
    def delta_vs_v1_reference(self) -> int:
        """Signed net feature count delta relative to the 55-feature v1 reference."""
        return len(self.features) - self.reference_v1_feature_count

    def specs_for_step(
        self,
        step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
    ) -> tuple[FeatureSpec, ...]:
        """Return all cumulative :class:`FeatureSpec` entries up to and including ``step``."""
        if not isinstance(step, FeatureStep):
            raise InvalidFeatureParameterError(
                f"step must be a FeatureStep; got {type(step).__name__}."
            )
        target_rank = _STEP_ORDER[step]
        return tuple(spec for spec in self.features if _STEP_ORDER[spec.step] <= target_rank)

    def columns_for_step(
        self,
        step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
    ) -> tuple[str, ...]:
        """Return the exact ordered feature column names for ablation ``step``."""
        return tuple(spec.name for spec in self.specs_for_step(step))

    def categorical_columns(
        self,
        step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
    ) -> tuple[str, ...]:
        """Return the ordered categorical feature names for ablation ``step``."""
        return tuple(spec.name for spec in self.specs_for_step(step) if spec.is_categorical)

    def numeric_columns(
        self,
        step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
    ) -> tuple[str, ...]:
        """Return the ordered numeric feature names for ablation ``step``."""
        return tuple(spec.name for spec in self.specs_for_step(step) if not spec.is_categorical)

    def get(self, name: str) -> FeatureSpec:
        """Lookup a registered :class:`FeatureSpec` by exact canonical column name."""
        spec = self._by_name.get(name)
        if spec is None:
            raise KeyError(f"Feature {name!r} is not registered in {self.version}.")
        return spec

    def treeshap_label(self, name: str) -> str:
        """Return the human-readable TreeSHAP driver label for ``name`` (used in M1-11)."""
        return self.get(name).label

    def validate_column_names(
        self,
        columns: Sequence[str],
        *,
        step: FeatureStep = FeatureStep.STEP_3_WEATHER_METAR,
        allow_flight_key: bool = True,
    ) -> None:
        """Validate column names strictly against forbidden denylists and registry order.

        Rejection priority:
        1. Any column matching :data:`FORBIDDEN_POST_CUTOFF_FEATURE_NAMES`,
           :data:`FORBIDDEN_OBSERVATION_HELPER_COLUMNS`, or starting with ``"_"``
           (case-insensitive) raises :class:`PostCutoffFeatureError`.
        2. Exact column sequence must equal ``("flight_key", *columns_for_step(step))``
           when ``allow_flight_key=True`` (if ``flight_key`` is present at index 0) or
           exact ``columns_for_step(step)`` when ``allow_flight_key=False``; any
           unregistered, missing, duplicate, or reordered column raises
           :class:`InvalidSnapshotError`.
        """
        col_tuple = tuple(columns)
        forbidden_found = tuple(
            sorted(
                {
                    col
                    for col in col_tuple
                    if col.strip().lower() in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
                    or col.strip().lower() in FORBIDDEN_OBSERVATION_HELPER_COLUMNS
                    or col.strip().startswith("_")
                }
            )
        )
        if forbidden_found:
            raise PostCutoffFeatureError(forbidden_found)

        expected_features = self.columns_for_step(step)
        if allow_flight_key:
            valid_targets = (
                expected_features,
                (FLIGHT_KEY_COLUMN, *expected_features),
            )
            if col_tuple not in valid_targets:
                raise InvalidSnapshotError(
                    f"Feature matrix column mismatch for {step.value} ({self.version}): "
                    f"expected {len(expected_features)} feature columns "
                    f"(optionally prefixed by '{FLIGHT_KEY_COLUMN}'), "
                    f"got {len(col_tuple)} column(s): {col_tuple!r}."
                )
        else:
            if FLIGHT_KEY_COLUMN in col_tuple:
                raise InvalidSnapshotError(
                    f"Join key '{FLIGHT_KEY_COLUMN}' is not allowed in model feature matrix "
                    "when allow_flight_key=False."
                )
            if col_tuple != expected_features:
                raise InvalidSnapshotError(
                    f"Feature matrix column mismatch for {step.value} ({self.version}): "
                    f"expected exact {len(expected_features)} registered features, "
                    f"got {len(col_tuple)} column(s): {col_tuple!r}."
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete versioned registry to a deterministic dictionary."""
        return {
            "delta_vs_v1_reference": self.delta_vs_v1_reference,
            "feature_counts_by_step": {
                FeatureStep.STEP_1_SCHEDULE_HISTORY.value: len(
                    self.columns_for_step(FeatureStep.STEP_1_SCHEDULE_HISTORY)
                ),
                FeatureStep.STEP_2_NETWORK_CASCADE.value: len(
                    self.columns_for_step(FeatureStep.STEP_2_NETWORK_CASCADE)
                ),
                FeatureStep.STEP_3_WEATHER_METAR.value: len(
                    self.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
                ),
            },
            "features": [spec.to_dict() for spec in self.features],
            "join_key_excluded_from_features": FLIGHT_KEY_COLUMN,
            "reconciliation_groups": [grp.to_dict() for grp in self.reconciliation_groups],
            "reconciliation_policy": self.reconciliation_policy,
            "reference_v1_feature_count": self.reference_v1_feature_count,
            "schema_hash": self.schema_hash,
            "snapshot_historical_cancellation_rate_column": (
                self.snapshot_historical_cancellation_rate_column
            ),
            "snapshot_metar_missing_column": self.snapshot_metar_missing_column,
            "total_feature_count": self.total_feature_count,
            "version": self.version,
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize to canonical UTF-8 JSON with trailing newline (zero disk I/O)."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True) + "\n"


# ---------------------------------------------------------------------------
# Canonical v1.0.0 Causal Feature Catalog (77 Features: 38 + 20 + 19)
# ---------------------------------------------------------------------------

_V1_FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    # --- Step 1: Schedule & Equipment (10: 4 categorical + 6 numeric) ---
    FeatureSpec(
        name="airline_icao",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.SCHEDULE_EQUIPMENT,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="published_schedule <= dep_sched_utc - 2h",
        requires_live_feed=False,
        dtype=FeatureDtype.STRING,
        is_categorical=True,
        nullable=False,
        unit="icao_code",
        label="Operating airline (ICAO)",
        reconciliation_note="Core schedule identity feature.",
    ),
    FeatureSpec(
        name="origin_icao",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.SCHEDULE_EQUIPMENT,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="published_schedule <= dep_sched_utc - 2h",
        requires_live_feed=False,
        dtype=FeatureDtype.STRING,
        is_categorical=True,
        nullable=False,
        unit="icao_code",
        label="Origin airport (canonical ICAO)",
        reconciliation_note="Core schedule identity feature (canonicalized via OurAirports).",
    ),
    FeatureSpec(
        name="dest_icao",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.SCHEDULE_EQUIPMENT,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="published_schedule <= dep_sched_utc - 2h",
        requires_live_feed=False,
        dtype=FeatureDtype.STRING,
        is_categorical=True,
        nullable=False,
        unit="icao_code",
        label="Destination airport (canonical ICAO)",
        reconciliation_note="Core schedule identity feature (canonicalized via OurAirports).",
    ),
    FeatureSpec(
        name="equipment_model",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.SCHEDULE_EQUIPMENT,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="published_schedule <= dep_sched_utc - 2h",
        requires_live_feed=False,
        dtype=FeatureDtype.STRING,
        is_categorical=True,
        nullable=False,
        unit="icao_equipment_code",
        label="Scheduled aircraft equipment type",
        reconciliation_note="Core schedule equipment feature (UNKNOWN fallback).",
    ),
    FeatureSpec(
        name="dur_sched_min",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.SCHEDULE_EQUIPMENT,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="arr_sched_utc - dep_sched_utc (published schedule)",
        requires_live_feed=False,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="minutes",
        label="Scheduled block duration (min)",
        reconciliation_note="Core schedule feature (unbounded lower bound for 0-min VRA edge).",
    ),
    FeatureSpec(
        name="dep_hour_brt",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.SCHEDULE_EQUIPMENT,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="hour(dep_sched_utc - 3h) (published schedule)",
        requires_live_feed=False,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="hour_0_23_brt",
        label="Scheduled departure hour (BRT)",
        min_value=0.0,
        max_value=23.0,
        reconciliation_note="Core BRT wall-clock departure hour.",
    ),
    FeatureSpec(
        name="dep_tod_sin",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.SCHEDULE_EQUIPMENT,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="sin(2*pi * minute_of_day_brt / 1440)",
        requires_live_feed=False,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="sin_radians",
        label="Scheduled departure time-of-day (sine)",
        min_value=-1.0,
        max_value=1.0,
        reconciliation_note="Sub-hour cyclical time-of-day encoding.",
    ),
    FeatureSpec(
        name="dep_tod_cos",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.SCHEDULE_EQUIPMENT,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="cos(2*pi * minute_of_day_brt / 1440)",
        requires_live_feed=False,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="cos_radians",
        label="Scheduled departure time-of-day (cosine)",
        min_value=-1.0,
        max_value=1.0,
        reconciliation_note="Sub-hour cyclical time-of-day encoding.",
    ),
    FeatureSpec(
        name="seat_count",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.SCHEDULE_EQUIPMENT,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="published_schedule <= dep_sched_utc - 2h (<= 0 -> null)",
        requires_live_feed=False,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="seats",
        label="Scheduled aircraft seat capacity",
        min_value=1.0,
        reconciliation_note="Published seat count with invalid <= 0 mapped to null.",
    ),
    FeatureSpec(
        name="is_codeshare",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.SCHEDULE_EQUIPMENT,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="published_schedule <= dep_sched_utc - 2h",
        requires_live_feed=False,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Codeshare flight indicator",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Published schedule codeshare flag.",
    ),
    # --- Step 1: Route & Airport Geography/Hub (6 numeric) ---
    FeatureSpec(
        name="route_distance_km",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.ROUTE_AIRPORT,
        source=FeatureSource.OURAIRPORTS_BR,
        availability=FeatureAvailability.STATIC_REFERENCE,
        availability_expression="static WGS-84 Haversine distance from OurAirports coordinates",
        requires_live_feed=False,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="km",
        label="Great-circle route distance (km)",
        min_value=0.0,
        reconciliation_note="Static airport-pair geometry.",
    ),
    FeatureSpec(
        name="sched_block_min_per_100km",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.ROUTE_AIRPORT,
        source=FeatureSource.OURAIRPORTS_BR,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="dur_sched_min / (route_distance_km / 100) (schedule + static)",
        requires_live_feed=False,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="min_per_100km",
        label="Scheduled block padding per 100 km",
        min_value=0.0,
        reconciliation_note="Captures schedule buffer slack per unit distance.",
    ),
    FeatureSpec(
        name="origin_elevation_ft",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.ROUTE_AIRPORT,
        source=FeatureSource.OURAIRPORTS_BR,
        availability=FeatureAvailability.STATIC_REFERENCE,
        availability_expression="static OurAirports elevation_ft for origin_icao",
        requires_live_feed=False,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="feet_msl",
        label="Origin airport elevation (ft MSL)",
        reconciliation_note="Static OurAirports altitude (unbounded for coastal/negative edge).",
    ),
    FeatureSpec(
        name="dest_elevation_ft",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.ROUTE_AIRPORT,
        source=FeatureSource.OURAIRPORTS_BR,
        availability=FeatureAvailability.STATIC_REFERENCE,
        availability_expression="static OurAirports elevation_ft for dest_icao",
        requires_live_feed=False,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="feet_msl",
        label="Destination airport elevation (ft MSL)",
        reconciliation_note="Static OurAirports altitude (unbounded for coastal/negative edge).",
    ),
    FeatureSpec(
        name="origin_is_metro_hub",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.ROUTE_AIRPORT,
        source=FeatureSource.OURAIRPORTS_BR,
        availability=FeatureAvailability.STATIC_REFERENCE,
        availability_expression="origin_icao in {SBSP, SBGR, SBKP, SBRJ, SBGL}",
        requires_live_feed=False,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Origin is SP/RJ metropolitan hub",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note=(
            "SP/RJ metropolitan complex indicator aligned with M2-06 backup groups."
        ),
    ),
    FeatureSpec(
        name="dest_is_metro_hub",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.ROUTE_AIRPORT,
        source=FeatureSource.OURAIRPORTS_BR,
        availability=FeatureAvailability.STATIC_REFERENCE,
        availability_expression="dest_icao in {SBSP, SBGR, SBKP, SBRJ, SBGL}",
        requires_live_feed=False,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Destination is SP/RJ metropolitan hub",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note=(
            "SP/RJ metropolitan complex indicator aligned with M2-06 backup groups."
        ),
    ),
    # --- Step 1: Calendar & Statutory Holidays in BRT (9 numeric) ---
    FeatureSpec(
        name="dep_dow_brt",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.CALENDAR_HOLIDAY,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="iso_weekday(date(dep_sched_utc - 3h)) in 1..7",
        requires_live_feed=False,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="iso_weekday_1_7",
        label="Departure day of week (BRT)",
        min_value=1.0,
        max_value=7.0,
        reconciliation_note="ISO weekday in BRT.",
    ),
    FeatureSpec(
        name="is_weekend_brt",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.CALENDAR_HOLIDAY,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="dep_dow_brt in {6, 7}",
        requires_live_feed=False,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Weekend departure indicator (BRT)",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Weekend indicator in BRT.",
    ),
    FeatureSpec(
        name="dep_doy_sin",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.CALENDAR_HOLIDAY,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="sin(2*pi * (doy_brt - 1) / days_in_year)",
        requires_live_feed=False,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="sin_radians",
        label="Annual seasonality day-of-year (sine)",
        min_value=-1.0,
        max_value=1.0,
        reconciliation_note="Leap-year-aware annual cyclical encoding.",
    ),
    FeatureSpec(
        name="dep_doy_cos",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.CALENDAR_HOLIDAY,
        source=FeatureSource.ANAC_VRA_SCHEDULE,
        availability=FeatureAvailability.PUBLISHED_SCHEDULE,
        availability_expression="cos(2*pi * (doy_brt - 1) / days_in_year)",
        requires_live_feed=False,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="cos_radians",
        label="Annual seasonality day-of-year (cosine)",
        min_value=-1.0,
        max_value=1.0,
        reconciliation_note="Leap-year-aware annual cyclical encoding.",
    ),
    FeatureSpec(
        name="is_holiday_brt",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.CALENDAR_HOLIDAY,
        source=FeatureSource.HOLIDAYS_BR,
        availability=FeatureAvailability.STATIC_REFERENCE,
        availability_expression="date(dep_sched_utc - 3h) in statutory BR federal holidays",
        requires_live_feed=False,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Brazilian federal holiday indicator",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Deterministic statutory Brazilian holiday flag.",
    ),
    FeatureSpec(
        name="is_holiday_eve_brt",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.CALENDAR_HOLIDAY,
        source=FeatureSource.HOLIDAYS_BR,
        availability=FeatureAvailability.STATIC_REFERENCE,
        availability_expression="date(dep_sched_utc - 3h) + 1d in statutory BR federal holidays",
        requires_live_feed=False,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Day before Brazilian federal holiday",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note=(
            "Cross-year statutory holiday eve indicator (2025-12-31 sees 2026-01-01)."
        ),
    ),
    FeatureSpec(
        name="is_day_after_holiday_brt",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.CALENDAR_HOLIDAY,
        source=FeatureSource.HOLIDAYS_BR,
        availability=FeatureAvailability.STATIC_REFERENCE,
        availability_expression="date(dep_sched_utc - 3h) - 1d in statutory BR federal holidays",
        requires_live_feed=False,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Day after Brazilian federal holiday",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Post-holiday return peak indicator.",
    ),
    FeatureSpec(
        name="is_bridge_day_brt",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.CALENDAR_HOLIDAY,
        source=FeatureSource.HOLIDAYS_BR,
        availability=FeatureAvailability.STATIC_REFERENCE,
        availability_expression="non-holiday Fri after Thu holiday or Mon before Tue holiday",
        requires_live_feed=False,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Brazilian holiday bridge day (emenda)",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Brazilian extended-weekend demand surge indicator.",
    ),
    FeatureSpec(
        name="days_to_nearest_holiday_brt",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.CALENDAR_HOLIDAY,
        source=FeatureSource.HOLIDAYS_BR,
        availability=FeatureAvailability.STATIC_REFERENCE,
        availability_expression="min(|dep_date_brt - nearest_holiday|, 30)",
        requires_live_feed=False,
        dtype=FeatureDtype.INT16,
        is_categorical=False,
        nullable=False,
        unit="days",
        label="Days to nearest Brazilian holiday (capped at 30)",
        min_value=0.0,
        max_value=30.0,
        reconciliation_note="Unsigned proximity to nearest statutory federal holiday.",
    ),
    # --- Step 1: Historical Operated Delay Rates & Stationary Counts (9 numeric) ---
    FeatureSpec(
        name="route_clean_count_30d",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_DELAY,
        source=FeatureSource.ANAC_VRA_OPERATED_HISTORY,
        availability=FeatureAvailability.COMPLETED_OPERATED_HISTORY,
        availability_expression=(
            "arr_act_utc in (cutoff_utc - history_lag - 30d, cutoff_utc - history_lag]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT64,
        is_categorical=False,
        nullable=False,
        unit="flights",
        label="Route operated flight count (past 30 days)",
        min_value=0.0,
        reconciliation_note=(
            "Stationary 30d count replacing monotonically drifting expanding count."
        ),
    ),
    FeatureSpec(
        name="airline_clean_count_30d",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_DELAY,
        source=FeatureSource.ANAC_VRA_OPERATED_HISTORY,
        availability=FeatureAvailability.COMPLETED_OPERATED_HISTORY,
        availability_expression=(
            "arr_act_utc in (cutoff_utc - history_lag - 30d, cutoff_utc - history_lag]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT64,
        is_categorical=False,
        nullable=False,
        unit="flights",
        label="Airline operated flight count (past 30 days)",
        min_value=0.0,
        reconciliation_note=(
            "Stationary 30d count replacing monotonically drifting expanding count."
        ),
    ),
    FeatureSpec(
        name="route_sev60_rate_expanding",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_DELAY,
        source=FeatureSource.ANAC_VRA_OPERATED_HISTORY,
        availability=FeatureAvailability.COMPLETED_OPERATED_HISTORY,
        availability_expression=(
            "EB(m=20) on arr_act_utc <= cutoff_utc - history_lag (self-excluded)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="probability",
        label="Route historical severe delay (>60m) rate (expanding)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="Expanding causal Empirical-Bayes route severity rate.",
    ),
    FeatureSpec(
        name="route_sev60_rate_30d",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_DELAY,
        source=FeatureSource.ANAC_VRA_OPERATED_HISTORY,
        availability=FeatureAvailability.COMPLETED_OPERATED_HISTORY,
        availability_expression=(
            "EB(m=20) on arr_act_utc in (t_delay - 30d, t_delay] (t_delay = cutoff_utc - "
            "history_lag)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="probability",
        label="Route recent severe delay (>60m) rate (30d)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note=(
            "30-day causal Empirical-Bayes route severity rate (also Step 0 baseline)."
        ),
    ),
    FeatureSpec(
        name="route_del15_rate_30d",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_DELAY,
        source=FeatureSource.ANAC_VRA_OPERATED_HISTORY,
        availability=FeatureAvailability.COMPLETED_OPERATED_HISTORY,
        availability_expression=(
            "EB(m=20) on arr_act_utc in (t_delay - 30d, t_delay] (arr_delay > 15m)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="probability",
        label="Route recent moderate delay (>15m) rate (30d)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="Higher-signal-density 30d moderate delay precursor.",
    ),
    FeatureSpec(
        name="route_mean_arr_delay_30d",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_DELAY,
        source=FeatureSource.ANAC_VRA_OPERATED_HISTORY,
        availability=FeatureAvailability.COMPLETED_OPERATED_HISTORY,
        availability_expression=(
            "EB(m=20) signed mean arr_delay_min on arr_act_utc in (t_delay - 30d, t_delay]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="minutes",
        label="Route mean arrival delay (past 30 days, min)",
        reconciliation_note="Unclamped signed mean delay preserving early-arrival routes.",
    ),
    FeatureSpec(
        name="airline_sev60_rate_expanding",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_DELAY,
        source=FeatureSource.ANAC_VRA_OPERATED_HISTORY,
        availability=FeatureAvailability.COMPLETED_OPERATED_HISTORY,
        availability_expression=(
            "EB(m=50) on arr_act_utc <= cutoff_utc - history_lag (self-excluded)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="probability",
        label="Airline historical severe delay (>60m) rate (expanding)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="Expanding causal Empirical-Bayes airline severity rate.",
    ),
    FeatureSpec(
        name="airline_sev60_rate_30d",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_DELAY,
        source=FeatureSource.ANAC_VRA_OPERATED_HISTORY,
        availability=FeatureAvailability.COMPLETED_OPERATED_HISTORY,
        availability_expression="EB(m=50) on arr_act_utc in (t_delay - 30d, t_delay]",
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="probability",
        label="Airline recent severe delay (>60m) rate (30d)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="30-day causal Empirical-Bayes airline severity rate.",
    ),
    FeatureSpec(
        name="airline_sev60_rate_7d",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_DELAY,
        source=FeatureSource.ANAC_VRA_OPERATED_HISTORY,
        availability=FeatureAvailability.COMPLETED_OPERATED_HISTORY,
        availability_expression="EB(m=20) on arr_act_utc in (t_delay - 7d, t_delay]",
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="probability",
        label="Airline short-term severe delay (>60m) rate (7d)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="7-day carrier operational stress indicator.",
    ),
    # --- Step 1: Historical Scheduled Cancellation Rates (4 numeric, 48h buffer) ---
    FeatureSpec(
        name="route_cancel_rate_expanding",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_CANCELLATION,
        source=FeatureSource.ANAC_VRA_SCHEDULED_HISTORY,
        availability=FeatureAvailability.RESOLVED_SCHEDULED_HISTORY_48H,
        availability_expression=(
            "EB(m=20) on max(dep_sched_utc, arr_sched_utc) <= cutoff_utc - max(history_lag, 48h)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="probability",
        label="Route historical cancellation rate (expanding)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note=(
            "Mandatory 48h resolution buffer prevents unresolved gate cancellation leaks."
        ),
    ),
    FeatureSpec(
        name="route_cancel_rate_30d",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_CANCELLATION,
        source=FeatureSource.ANAC_VRA_SCHEDULED_HISTORY,
        availability=FeatureAvailability.RESOLVED_SCHEDULED_HISTORY_48H,
        availability_expression=(
            "EB(m=20) on max(dep_sched_utc, arr_sched_utc) in (t_cancel - 30d, t_cancel] (t_cancel "
            "= cutoff_utc - max(history_lag, 48h))"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="probability",
        label="Route recent cancellation rate (30d)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note=(
            "Canonical ContextSnapshot.historical_cancellation_rate exposed in M2-04 & M3-05."
        ),
    ),
    FeatureSpec(
        name="airline_cancel_rate_expanding",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_CANCELLATION,
        source=FeatureSource.ANAC_VRA_SCHEDULED_HISTORY,
        availability=FeatureAvailability.RESOLVED_SCHEDULED_HISTORY_48H,
        availability_expression=(
            "EB(m=50) on max(dep_sched_utc, arr_sched_utc) <= cutoff_utc - max(history_lag, 48h)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="probability",
        label="Airline historical cancellation rate (expanding)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note=(
            "Mandatory 48h resolution buffer prevents unresolved gate cancellation leaks."
        ),
    ),
    FeatureSpec(
        name="airline_cancel_rate_30d",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        family=FeatureFamily.HISTORICAL_CANCELLATION,
        source=FeatureSource.ANAC_VRA_SCHEDULED_HISTORY,
        availability=FeatureAvailability.RESOLVED_SCHEDULED_HISTORY_48H,
        availability_expression=(
            "EB(m=50) on max(dep_sched_utc, arr_sched_utc) in (t_cancel - 30d, t_cancel] "
            "(t_cancel = cutoff_utc - max(history_lag, 48h))"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=False,
        unit="probability",
        label="Airline recent cancellation rate (30d)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="30-day airline cancellation stress with 48h causal buffer.",
    ),
    # --- Step 2: Network Cascade — Channel A: Origin Actual Departures (5 numeric) ---
    FeatureSpec(
        name="orig_dep_count_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_DEPARTURE,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_DEP,
        availability=FeatureAvailability.ACTUAL_DEPARTURE_T_MINUS_2H,
        availability_expression=(
            "dep_act_utc in (cutoff_utc - 2h, cutoff_utc] at origin (self-excluded)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT64,
        is_categorical=False,
        nullable=False,
        unit="flights",
        label="Origin airport actual departures (last 2h)",
        min_value=0.0,
        reconciliation_note=(
            "Real-time origin departure throughput strictly on actual off-block times."
        ),
    ),
    FeatureSpec(
        name="orig_dep_mean_delay_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_DEPARTURE,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_DEP,
        availability=FeatureAvailability.ACTUAL_DEPARTURE_T_MINUS_2H,
        availability_expression=(
            "mean(dep_delay_min) for dep_act_utc in (cutoff_utc - 2h, cutoff_utc] at origin"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="minutes",
        label="Origin airport mean departure delay (last 2h, min)",
        reconciliation_note="Null when orig_dep_count_2h == 0; never reads arrival outcomes.",
    ),
    FeatureSpec(
        name="orig_dep_del15_rate_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_DEPARTURE,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_DEP,
        availability=FeatureAvailability.ACTUAL_DEPARTURE_T_MINUS_2H,
        availability_expression=(
            "share(dep_delay_min > 15) for dep_act_utc in (cutoff_utc - 2h, cutoff_utc] at origin"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="probability",
        label="Origin airport >15m departure delay share (last 2h)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="Early-warning local departure congestion rate.",
    ),
    FeatureSpec(
        name="orig_dep_sev60_rate_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_DEPARTURE,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_DEP,
        availability=FeatureAvailability.ACTUAL_DEPARTURE_T_MINUS_2H,
        availability_expression=(
            "share(dep_delay_min > 60) for dep_act_utc in (cutoff_utc - 2h, cutoff_utc] at origin"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="probability",
        label="Origin airport >60m departure delay share (last 2h)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="Severe local departure backlog rate.",
    ),
    FeatureSpec(
        name="orig_dep_mean_delay_4h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_DEPARTURE,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_DEP,
        availability=FeatureAvailability.ACTUAL_DEPARTURE_T_MINUS_2H,
        availability_expression=(
            "mean(dep_delay_min) for dep_act_utc in (cutoff_utc - 4h, cutoff_utc] at origin"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="minutes",
        label="Origin airport mean departure delay (last 4h, min)",
        reconciliation_note="4-hour origin departure backlog persistence window (v2.2 candidate).",
    ),
    # --- Step 2: Network Cascade — Channel B: Origin Inbound Actual Arrivals (4 numeric) ---
    FeatureSpec(
        name="orig_arr_count_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "arr_act_utc in (cutoff_utc - 2h, cutoff_utc] arriving at origin (self-excluded)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT64,
        is_categorical=False,
        nullable=False,
        unit="flights",
        label="Origin airport inbound arrivals (last 2h)",
        min_value=0.0,
        reconciliation_note="Inbound aircraft flow arriving at origin prior to cutoff.",
    ),
    FeatureSpec(
        name="orig_arr_mean_delay_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "mean(arr_delay_min) for arr_act_utc in (cutoff_utc - 2h, cutoff_utc] at origin"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="minutes",
        label="Origin airport inbound mean arrival delay (last 2h, min)",
        reconciliation_note="Primary inbound turnaround delay propagation signal.",
    ),
    FeatureSpec(
        name="orig_arr_sev60_rate_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "share(arr_delay_min > 60) for arr_act_utc in (cutoff_utc - 2h, cutoff_utc] at origin"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="probability",
        label="Origin airport inbound >60m arrival delay share (last 2h)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="Severe inbound disruption rate at origin.",
    ),
    FeatureSpec(
        name="orig_arr_mean_delay_4h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "mean(arr_delay_min) for arr_act_utc in (cutoff_utc - 4h, cutoff_utc] at origin"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="minutes",
        label="Origin airport inbound mean arrival delay (last 4h, min)",
        reconciliation_note="4-hour origin inbound cascade persistence window (v2.2 candidate).",
    ),
    # --- Step 2: Channel C: Same-Airline Inbound Arrivals at Origin (3 numeric) ---
    FeatureSpec(
        name="airline_orig_arr_count_3h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "arr_act_utc in (cutoff_utc - 3h, cutoff_utc] for same airline arriving at origin"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT64,
        is_categorical=False,
        nullable=False,
        unit="flights",
        label="Same-airline inbound arrivals at origin (last 3h)",
        min_value=0.0,
        reconciliation_note=(
            "Carrier-specific aircraft/crew rotation proxy at origin (v2.2 candidate)."
        ),
    ),
    FeatureSpec(
        name="airline_orig_arr_mean_delay_3h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "mean(arr_delay_min) for same-airline arr_act_utc in (cutoff_utc - 3h, cutoff_utc] at "
            "origin"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="minutes",
        label="Same-airline inbound mean delay at origin (last 3h, min)",
        reconciliation_note="Carrier-specific aircraft turnaround cascade proxy (v2.2 candidate).",
    ),
    FeatureSpec(
        name="airline_orig_arr_sev60_rate_3h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "share(arr_delay_min > 60) for same-airline arr_act_utc in (cutoff_utc - 3h, "
            "cutoff_utc] at origin"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="probability",
        label="Same-airline inbound >60m delay share at origin (last 3h)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note=(
            "Carrier-specific severe inbound cascade rate at origin (v2.2 candidate)."
        ),
    ),
    # --- Step 2: Channel D: Destination Arrivals & Departures (4 numeric) ---
    FeatureSpec(
        name="dest_arr_count_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "arr_act_utc in (cutoff_utc - 2h, cutoff_utc] at destination (self-excluded)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT64,
        is_categorical=False,
        nullable=False,
        unit="flights",
        label="Destination airport actual arrivals (last 2h)",
        min_value=0.0,
        reconciliation_note="Destination arrival flow prior to cutoff.",
    ),
    FeatureSpec(
        name="dest_arr_mean_delay_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "mean(arr_delay_min) for arr_act_utc in (cutoff_utc - 2h, cutoff_utc] at destination"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="minutes",
        label="Destination airport mean arrival delay (last 2h, min)",
        reconciliation_note="Captures destination ATC holding/flow-control congestion.",
    ),
    FeatureSpec(
        name="dest_arr_sev60_rate_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "share(arr_delay_min > 60) for arr_act_utc in (cutoff_utc - 2h, cutoff_utc] at "
            "destination"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="probability",
        label="Destination airport >60m arrival delay share (last 2h)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="Severe destination arrival disruption rate.",
    ),
    FeatureSpec(
        name="dest_dep_mean_delay_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_DEPARTURE,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_DEP,
        availability=FeatureAvailability.ACTUAL_DEPARTURE_T_MINUS_2H,
        availability_expression=(
            "mean(dep_delay_min) for dep_act_utc in (cutoff_utc - 2h, cutoff_utc] at destination"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="minutes",
        label="Destination airport mean departure delay (last 2h, min)",
        reconciliation_note="Destination ground-stop/ramp congestion proxy (v2.2 candidate).",
    ),
    # --- Step 2: Channel E: Airline-Wide & System-Wide Cascade (4 numeric) ---
    FeatureSpec(
        name="airline_dep_mean_delay_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_DEPARTURE,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_DEP,
        availability=FeatureAvailability.ACTUAL_DEPARTURE_T_MINUS_2H,
        availability_expression=(
            "mean(dep_delay_min) for airline dep_act_utc in (cutoff_utc - 2h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="minutes",
        label="Airline-wide mean departure delay (last 2h, min)",
        reconciliation_note="Carrier network-wide operational stress.",
    ),
    FeatureSpec(
        name="airline_arr_sev60_rate_3h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "share(arr_delay_min > 60) for airline arr_act_utc in (cutoff_utc - 3h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="probability",
        label="Airline-wide >60m arrival delay share (last 3h)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="Carrier network-wide severe cascade rate.",
    ),
    FeatureSpec(
        name="system_dep_mean_delay_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_DEPARTURE,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_DEP,
        availability=FeatureAvailability.ACTUAL_DEPARTURE_T_MINUS_2H,
        availability_expression=(
            "mean(dep_delay_min) across national network dep_act_utc in (cutoff_utc - 2h, "
            "cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="minutes",
        label="National airspace mean departure delay (last 2h, min)",
        reconciliation_note="System-wide airspace disruption indicator (e.g. APP-SP closures).",
    ),
    FeatureSpec(
        name="system_arr_sev60_rate_2h",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        family=FeatureFamily.NETWORK_ARRIVAL,
        source=FeatureSource.LIVE_FLIGHT_MOVEMENTS_ARR,
        availability=FeatureAvailability.ACTUAL_ARRIVAL_T_MINUS_2H,
        availability_expression=(
            "share(arr_delay_min > 60) across national network arr_act_utc in (cutoff_utc - 2h, "
            "cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="probability",
        label="National airspace >60m arrival delay share (last 2h)",
        min_value=0.0,
        max_value=1.0,
        reconciliation_note="System-wide severe disruption indicator (v2.2 candidate).",
    ),
    # --- Step 3: Origin METAR Weather (9 numeric) ---
    FeatureSpec(
        name="origin_metar_missing",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_ORIGIN,
        source=FeatureSource.IEM_ASOS_METAR_ORIGIN,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "1 if no origin METAR with valid_utc in [cutoff_utc - 2h, cutoff_utc] else 0"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Origin METAR unavailable within 2h of cutoff",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Explicit origin weather missingness flag (values remain null when 1).",
    ),
    FeatureSpec(
        name="origin_visibility_sm",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_ORIGIN,
        source=FeatureSource.IEM_ASOS_METAR_ORIGIN,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest origin METAR visibility_sm with valid_utc in [cutoff_utc - 2h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="statute_miles",
        label="Origin surface visibility (statute miles)",
        min_value=0.0,
        reconciliation_note="Core aviation weather visibility feature.",
    ),
    FeatureSpec(
        name="origin_ceiling_ft",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_ORIGIN,
        source=FeatureSource.IEM_ASOS_METAR_ORIGIN,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest origin lowest BKN/OVC/VV ceiling_ft (skyc1..4, stripped 'VV ') in [cutoff_utc "
            "- 2h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="feet_agl",
        label="Origin cloud ceiling (ft AGL)",
        min_value=0.0,
        reconciliation_note=(
            "Incorporates M1-02 audited fixes ('VV ' whitespace strip + layers 1..4)."
        ),
    ),
    FeatureSpec(
        name="origin_has_fog_mist",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_ORIGIN,
        source=FeatureSource.IEM_ASOS_METAR_ORIGIN,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest origin WMO FG/BR indicator in [cutoff_utc - 2h, cutoff_utc] (null if missing)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=True,
        unit="binary_flag",
        label="Origin fog or mist reported (METAR FG/BR)",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note=(
            "Key fog-crisis trigger (0 on matched clear sky, null on missing METAR)."
        ),
    ),
    FeatureSpec(
        name="origin_has_thunderstorm",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_ORIGIN,
        source=FeatureSource.IEM_ASOS_METAR_ORIGIN,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest origin WMO TS regex indicator in [cutoff_utc - 2h, cutoff_utc] (null if "
            "missing)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=True,
        unit="binary_flag",
        label="Origin thunderstorm reported (METAR TS)",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Convective storm indicator from audited WMO wxcodes.",
    ),
    FeatureSpec(
        name="origin_has_precip",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_ORIGIN,
        source=FeatureSource.IEM_ASOS_METAR_ORIGIN,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest origin WMO RA/DZ/SH/GR/GS regex indicator in [cutoff_utc - 2h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=True,
        unit="binary_flag",
        label="Origin precipitation reported (METAR rain/showers)",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Replaces constant-zero Brazilian ASOS precip_1h_in.",
    ),
    FeatureSpec(
        name="origin_wind_speed_kt",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_ORIGIN,
        source=FeatureSource.IEM_ASOS_METAR_ORIGIN,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest origin METAR wind_speed_kt in [cutoff_utc - 2h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="knots",
        label="Origin surface wind speed (kt)",
        min_value=0.0,
        reconciliation_note="Core aviation wind speed feature.",
    ),
    FeatureSpec(
        name="origin_temp_c",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_ORIGIN,
        source=FeatureSource.IEM_ASOS_METAR_ORIGIN,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression="latest origin METAR temp_c in [cutoff_utc - 2h, cutoff_utc]",
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="celsius",
        label="Origin surface temperature (°C)",
        reconciliation_note="Ambient temperature (finiteness-only validation).",
    ),
    FeatureSpec(
        name="origin_dewpoint_spread_c",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_ORIGIN,
        source=FeatureSource.IEM_ASOS_METAR_ORIGIN,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest origin (temp_c - dewpoint_c) in [cutoff_utc - 2h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="celsius_delta",
        label="Origin temperature-dewpoint spread (°C)",
        reconciliation_note=(
            "Fog formation proximity (finiteness-only; tolerates minor negative ASOS noise)."
        ),
    ),
    # --- Step 3: Destination METAR Weather (9 numeric) ---
    FeatureSpec(
        name="dest_metar_missing",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_DEST,
        source=FeatureSource.IEM_ASOS_METAR_DEST,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "1 if no dest METAR with valid_utc in [cutoff_utc - 2h, cutoff_utc] else 0"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Destination METAR unavailable within 2h of cutoff",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note=(
            "Explicit destination weather missingness flag (v2.2 symmetric weather)."
        ),
    ),
    FeatureSpec(
        name="dest_visibility_sm",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_DEST,
        source=FeatureSource.IEM_ASOS_METAR_DEST,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest dest METAR visibility_sm with valid_utc in [cutoff_utc - 2h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="statute_miles",
        label="Destination surface visibility (statute miles)",
        min_value=0.0,
        reconciliation_note="Symmetric destination weather visibility.",
    ),
    FeatureSpec(
        name="dest_ceiling_ft",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_DEST,
        source=FeatureSource.IEM_ASOS_METAR_DEST,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest dest lowest BKN/OVC/VV ceiling_ft (skyc1..4, stripped 'VV ') in [cutoff_utc - "
            "2h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="feet_agl",
        label="Destination cloud ceiling (ft AGL)",
        min_value=0.0,
        reconciliation_note=(
            "Incorporates M1-02 audited fixes ('VV ' whitespace strip + layers 1..4)."
        ),
    ),
    FeatureSpec(
        name="dest_has_fog_mist",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_DEST,
        source=FeatureSource.IEM_ASOS_METAR_DEST,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest dest WMO FG/BR indicator in [cutoff_utc - 2h, cutoff_utc] (null if missing)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=True,
        unit="binary_flag",
        label="Destination fog or mist reported (METAR FG/BR)",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Symmetric destination fog/mist indicator.",
    ),
    FeatureSpec(
        name="dest_has_thunderstorm",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_DEST,
        source=FeatureSource.IEM_ASOS_METAR_DEST,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest dest WMO TS regex indicator in [cutoff_utc - 2h, cutoff_utc] (null if missing)"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=True,
        unit="binary_flag",
        label="Destination thunderstorm reported (METAR TS)",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Symmetric destination convective storm indicator.",
    ),
    FeatureSpec(
        name="dest_has_precip",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_DEST,
        source=FeatureSource.IEM_ASOS_METAR_DEST,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest dest WMO RA/DZ/SH/GR/GS regex indicator in [cutoff_utc - 2h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=True,
        unit="binary_flag",
        label="Destination precipitation reported (METAR rain/showers)",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note="Symmetric destination precipitation indicator.",
    ),
    FeatureSpec(
        name="dest_wind_speed_kt",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_DEST,
        source=FeatureSource.IEM_ASOS_METAR_DEST,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression="latest dest METAR wind_speed_kt in [cutoff_utc - 2h, cutoff_utc]",
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="knots",
        label="Destination surface wind speed (kt)",
        min_value=0.0,
        reconciliation_note="Symmetric destination wind speed.",
    ),
    FeatureSpec(
        name="dest_temp_c",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_DEST,
        source=FeatureSource.IEM_ASOS_METAR_DEST,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression="latest dest METAR temp_c in [cutoff_utc - 2h, cutoff_utc]",
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="celsius",
        label="Destination surface temperature (°C)",
        reconciliation_note="Symmetric destination temperature (finiteness-only validation).",
    ),
    FeatureSpec(
        name="dest_dewpoint_spread_c",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_DEST,
        source=FeatureSource.IEM_ASOS_METAR_DEST,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression=(
            "latest dest (temp_c - dewpoint_c) in [cutoff_utc - 2h, cutoff_utc]"
        ),
        requires_live_feed=True,
        dtype=FeatureDtype.FLOAT64,
        is_categorical=False,
        nullable=True,
        unit="celsius_delta",
        label="Destination temperature-dewpoint spread (°C)",
        reconciliation_note="Symmetric destination fog-formation proximity (finiteness-only).",
    ),
    # --- Step 3: Composite METAR Missingness Flag (1 numeric) ---
    FeatureSpec(
        name="metar_missing",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        family=FeatureFamily.WEATHER_COMPOSITE,
        source=FeatureSource.IEM_ASOS_METAR_COMPOSITE,
        availability=FeatureAvailability.METAR_ASOF_T_MINUS_2H,
        availability_expression="origin_metar_missing | dest_metar_missing",
        requires_live_feed=True,
        dtype=FeatureDtype.INT8,
        is_categorical=False,
        nullable=False,
        unit="binary_flag",
        label="Any endpoint METAR missing within 2h of cutoff",
        min_value=0.0,
        max_value=1.0,
        is_binary_flag=True,
        reconciliation_note=(
            "Canonical ContextSnapshot.metar_missing driving Layer 3 guardrail warnings."
        ),
    ),
)

_V1_RECONCILIATION_GROUPS: tuple[ReconciliationGroup, ...] = (
    ReconciliationGroup(
        group_id="step1_schedule_equipment",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        v2_2_feature_count=10,
        feature_names=tuple(
            s.name for s in _V1_FEATURE_SPECS if s.family is FeatureFamily.SCHEDULE_EQUIPMENT
        ),
        rationale=(
            "Published schedule identity (4 canonicalized categoricals), block duration, "
            "BRT hour plus sub-hour cyclical time-of-day encodings, seat capacity, and codeshare."
        ),
    ),
    ReconciliationGroup(
        group_id="step1_route_airport",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        v2_2_feature_count=6,
        feature_names=tuple(
            s.name for s in _V1_FEATURE_SPECS if s.family is FeatureFamily.ROUTE_AIRPORT
        ),
        rationale=(
            "Static OurAirports route distance, scheduled block padding per 100 km, origin/dest "
            "elevations, and SP/RJ metropolitan hub flags aligned with M2-06 backup groups."
        ),
    ),
    ReconciliationGroup(
        group_id="step1_calendar_holiday",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        v2_2_feature_count=9,
        feature_names=tuple(
            s.name for s in _V1_FEATURE_SPECS if s.family is FeatureFamily.CALENDAR_HOLIDAY
        ),
        rationale=(
            "BRT weekday/weekend, leap-year-aware day-of-year cyclical terms, and deterministic "
            "Brazilian statutory holiday proximity (holiday, eve, day-after, bridge day, distance)."
        ),
    ),
    ReconciliationGroup(
        group_id="step1_historical_delay",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        v2_2_feature_count=9,
        feature_names=tuple(
            s.name for s in _V1_FEATURE_SPECS if s.family is FeatureFamily.HISTORICAL_DELAY
        ),
        rationale=(
            "Causal Empirical-Bayes operated delay rates/mean (arr_act_utc <= cutoff_utc - "
            "history_lag) with stationary 30d counts replacing monotonically drifting expanding "
            "counts."
        ),
    ),
    ReconciliationGroup(
        group_id="step1_historical_cancellation",
        step=FeatureStep.STEP_1_SCHEDULE_HISTORY,
        v2_2_feature_count=4,
        feature_names=tuple(
            s.name for s in _V1_FEATURE_SPECS if s.family is FeatureFamily.HISTORICAL_CANCELLATION
        ),
        rationale=(
            "Causal Empirical-Bayes route and airline cancellation rates protected by the "
            "mandatory 48-hour minimum resolution buffer (max(dep_sched, arr_sched) <= "
            "cutoff_utc - max(history_lag, 48h))."
        ),
    ),
    ReconciliationGroup(
        group_id="step2_network_cascade",
        step=FeatureStep.STEP_2_NETWORK_CASCADE,
        v2_2_feature_count=20,
        feature_names=tuple(
            s.name for s in _V1_FEATURE_SPECS if s.step is FeatureStep.STEP_2_NETWORK_CASCADE
        ),
        rationale=(
            "Five real-time propagation channels strictly on actual dep_act_utc and arr_act_utc "
            "<= cutoff_utc: origin departures (2h/4h), origin inbound arrivals (2h/4h), "
            "same-airline origin inbound arrivals (3h), destination arrivals/departures (2h), "
            "and airline/national system cascade (2h/3h)."
        ),
    ),
    ReconciliationGroup(
        group_id="step3_weather_metar",
        step=FeatureStep.STEP_3_WEATHER_METAR,
        v2_2_feature_count=19,
        feature_names=tuple(
            s.name for s in _V1_FEATURE_SPECS if s.step is FeatureStep.STEP_3_WEATHER_METAR
        ),
        rationale=(
            "Symmetric origin (9) and destination (9) backward as-of METAR features (tolerance=2h) "
            "incorporating audited 'VV ' ceiling + 4-layer fixes and WMO thunderstorm/precip "
            "regexes, plus composite metar_missing (1) driving Layer 3 guardrail warnings."
        ),
    ),
)

_V1_RECONCILIATION_POLICY: str = (
    "SCOPE.md Section 3 cites an aggregate 55-feature v1 reference benchmark for Step 3 without "
    "enumerating per-family v1 subtotals or freezing v1 column names. In v2.2 (registry v1.0.0), "
    "M1-05 (38 Step 1) and M1-06 (20 Step 2 + 19 Step 3, approved Option A) intentionally expose "
    "a 77-feature causal candidate superset (+22 net features vs. the 55-feature v1 aggregate) "
    "so that symmetric destination weather, 48h-buffered cancellation rates, stationary 30d "
    "counts, and extended multi-channel network-cascade features are evaluated and optionally "
    "pruned strictly on 2025 rolling-origin validation in M1-09 (never on 2026 holdout data). "
    "Any post-ablation pruning in M1-09 will mint a new semantic registry version (e.g. v1.1.0)."
)

FEATURE_REGISTRY_V1: FeatureRegistry = FeatureRegistry(
    version=FEATURE_REGISTRY_VERSION,
    features=_V1_FEATURE_SPECS,
    reference_v1_feature_count=REFERENCE_V1_FEATURE_COUNT,
    reconciliation_policy=_V1_RECONCILIATION_POLICY,
    reconciliation_groups=_V1_RECONCILIATION_GROUPS,
    snapshot_metar_missing_column="metar_missing",
    snapshot_historical_cancellation_rate_column="route_cancel_rate_30d",
)
