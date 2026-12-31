"""Pure-stdlib drift monitoring policy, alert thresholds, and 27-day lag reconciliation rules.

Defines immutable, framework-free domain value objects governing:

1. **Pre-registered drift alert thresholds** (:class:`DriftMonitoringPolicy`):
   - Feature covariate PSI and KS effect-size bands (immediate, 0-day lag),
   - Feed / METAR missingness delta bands (immediate, 0-day lag),
   - Predicted OOS score PSI and KS bands (immediate, 0-day lag),
   - Binary target prior-shift bands (absolute + relative, delayed by 27-day ANAC lag),
   - Reconciled calibration bias and quantile-10 ECE bands (delayed by 27-day ANAC lag),
   - Cancellation censoring shift bands (delayed by 27-day ANAC lag),
   - Governance-only tracked entity shock bands (``SBPA`` 2024, ``PTB`` 2025).
2. **Delayed label reconciliation under the ~27-day ANAC VRA publication lag**:
   - :func:`compute_monthly_reconciliation_available_utc`: authoritative ANAC monthly
     VRA release cadence (``next_month_start_brt + 27 days``),
   - :func:`compute_flight_reconciliation_available_utc`: per-flight rolling lag
     (``max(dep_sched_utc, arr_act_utc) + 27 days``),
   - :func:`classify_reconciliation_status`: fail-closed ``reconciled`` vs.
     ``pending_label_lag`` classification at any review instant ``as_of_utc``.

Allowed dependencies:
    Python standard library and ``flight_ml.domain`` only. Zero I/O or third-party imports.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

from flight_ml.domain.cutoff import ensure_utc_datetime
from flight_ml.domain.errors import InvalidDriftPolicyError
from flight_ml.domain.historical_rates import (
    ANAC_VRA_PUBLICATION_LAG,
    ANAC_VRA_PUBLICATION_LAG_DAYS,
    validate_history_lag,
)
from flight_ml.domain.splits import brt_wall_to_utc

DRIFT_POLICY_SCHEMA_VERSION: int = 1
DEFAULT_DRIFT_POLICY_VERSION: str = "v1.0.0"
DEFAULT_PSI_N_BINS: int = 10
DEFAULT_PSI_EPSILON: float = 1e-6

# Historical regime-shift governance metadata (governance reports only; never replay).
SBPA_CLOSURE_ICAO: str = "SBPA"
SBPA_CLOSURE_START_MONTH: str = "2024-05"
SBPA_CLOSURE_END_MONTH: str = "2024-10"
SBPA_DIVERSION_AIRPORTS: tuple[str, ...] = ("SBCO", "SBCX", "SBFL")

PTB_SUSPENSION_AIRLINE_ICAO: str = "PTB"
PTB_SUSPENSION_START_MONTH: str = "2025-03"
PTB_SUSPENSION_END_MONTH: str = "2025-06"


class DriftSeverity(StrEnum):
    """Ordered alert severity levels for drift and regime-shift monitoring."""

    OK = "ok"
    WARNING = "warning"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        """Numeric severity order: ``ok (0) < warning (1) < critical (2)``."""
        if self is DriftSeverity.OK:
            return 0
        if self is DriftSeverity.WARNING:
            return 1
        return 2


def max_drift_severity(*severities: DriftSeverity) -> DriftSeverity:
    """Return the highest severity among ``severities`` (defaults to ``OK`` when empty)."""
    highest = DriftSeverity.OK
    for sev in severities:
        if not isinstance(sev, DriftSeverity):
            raise InvalidDriftPolicyError(
                f"Expected DriftSeverity instance; got {type(sev).__name__}."
            )
        if sev.rank > highest.rank:
            highest = sev
    return highest


class ReconciliationStatus(StrEnum):
    """Availability state of authoritative ANAC VRA outcome labels for a window."""

    RECONCILED = "reconciled"
    PENDING_LABEL_LAG = "pending_label_lag"


class ReconciliationMode(StrEnum):
    """Authoritative ANAC label release schedule modeled during reconciliation."""

    MONTHLY_BATCH = "monthly_batch"
    ROLLING_FLIGHT = "rolling_flight"


def _require_finite_float(
    value: Any,
    *,
    field_name: str,
    allow_zero: bool = False,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidDriftPolicyError(
            f"{field_name} must be a finite number; got {type(value).__name__}."
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise InvalidDriftPolicyError(f"{field_name} must be finite; got {value!r}.")
    if allow_zero:
        if fval < 0.0:
            raise InvalidDriftPolicyError(f"{field_name} must be >= 0.0; got {fval!r}.")
    elif fval <= 0.0:
        raise InvalidDriftPolicyError(f"{field_name} must be > 0.0; got {fval!r}.")
    if max_value is not None and fval > max_value:
        raise InvalidDriftPolicyError(f"{field_name} must be <= {max_value}; got {fval!r}.")
    return fval


def _require_positive_int(value: Any, *, field_name: str, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidDriftPolicyError(
            f"{field_name} must be an integer; got {type(value).__name__}."
        )
    if value < min_value:
        raise InvalidDriftPolicyError(f"{field_name} must be >= {min_value}; got {value!r}.")
    return value


def _require_mapping(value: Any, *, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise InvalidDriftPolicyError(
            f"{field_name} must be a JSON object/mapping; got {type(value).__name__}."
        )
    return value


@dataclass(frozen=True, slots=True)
class AlertThresholdBand:
    """Two-tier positive alert threshold band ``0 < warning < critical``."""

    warning: float
    critical: float

    def __post_init__(self) -> None:
        warn = _require_finite_float(self.warning, field_name="warning")
        crit = _require_finite_float(self.critical, field_name="critical")
        if warn >= crit:
            raise InvalidDriftPolicyError(
                f"AlertThresholdBand requires warning < critical; "
                f"got warning={warn!r}, critical={crit!r}."
            )
        object.__setattr__(self, "warning", warn)
        object.__setattr__(self, "critical", crit)

    def classify(self, value: float, *, use_abs: bool = False) -> DriftSeverity:
        """Classify a finite scalar measurement into ``ok``, ``warning``, or ``critical``."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidDriftPolicyError(
                f"Measured value must be numeric; got {type(value).__name__}."
            )
        fval = float(value)
        if not math.isfinite(fval):
            raise InvalidDriftPolicyError(f"Measured value must be finite; got {value!r}.")
        mag = abs(fval) if use_abs else fval
        if mag < 0.0:
            raise InvalidDriftPolicyError(
                f"Non-absolute metric value must be >= 0.0; got {fval!r}."
            )
        if mag >= self.critical:
            return DriftSeverity.CRITICAL
        if mag >= self.warning:
            return DriftSeverity.WARNING
        return DriftSeverity.OK

    def to_dict(self) -> dict[str, float]:
        """Serialize to deterministic dictionary."""
        return {
            "critical": self.critical,
            "warning": self.warning,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        field_name: str = "threshold_band",
    ) -> AlertThresholdBand:
        """Construct and validate from a JSON mapping."""
        raw = _require_mapping(payload, field_name=field_name)
        if "warning" not in raw or "critical" not in raw:
            raise InvalidDriftPolicyError(
                f"{field_name} must define both 'warning' and 'critical'."
            )
        return cls(
            warning=_require_finite_float(raw["warning"], field_name=f"{field_name}.warning"),
            critical=_require_finite_float(raw["critical"], field_name=f"{field_name}.critical"),
        )


@dataclass(frozen=True, slots=True)
class PriorShiftThresholdConfig:
    """Monotonic absolute + relative threshold rule for rare-event label prior shift.

    Classification rule (gap-free and monotonic):
    - ``critical``: ``abs_delta >= critical_abs`` OR
      (``rel_delta >= critical_rel`` AND ``abs_delta >= critical_min_abs_for_rel``)
    - ``warning``: else if ``abs_delta >= warning_abs`` OR
      (``rel_delta >= warning_rel`` AND ``abs_delta >= warning_min_abs_for_rel``)
    - ``ok``: otherwise.
    """

    warning_abs: float
    critical_abs: float
    warning_rel: float
    critical_rel: float
    warning_min_abs_for_rel: float
    critical_min_abs_for_rel: float

    def __post_init__(self) -> None:
        w_abs = _require_finite_float(self.warning_abs, field_name="warning_abs", max_value=1.0)
        c_abs = _require_finite_float(self.critical_abs, field_name="critical_abs", max_value=1.0)
        w_rel = _require_finite_float(self.warning_rel, field_name="warning_rel")
        c_rel = _require_finite_float(self.critical_rel, field_name="critical_rel")
        w_min = _require_finite_float(
            self.warning_min_abs_for_rel,
            field_name="warning_min_abs_for_rel",
            max_value=1.0,
        )
        c_min = _require_finite_float(
            self.critical_min_abs_for_rel,
            field_name="critical_min_abs_for_rel",
            max_value=1.0,
        )
        if w_abs >= c_abs:
            raise InvalidDriftPolicyError(
                f"PriorShiftThresholdConfig requires warning_abs < critical_abs; "
                f"got {w_abs} vs {c_abs}."
            )
        if w_rel >= c_rel:
            raise InvalidDriftPolicyError(
                f"PriorShiftThresholdConfig requires warning_rel < critical_rel; "
                f"got {w_rel} vs {c_rel}."
            )
        if w_min > w_abs:
            raise InvalidDriftPolicyError(
                f"warning_min_abs_for_rel ({w_min}) must be <= warning_abs ({w_abs})."
            )
        if c_min > c_abs:
            raise InvalidDriftPolicyError(
                f"critical_min_abs_for_rel ({c_min}) must be <= critical_abs ({c_abs})."
            )
        if w_min > c_min:
            raise InvalidDriftPolicyError(
                f"warning_min_abs_for_rel ({w_min}) must be <= critical_min_abs_for_rel ({c_min})."
            )
        object.__setattr__(self, "warning_abs", w_abs)
        object.__setattr__(self, "critical_abs", c_abs)
        object.__setattr__(self, "warning_rel", w_rel)
        object.__setattr__(self, "critical_rel", c_rel)
        object.__setattr__(self, "warning_min_abs_for_rel", w_min)
        object.__setattr__(self, "critical_min_abs_for_rel", c_min)

    def classify(
        self,
        *,
        abs_delta: float,
        rel_delta: float | None,
    ) -> DriftSeverity:
        """Classify absolute and relative prevalence shifts."""
        abs_val = _require_finite_float(
            abs_delta,
            field_name="abs_delta",
            allow_zero=True,
            max_value=1.0,
        )
        rel_val: float | None = None
        if rel_delta is not None:
            if isinstance(rel_delta, bool) or not isinstance(rel_delta, (int, float)):
                raise InvalidDriftPolicyError(
                    f"rel_delta must be numeric or None; got {type(rel_delta).__name__}."
                )
            raw_rel = float(rel_delta)
            if math.isnan(raw_rel) or raw_rel < 0.0:
                raise InvalidDriftPolicyError(
                    f"rel_delta must be non-negative (or +inf); got {rel_delta!r}."
                )
            rel_val = raw_rel

        if abs_val >= self.critical_abs or (
            rel_val is not None
            and rel_val >= self.critical_rel
            and abs_val >= self.critical_min_abs_for_rel
        ):
            return DriftSeverity.CRITICAL
        if abs_val >= self.warning_abs or (
            rel_val is not None
            and rel_val >= self.warning_rel
            and abs_val >= self.warning_min_abs_for_rel
        ):
            return DriftSeverity.WARNING
        return DriftSeverity.OK

    def to_dict(self) -> dict[str, float]:
        """Serialize to deterministic dictionary."""
        return {
            "critical_abs": self.critical_abs,
            "critical_min_abs_for_rel": self.critical_min_abs_for_rel,
            "critical_rel": self.critical_rel,
            "warning_abs": self.warning_abs,
            "warning_min_abs_for_rel": self.warning_min_abs_for_rel,
            "warning_rel": self.warning_rel,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PriorShiftThresholdConfig:
        """Construct and validate from a JSON mapping."""
        raw = _require_mapping(payload, field_name="prior_shift")
        required = (
            "warning_abs",
            "critical_abs",
            "warning_rel",
            "critical_rel",
            "warning_min_abs_for_rel",
            "critical_min_abs_for_rel",
        )
        missing = [k for k in required if k not in raw]
        if missing:
            raise InvalidDriftPolicyError(
                "prior_shift config is missing required key(s): " + ", ".join(missing)
            )
        return cls(
            warning_abs=raw["warning_abs"],
            critical_abs=raw["critical_abs"],
            warning_rel=raw["warning_rel"],
            critical_rel=raw["critical_rel"],
            warning_min_abs_for_rel=raw["warning_min_abs_for_rel"],
            critical_min_abs_for_rel=raw["critical_min_abs_for_rel"],
        )


@dataclass(frozen=True, slots=True)
class EntityShockThresholdConfig:
    """Governance-only shock classification thresholds for tracked hubs/carriers."""

    volume_drop_warning_pct: float
    volume_drop_critical_pct: float
    cancel_rate_delta_warning: float
    cancel_rate_delta_critical: float

    def __post_init__(self) -> None:
        vw = _require_finite_float(
            self.volume_drop_warning_pct,
            field_name="volume_drop_warning_pct",
            max_value=1.0,
        )
        vc = _require_finite_float(
            self.volume_drop_critical_pct,
            field_name="volume_drop_critical_pct",
            max_value=1.0,
        )
        cw = _require_finite_float(
            self.cancel_rate_delta_warning,
            field_name="cancel_rate_delta_warning",
            max_value=1.0,
        )
        cc = _require_finite_float(
            self.cancel_rate_delta_critical,
            field_name="cancel_rate_delta_critical",
            max_value=1.0,
        )
        if vw >= vc:
            raise InvalidDriftPolicyError(
                f"volume_drop_warning_pct ({vw}) must be < volume_drop_critical_pct ({vc})."
            )
        if cw >= cc:
            raise InvalidDriftPolicyError(
                f"cancel_rate_delta_warning ({cw}) must be < cancel_rate_delta_critical ({cc})."
            )
        object.__setattr__(self, "volume_drop_warning_pct", vw)
        object.__setattr__(self, "volume_drop_critical_pct", vc)
        object.__setattr__(self, "cancel_rate_delta_warning", cw)
        object.__setattr__(self, "cancel_rate_delta_critical", cc)

    def classify(
        self,
        *,
        volume_change_pct: float | None,
        cancel_rate_delta: float | None,
    ) -> DriftSeverity:
        """Classify tracked entity volume collapse and cancellation-rate surge."""
        sev_vol = DriftSeverity.OK
        if volume_change_pct is not None:
            if isinstance(volume_change_pct, bool) or not isinstance(
                volume_change_pct, (int, float)
            ):
                raise InvalidDriftPolicyError(
                    f"volume_change_pct must be numeric or None; got {volume_change_pct!r}."
                )
            vchg = float(volume_change_pct)
            if not math.isfinite(vchg):
                raise InvalidDriftPolicyError(
                    f"volume_change_pct must be finite; got {volume_change_pct!r}."
                )
            if vchg <= -self.volume_drop_critical_pct:
                sev_vol = DriftSeverity.CRITICAL
            elif vchg <= -self.volume_drop_warning_pct:
                sev_vol = DriftSeverity.WARNING

        sev_cancel = DriftSeverity.OK
        if cancel_rate_delta is not None:
            if isinstance(cancel_rate_delta, bool) or not isinstance(
                cancel_rate_delta, (int, float)
            ):
                raise InvalidDriftPolicyError(
                    f"cancel_rate_delta must be numeric or None; got {cancel_rate_delta!r}."
                )
            cchg = float(cancel_rate_delta)
            if not math.isfinite(cchg):
                raise InvalidDriftPolicyError(
                    f"cancel_rate_delta must be finite; got {cancel_rate_delta!r}."
                )
            if cchg >= self.cancel_rate_delta_critical:
                sev_cancel = DriftSeverity.CRITICAL
            elif cchg >= self.cancel_rate_delta_warning:
                sev_cancel = DriftSeverity.WARNING

        return max_drift_severity(sev_vol, sev_cancel)

    def to_dict(self) -> dict[str, float]:
        """Serialize to deterministic dictionary."""
        return {
            "cancel_rate_delta_critical": self.cancel_rate_delta_critical,
            "cancel_rate_delta_warning": self.cancel_rate_delta_warning,
            "volume_drop_critical_pct": self.volume_drop_critical_pct,
            "volume_drop_warning_pct": self.volume_drop_warning_pct,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EntityShockThresholdConfig:
        """Construct and validate from a JSON mapping."""
        raw = _require_mapping(payload, field_name="entity_shock")
        required = (
            "volume_drop_warning_pct",
            "volume_drop_critical_pct",
            "cancel_rate_delta_warning",
            "cancel_rate_delta_critical",
        )
        missing = [k for k in required if k not in raw]
        if missing:
            raise InvalidDriftPolicyError(
                "entity_shock config is missing required key(s): " + ", ".join(missing)
            )
        return cls(
            volume_drop_warning_pct=raw["volume_drop_warning_pct"],
            volume_drop_critical_pct=raw["volume_drop_critical_pct"],
            cancel_rate_delta_warning=raw["cancel_rate_delta_warning"],
            cancel_rate_delta_critical=raw["cancel_rate_delta_critical"],
        )


@dataclass(frozen=True, slots=True)
class DriftMonitoringPolicy:
    """Versioned, pre-registered drift and regime-shift governance policy (`M1-15`)."""

    schema_version: int
    policy_version: str
    policy_rationale: str
    anac_label_lag_days: int
    reconciliation_mode: ReconciliationMode
    psi_n_bins: int
    psi_epsilon: float
    holdout_rows_accessed: int
    feature_psi: AlertThresholdBand
    feature_ks: AlertThresholdBand
    missing_rate_delta: AlertThresholdBand
    score_psi: AlertThresholdBand
    score_ks: AlertThresholdBand
    prior_shift: PriorShiftThresholdConfig
    calibration_bias: AlertThresholdBand
    calibration_ece_q10: AlertThresholdBand
    cancellation_rate_delta: AlertThresholdBand
    entity_shock: EntityShockThresholdConfig

    def __post_init__(self) -> None:
        schema_ver = _require_positive_int(self.schema_version, field_name="schema_version")
        if schema_ver != DRIFT_POLICY_SCHEMA_VERSION:
            raise InvalidDriftPolicyError(
                f"Unsupported drift policy schema_version={schema_ver}; "
                f"expected {DRIFT_POLICY_SCHEMA_VERSION}."
            )
        if not isinstance(self.policy_version, str) or not self.policy_version.strip():
            raise InvalidDriftPolicyError("policy_version must be a non-empty string.")
        if not isinstance(self.policy_rationale, str) or not self.policy_rationale.strip():
            raise InvalidDriftPolicyError("policy_rationale must be a non-empty string.")

        lag_days = _require_positive_int(
            self.anac_label_lag_days,
            field_name="anac_label_lag_days",
            min_value=1,
        )
        if not isinstance(self.reconciliation_mode, ReconciliationMode):
            raise InvalidDriftPolicyError(
                "reconciliation_mode must be a ReconciliationMode; "
                f"got {type(self.reconciliation_mode).__name__}."
            )
        n_bins = _require_positive_int(self.psi_n_bins, field_name="psi_n_bins", min_value=2)
        eps = _require_finite_float(self.psi_epsilon, field_name="psi_epsilon", max_value=0.01)

        if isinstance(self.holdout_rows_accessed, bool) or not isinstance(
            self.holdout_rows_accessed, int
        ):
            raise InvalidDriftPolicyError("holdout_rows_accessed must be an integer equal to 0.")
        if self.holdout_rows_accessed != 0:
            raise InvalidDriftPolicyError(
                "Drift monitoring policy must never be calibrated on 2026 holdout rows "
                f"(holdout_rows_accessed={self.holdout_rows_accessed}, expected 0)."
            )

        for band_name in (
            "feature_psi",
            "feature_ks",
            "missing_rate_delta",
            "score_psi",
            "score_ks",
            "calibration_bias",
            "calibration_ece_q10",
            "cancellation_rate_delta",
        ):
            if not isinstance(getattr(self, band_name), AlertThresholdBand):
                raise InvalidDriftPolicyError(
                    f"{band_name} must be an AlertThresholdBand instance."
                )

        if self.feature_ks.critical > 1.0 or self.score_ks.critical > 1.0:
            raise InvalidDriftPolicyError("KS threshold critical bound must be <= 1.0.")
        if self.missing_rate_delta.critical > 1.0 or self.cancellation_rate_delta.critical > 1.0:
            raise InvalidDriftPolicyError("Rate-delta threshold critical bound must be <= 1.0.")
        if self.calibration_bias.critical > 1.0 or self.calibration_ece_q10.critical > 1.0:
            raise InvalidDriftPolicyError("Calibration threshold critical bound must be <= 1.0.")
        if not isinstance(self.prior_shift, PriorShiftThresholdConfig):
            raise InvalidDriftPolicyError("prior_shift must be a PriorShiftThresholdConfig.")
        if not isinstance(self.entity_shock, EntityShockThresholdConfig):
            raise InvalidDriftPolicyError("entity_shock must be an EntityShockThresholdConfig.")

        object.__setattr__(self, "schema_version", schema_ver)
        object.__setattr__(self, "policy_version", self.policy_version.strip())
        object.__setattr__(self, "policy_rationale", self.policy_rationale.strip())
        object.__setattr__(self, "anac_label_lag_days", lag_days)
        object.__setattr__(self, "psi_n_bins", n_bins)
        object.__setattr__(self, "psi_epsilon", eps)

    @property
    def label_lag(self) -> timedelta:
        """Authoritative ANAC VRA publication lag as a :class:`datetime.timedelta`."""
        return timedelta(days=self.anac_label_lag_days)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic JSON-compatible mapping."""
        return {
            "anac_label_lag_days": self.anac_label_lag_days,
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "policy_rationale": self.policy_rationale,
            "policy_version": self.policy_version,
            "psi_epsilon": self.psi_epsilon,
            "psi_n_bins": self.psi_n_bins,
            "reconciliation_mode": self.reconciliation_mode.value,
            "schema_version": self.schema_version,
            "thresholds": {
                "calibration_bias": self.calibration_bias.to_dict(),
                "calibration_ece_q10": self.calibration_ece_q10.to_dict(),
                "cancellation_rate_delta": self.cancellation_rate_delta.to_dict(),
                "entity_shock": self.entity_shock.to_dict(),
                "feature_ks": self.feature_ks.to_dict(),
                "feature_psi": self.feature_psi.to_dict(),
                "missing_rate_delta": self.missing_rate_delta.to_dict(),
                "prior_shift": self.prior_shift.to_dict(),
                "score_ks": self.score_ks.to_dict(),
                "score_psi": self.score_psi.to_dict(),
            },
        }

    def canonical_sha256(self) -> str:
        """Compute deterministic SHA-256 digest of the canonical policy payload."""
        serialized = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DriftMonitoringPolicy:
        """Validate and construct a :class:`DriftMonitoringPolicy` from JSON."""
        raw = _require_mapping(payload, field_name="drift_policy")
        required_top = (
            "schema_version",
            "policy_version",
            "policy_rationale",
            "anac_label_lag_days",
            "reconciliation_mode",
            "psi_n_bins",
            "psi_epsilon",
            "holdout_rows_accessed",
            "thresholds",
        )
        missing = [k for k in required_top if k not in raw]
        if missing:
            raise InvalidDriftPolicyError(
                "Drift policy JSON is missing required key(s): " + ", ".join(missing)
            )

        raw_mode = raw["reconciliation_mode"]
        if not isinstance(raw_mode, str):
            raise InvalidDriftPolicyError(
                f"reconciliation_mode must be a string; got {type(raw_mode).__name__}."
            )
        try:
            mode = ReconciliationMode(raw_mode.strip())
        except ValueError as exc:
            raise InvalidDriftPolicyError(
                f"Unknown reconciliation_mode={raw_mode!r}; "
                f"expected one of {[m.value for m in ReconciliationMode]}."
            ) from exc

        thresholds = _require_mapping(raw["thresholds"], field_name="thresholds")
        required_thresholds = (
            "feature_psi",
            "feature_ks",
            "missing_rate_delta",
            "score_psi",
            "score_ks",
            "prior_shift",
            "calibration_bias",
            "calibration_ece_q10",
            "cancellation_rate_delta",
            "entity_shock",
        )
        missing_t = [k for k in required_thresholds if k not in thresholds]
        if missing_t:
            raise InvalidDriftPolicyError(
                "Drift policy thresholds missing required section(s): " + ", ".join(missing_t)
            )

        return cls(
            schema_version=raw["schema_version"],
            policy_version=raw["policy_version"],
            policy_rationale=raw["policy_rationale"],
            anac_label_lag_days=raw["anac_label_lag_days"],
            reconciliation_mode=mode,
            psi_n_bins=raw["psi_n_bins"],
            psi_epsilon=raw["psi_epsilon"],
            holdout_rows_accessed=raw["holdout_rows_accessed"],
            feature_psi=AlertThresholdBand.from_dict(
                thresholds["feature_psi"],
                field_name="thresholds.feature_psi",
            ),
            feature_ks=AlertThresholdBand.from_dict(
                thresholds["feature_ks"],
                field_name="thresholds.feature_ks",
            ),
            missing_rate_delta=AlertThresholdBand.from_dict(
                thresholds["missing_rate_delta"],
                field_name="thresholds.missing_rate_delta",
            ),
            score_psi=AlertThresholdBand.from_dict(
                thresholds["score_psi"],
                field_name="thresholds.score_psi",
            ),
            score_ks=AlertThresholdBand.from_dict(
                thresholds["score_ks"],
                field_name="thresholds.score_ks",
            ),
            prior_shift=PriorShiftThresholdConfig.from_dict(thresholds["prior_shift"]),
            calibration_bias=AlertThresholdBand.from_dict(
                thresholds["calibration_bias"],
                field_name="thresholds.calibration_bias",
            ),
            calibration_ece_q10=AlertThresholdBand.from_dict(
                thresholds["calibration_ece_q10"],
                field_name="thresholds.calibration_ece_q10",
            ),
            cancellation_rate_delta=AlertThresholdBand.from_dict(
                thresholds["cancellation_rate_delta"],
                field_name="thresholds.cancellation_rate_delta",
            ),
            entity_shock=EntityShockThresholdConfig.from_dict(thresholds["entity_shock"]),
        )


def compute_brt_month_bounds_utc(year: int, month: int) -> tuple[datetime, datetime]:
    """Return exact half-open UTC bounds ``[month_start_utc, next_month_start_utc)`` in BRT."""
    if isinstance(year, bool) or not isinstance(year, int) or year < 2000 or year > 2100:
        raise InvalidDriftPolicyError(f"year must be an integer in [2000, 2100]; got {year!r}.")
    if isinstance(month, bool) or not isinstance(month, int) or month < 1 or month > 12:
        raise InvalidDriftPolicyError(f"month must be an integer in 1..12; got {month!r}.")
    start_utc = brt_wall_to_utc(year, month, 1)
    if month == 12:
        end_utc = brt_wall_to_utc(year + 1, 1, 1)
    else:
        end_utc = brt_wall_to_utc(year, month + 1, 1)
    return start_utc, end_utc


def compute_monthly_reconciliation_available_utc(
    year: int,
    month: int,
    *,
    label_lag: timedelta = ANAC_VRA_PUBLICATION_LAG,
) -> datetime:
    """Return the UTC timestamp when monthly ANAC VRA labels for ``year-month`` mature.

    Under ANAC's monthly VRA publication cadence, cohort ``YYYY-MM`` closes at
    ``next_month_start_brt`` (``00:00 BRT`` on the 1st of the following month)
    and becomes reconcilable ``label_lag`` later (default ``27 days``).
    """
    validated_lag = validate_history_lag(label_lag, field_name="label_lag")
    _, month_end_utc = compute_brt_month_bounds_utc(year, month)
    return month_end_utc + validated_lag


def compute_flight_reconciliation_available_utc(
    *,
    dep_sched_utc: datetime,
    arr_act_utc: datetime | None = None,
    label_lag: timedelta = ANAC_VRA_PUBLICATION_LAG,
) -> datetime:
    """Return the UTC timestamp when a single flight's label matures under rolling lag.

    Uses ``max(dep_sched_utc, arr_act_utc) + label_lag`` when ``arr_act_utc`` is
    present so severely delayed arrivals (up to ``+48 h``) are never reconciled
    before ``arr_act_utc + label_lag``.
    """
    validated_lag = validate_history_lag(label_lag, field_name="label_lag")
    dep_utc = ensure_utc_datetime(dep_sched_utc, field_name="dep_sched_utc")
    if arr_act_utc is not None:
        arr_utc = ensure_utc_datetime(arr_act_utc, field_name="arr_act_utc")
        anchor = arr_utc if arr_utc >= dep_utc else dep_utc
    else:
        anchor = dep_utc
    return anchor + validated_lag


def classify_reconciliation_status(
    available_utc: datetime,
    *,
    as_of_utc: datetime,
) -> ReconciliationStatus:
    """Return ``RECONCILED`` iff ``available_utc <= as_of_utc``, else ``PENDING_LABEL_LAG``."""
    avail = ensure_utc_datetime(available_utc, field_name="available_utc")
    as_of = ensure_utc_datetime(as_of_utc, field_name="as_of_utc")
    if avail <= as_of:
        return ReconciliationStatus.RECONCILED
    return ReconciliationStatus.PENDING_LABEL_LAG


def build_default_drift_monitoring_policy() -> DriftMonitoringPolicy:
    """Construct the canonical pre-registered ``v1.0.0`` drift monitoring policy."""
    return DriftMonitoringPolicy(
        schema_version=DRIFT_POLICY_SCHEMA_VERSION,
        policy_version=DEFAULT_DRIFT_POLICY_VERSION,
        policy_rationale=(
            "Pre-registered drift and regime-shift monitoring thresholds authored prior to "
            "executing `make drift` over 2024-2025 development data (0 holdout rows accessed). "
            "Covariate PSI (0.10/0.25) follows the canonical Siddiqi stability scale with "
            "reference-anchored 10-bin quantiles, exact discrete bins for low-cardinality "
            "features, explicit missing/unseen buckets, and symmetric epsilon=1e-6 "
            "renormalization. KS alerts gate strictly on effect size D (0.10/0.20 for features, "
            "0.05/0.10 for output probabilities) rather than large-N p-values. Label prior shift, "
            "calibration drift, and cancellation censoring reconciliation strictly enforce the "
            "~27-day ANAC VRA publication lag."
        ),
        anac_label_lag_days=ANAC_VRA_PUBLICATION_LAG_DAYS,
        reconciliation_mode=ReconciliationMode.MONTHLY_BATCH,
        psi_n_bins=DEFAULT_PSI_N_BINS,
        psi_epsilon=DEFAULT_PSI_EPSILON,
        holdout_rows_accessed=0,
        feature_psi=AlertThresholdBand(warning=0.10, critical=0.25),
        feature_ks=AlertThresholdBand(warning=0.10, critical=0.20),
        missing_rate_delta=AlertThresholdBand(warning=0.02, critical=0.05),
        score_psi=AlertThresholdBand(warning=0.10, critical=0.25),
        score_ks=AlertThresholdBand(warning=0.05, critical=0.10),
        prior_shift=PriorShiftThresholdConfig(
            warning_abs=0.005,
            critical_abs=0.010,
            warning_rel=0.20,
            critical_rel=0.35,
            warning_min_abs_for_rel=0.003,
            critical_min_abs_for_rel=0.005,
        ),
        calibration_bias=AlertThresholdBand(warning=0.005, critical=0.010),
        calibration_ece_q10=AlertThresholdBand(warning=0.005, critical=0.010),
        cancellation_rate_delta=AlertThresholdBand(warning=0.010, critical=0.025),
        entity_shock=EntityShockThresholdConfig(
            volume_drop_warning_pct=0.25,
            volume_drop_critical_pct=0.50,
            cancel_rate_delta_warning=0.05,
            cancel_rate_delta_critical=0.10,
        ),
    )
