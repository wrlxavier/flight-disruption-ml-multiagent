"""Stable domain exception hierarchy for the ML engine.

Every domain exception carries a machine-readable ``code`` attribute so the
application and presentation layers (M2-01, M2-03, M2-04) can map invariant
violations to deterministic error responses without coupling domain rules to
HTTP or framework types.
"""

from __future__ import annotations

from datetime import datetime, timedelta


class DomainError(ValueError):
    """Base exception for all ``flight_ml.domain`` invariant violations."""

    default_code: str = "DOMAIN_ERROR"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        self.code: str = code or self.default_code
        super().__init__(message)


class InvalidTimestampError(DomainError):
    """Raised when a timestamp is missing timezone info or violates time invariants."""

    default_code: str = "INVALID_TIMESTAMP"


class CausalCutoffViolationError(DomainError):
    """Raised when an observation or snapshot timestamp is later than the T-2 h cutoff."""

    default_code: str = "CAUSAL_CUTOFF_VIOLATION"

    def __init__(
        self,
        *,
        cutoff_utc: datetime,
        observed_at_utc: datetime,
        source: str,
    ) -> None:
        self.cutoff_utc: datetime = cutoff_utc
        self.observed_at_utc: datetime = observed_at_utc
        self.source: str = source
        self.excess: timedelta = observed_at_utc - cutoff_utc
        super().__init__(
            f"Causal cutoff violation for '{source}': observation timestamp "
            f"{observed_at_utc.isoformat()} exceeds cutoff {cutoff_utc.isoformat()} "
            f"by {self.excess.total_seconds():.6f} s."
        )


class PostCutoffFeatureError(DomainError):
    """Raised when a snapshot feature mapping contains post-cutoff outcome or target keys."""

    default_code: str = "POST_CUTOFF_FEATURE_LEAK"

    def __init__(self, forbidden_features: tuple[str, ...]) -> None:
        self.forbidden_features: tuple[str, ...] = forbidden_features
        joined = ", ".join(forbidden_features)
        super().__init__(
            f"Context snapshot contains forbidden post-cutoff outcome/target feature(s): {joined}."
        )


class InvalidFlightError(DomainError):
    """Raised when a scheduled flight or flight key violates domain invariants."""

    default_code: str = "INVALID_FLIGHT"


class InvalidSnapshotError(DomainError):
    """Raised when a context snapshot violates non-cutoff structural invariants."""

    default_code: str = "INVALID_SNAPSHOT"


class InvalidTargetValueError(DomainError):
    """Raised when an arrival delay value cannot be evaluated into a binary target."""

    default_code: str = "INVALID_TARGET_VALUE"


class InvalidCriticalityError(DomainError):
    """Raised when a trip criticality value is unknown or invalid."""

    default_code: str = "INVALID_CRITICALITY"


class InvalidCostError(DomainError):
    """Raised when false-positive or false-negative costs are non-positive or non-finite."""

    default_code: str = "INVALID_COST"


class InvalidThresholdPolicyError(DomainError):
    """Raised when a criticality threshold policy is incomplete or non-monotonic."""

    default_code: str = "INVALID_THRESHOLD_POLICY"


class InvalidProbabilityError(DomainError):
    """Raised when a probability or rate falls outside [0.0, 1.0] or is non-finite."""

    default_code: str = "INVALID_PROBABILITY"


class InvalidPredictionError(DomainError):
    """Raised when a tactical prediction or driver violates domain consistency invariants."""

    default_code: str = "INVALID_PREDICTION"


class InvalidSplitBoundaryError(DomainError):
    """Raised when a temporal split or fold boundary specification is malformed."""

    default_code: str = "INVALID_SPLIT_BOUNDARY"


class SplitLeakageError(DomainError):
    """Raised when a training split violates departure-purge or arrival-cutoff invariants."""

    default_code: str = "SPLIT_LEAKAGE_VIOLATION"


class HoldoutFirewallError(DomainError):
    """Raised when code attempts to read the blind 2026 holdout outside authorized entry points."""

    default_code: str = "HOLDOUT_FIREWALL_VIOLATION"


class InvalidHistoryLagError(DomainError):
    """Raised when a historical availability lag or resolution buffer is negative or malformed."""

    default_code: str = "INVALID_HISTORY_LAG"


class InvalidFeatureParameterError(DomainError):
    """Raised when a feature-engineering configuration parameter violates domain bounds."""

    default_code: str = "INVALID_FEATURE_PARAMETER"


class InvalidDriftPolicyError(DomainError):
    """Raised when a drift monitoring policy or threshold configuration violates invariants."""

    default_code: str = "INVALID_DRIFT_POLICY"


class FlightNotFoundError(DomainError):
    """Raised when a requested flight key does not match any scheduled flight."""

    default_code: str = "FLIGHT_NOT_FOUND"


class AmbiguousFlightKeyError(DomainError):
    """Raised when a flight key resolves to more than one scheduled flight record."""

    default_code: str = "AMBIGUOUS_FLIGHT_KEY"


class ModelNotReadyError(DomainError):
    """Raised when no active champion model is loaded and available for inference."""

    default_code: str = "MODEL_NOT_READY"


class ScenarioNotFoundError(DomainError):
    """Raised when a requested replay scenario identifier does not exist."""

    default_code: str = "SCENARIO_NOT_FOUND"


class InvalidBackupSearchError(DomainError):
    """Raised when backup-flight search parameters violate application invariants."""

    default_code: str = "INVALID_BACKUP_SEARCH"
