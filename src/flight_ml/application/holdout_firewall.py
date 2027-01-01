"""Application-layer Holdout Firewall policy and call-stack provenance rules.

Enforces two independent anti-contamination guarantees before any row-level
2026 blind holdout data may be accessed:

1. **Zero training/tuning/calibration/ablation ancestors on the call stack:**
   Scans project frames across the active call stack (restricted to project
   namespaces so third-party frameworks such as ``pytest``, ``uvicorn``,
   ``fastapi``, or ``asyncio`` never trigger false positives). If any project
   ancestor belongs to a training, fitting, calibration, hyperparameter-tuning,
   rolling-origin validation, or ablation module or function, holdout access is
   unconditionally rejected with :class:`HoldoutFirewallError` — even if an
   authorized entry point is called indirectly.
2. **Explicit entry-point allowlist injection (Dependency Inversion):**
   Requires at least one frame on the call stack to match an injected
   :class:`AuthorizedHoldoutEntrypoint` registered for the requested
   :class:`HoldoutAccessPurpose` (``FINAL_EVALUATION`` or ``OPERATIONAL_REPLAY``).
   Concrete infrastructure module paths are never hardcoded in ``application``.

Allowed dependencies:
    Python standard library and ``flight_ml.domain`` only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import PurePath

from flight_ml.domain import (
    HOLDOUT_END_UTC,
    HOLDOUT_START_UTC,
    HoldoutAccessPurpose,
    HoldoutFirewallError,
    ScheduledFlight,
    brt_wall_to_utc,
    ensure_utc_datetime,
)

# Project top-level module prefixes eligible for forbidden-caller scanning.
# Third-party runtime/test frameworks (pytest, _pytest, pluggy, uvicorn,
# fastapi, starlette, asyncio, polars, etc.) are intentionally excluded.
DEFAULT_SCANNED_MODULE_PREFIXES: tuple[str, ...] = (
    "flight_ml",
    "scripts",
    "__main__",
    "tests",
)

# Exact dot-separated module segments (or segment prefixes followed by "_")
# identifying training, tuning, calibration, rolling-origin, or ablation code.
FORBIDDEN_CALLER_MODULE_SEGMENTS: frozenset[str] = frozenset(
    {
        "ablation",
        "calibrate",
        "calibration",
        "calibrator",
        "feature_selection",
        "hyperopt",
        "optuna",
        "rolling_origin",
        "threshold_tuning",
        "train",
        "trainer",
        "training",
        "tune",
        "tuner",
        "tuning",
    }
)

# Word-boundary function/method prefixes (exact match ``prefix`` or ``prefix_*``)
# identifying training, fitting, calibration, tuning, or ablation call frames.
FORBIDDEN_CALLER_FUNCTION_PREFIXES: tuple[str, ...] = (
    "calibrate",
    "fit",
    "optimize_hyperparameters",
    "run_ablation",
    "run_rolling_origin",
    "select_features",
    "train",
    "tune",
)


@dataclass(frozen=True, slots=True)
class CallFrameInfo:
    """Lightweight, I/O-free metadata for one Python stack frame."""

    module_name: str
    function_name: str
    qualname: str = ""
    filename: str = ""


@dataclass(frozen=True, slots=True)
class AuthorizedHoldoutEntrypoint:
    """Declarative capability binding an authorized caller frame to a purpose."""

    module_name: str
    function_name: str
    purpose: HoldoutAccessPurpose

    def __post_init__(self) -> None:
        if not isinstance(self.module_name, str) or not self.module_name.strip():
            raise ValueError("AuthorizedHoldoutEntrypoint.module_name must be non-empty.")
        if not isinstance(self.function_name, str) or not self.function_name.strip():
            raise ValueError("AuthorizedHoldoutEntrypoint.function_name must be non-empty.")
        if not isinstance(self.purpose, HoldoutAccessPurpose):
            raise ValueError(
                "AuthorizedHoldoutEntrypoint.purpose must be a HoldoutAccessPurpose; "
                f"got {type(self.purpose).__name__}."
            )
        object.__setattr__(self, "module_name", self.module_name.strip())
        object.__setattr__(self, "function_name", self.function_name.strip())

    def matches(self, frame: CallFrameInfo) -> bool:
        """Return True iff ``frame`` originates from this exact module and function."""
        if frame.module_name != self.module_name:
            return False
        if frame.function_name == self.function_name:
            return True
        return bool(frame.qualname and frame.qualname == self.function_name)


def _matches_module_prefix(module_name: str, prefix: str) -> bool:
    return module_name == prefix or module_name.startswith(f"{prefix}.")


def _is_scanned_project_module(
    module_name: str,
    scanned_module_prefixes: Sequence[str],
) -> bool:
    if not module_name:
        return False
    return any(_matches_module_prefix(module_name, prefix) for prefix in scanned_module_prefixes)


def _segment_is_forbidden(segment: str) -> bool:
    lowered = segment.lower()
    if lowered in FORBIDDEN_CALLER_MODULE_SEGMENTS:
        return True
    return any(lowered.startswith(f"{token}_") for token in FORBIDDEN_CALLER_MODULE_SEGMENTS)


def _function_name_is_forbidden(name: str) -> bool:
    lowered = name.lower()
    return any(
        lowered == prefix or lowered.startswith(f"{prefix}_")
        for prefix in FORBIDDEN_CALLER_FUNCTION_PREFIXES
    )


def _detect_forbidden_project_caller(frame: CallFrameInfo) -> str | None:
    """Return a diagnostic reason if ``frame`` is a forbidden training/tuning caller."""
    module_name = frame.module_name.strip()
    is_test_module = _matches_module_prefix(module_name, "tests")

    # 1. Module segment check (skip tests.* module path segments themselves so test
    #    files such as tests/leakage/test_... do not self-trigger on file names).
    if not is_test_module:
        segments = [seg for seg in module_name.split(".") if seg]
        if module_name == "__main__" and frame.filename:
            stem = PurePath(frame.filename).stem
            if stem:
                segments.append(stem)
        for seg in segments:
            if _segment_is_forbidden(seg):
                return (
                    f"forbidden training/calibration/tuning module segment {seg!r} "
                    f"in module {module_name!r}"
                )

    # 2. Function / method name check.
    #    In tests.*, exempt top-level pytest test_* functions so test drivers
    #    can invoke valid entry points regardless of the test's descriptive name,
    #    while still checking all non-test_* helper functions and class methods.
    candidate_names: list[str] = []
    if frame.function_name:
        candidate_names.append(frame.function_name)
    if frame.qualname:
        leaf = frame.qualname.split(".")[-1]
        if leaf and leaf not in candidate_names:
            candidate_names.append(leaf)

    for candidate in candidate_names:
        if is_test_module and candidate.startswith("test_"):
            continue
        if _function_name_is_forbidden(candidate):
            display = frame.qualname or frame.function_name
            return (
                f"forbidden training/fitting/calibration caller {display!r} "
                f"in module {module_name!r}"
            )

    return None


def verify_holdout_access(
    *,
    purpose: HoldoutAccessPurpose,
    call_stack: Sequence[CallFrameInfo],
    authorized_entrypoints: Sequence[AuthorizedHoldoutEntrypoint],
    scanned_module_prefixes: Sequence[str] = DEFAULT_SCANNED_MODULE_PREFIXES,
) -> AuthorizedHoldoutEntrypoint:
    """Verify that reading the 2026 holdout is authorized across ``call_stack``.

    Args:
        purpose: Explicit operational purpose (``FINAL_EVALUATION`` or
            ``OPERATIONAL_REPLAY``).
        call_stack: Active call frames ordered from innermost to outermost.
        authorized_entrypoints: Injected registry of allowed entry points.
        scanned_module_prefixes: Project top-level module prefixes scanned for
            forbidden training/calibration/tuning/ablation ancestors.

    Returns:
        The matched :class:`AuthorizedHoldoutEntrypoint`.

    Raises:
        HoldoutFirewallError: If ``purpose`` is invalid, ``call_stack`` is
            empty, any project frame on the stack matches a forbidden training
            or calibration caller, or no registered entry point for ``purpose``
            is present on the stack.
    """
    if not isinstance(purpose, HoldoutAccessPurpose):
        raise HoldoutFirewallError(
            "Holdout access requires a valid HoldoutAccessPurpose "
            f"(FINAL_EVALUATION or OPERATIONAL_REPLAY); got {purpose!r}."
        )
    if not call_stack:
        raise HoldoutFirewallError(
            "Holdout firewall cannot verify caller provenance on an empty call stack."
        )

    # Step 1: Full-stack denylist check over project frames (blocks both direct
    # calls from training code and indirect Trojan calls through valid wrappers).
    for frame in call_stack:
        if not _is_scanned_project_module(frame.module_name, scanned_module_prefixes):
            continue
        violation_reason = _detect_forbidden_project_caller(frame)
        if violation_reason is not None:
            raise HoldoutFirewallError(
                f"Holdout firewall blocked access for purpose={purpose.value!r}: "
                f"detected {violation_reason} on the active call stack."
            )

    # Step 2: Allowlist check requiring an explicitly registered entry point
    # matching the requested purpose.
    matching_for_purpose = [ep for ep in authorized_entrypoints if ep.purpose is purpose]
    if not matching_for_purpose:
        raise HoldoutFirewallError(
            f"Holdout firewall blocked access: zero authorized entry points are "
            f"registered for purpose={purpose.value!r}."
        )

    for frame in call_stack:
        for entrypoint in matching_for_purpose:
            if entrypoint.matches(frame):
                return entrypoint

    allowed_labels = ", ".join(
        f"{ep.module_name}:{ep.function_name}" for ep in matching_for_purpose
    )
    immediate = call_stack[0]
    raise HoldoutFirewallError(
        f"Holdout firewall blocked unauthorized caller "
        f"{immediate.module_name}:{immediate.qualname or immediate.function_name} "
        f"for purpose={purpose.value!r}. Holdout data may only be read through "
        f"authorized entry point(s): {allowed_labels}."
    )


def assert_timestamp_in_holdout_window(dep_sched_utc: datetime) -> datetime:
    """Assert that ``dep_sched_utc`` falls inside ``[HOLDOUT_START_UTC, HOLDOUT_END_UTC)``."""
    dep_utc = ensure_utc_datetime(dep_sched_utc, field_name="dep_sched_utc")
    if not (HOLDOUT_START_UTC <= dep_utc < HOLDOUT_END_UTC):
        raise HoldoutFirewallError(
            f"Timestamp {dep_utc.isoformat()} falls outside the blind 2026 holdout window "
            f"[{HOLDOUT_START_UTC.isoformat()}, {HOLDOUT_END_UTC.isoformat()})."
        )
    return dep_utc


def assert_flight_in_holdout(flight: ScheduledFlight) -> ScheduledFlight:
    """Assert that ``flight.dep_sched_utc`` lies inside the blind 2026 holdout window."""
    assert_timestamp_in_holdout_window(flight.dep_sched_utc)
    return flight


def assert_window_in_holdout(
    start_utc: datetime,
    end_utc: datetime,
) -> tuple[datetime, datetime]:
    """Assert that half-open interval ``[start_utc, end_utc)`` lies inside the 2026 holdout."""
    start = ensure_utc_datetime(start_utc, field_name="start_utc")
    end = ensure_utc_datetime(end_utc, field_name="end_utc")
    if end <= start:
        raise HoldoutFirewallError(
            f"Holdout window end_utc ({end.isoformat()}) must be strictly after "
            f"start_utc ({start.isoformat()})."
        )
    if start < HOLDOUT_START_UTC or end > HOLDOUT_END_UTC:
        raise HoldoutFirewallError(
            f"Requested window [{start.isoformat()}, {end.isoformat()}) falls outside the "
            f"blind 2026 holdout window [{HOLDOUT_START_UTC.isoformat()}, "
            f"{HOLDOUT_END_UTC.isoformat()})."
        )
    return start, end


def assert_brt_date_in_holdout(brt_date: date) -> date:
    """Assert that a BRT calendar date falls completely inside the Jan-Oct/2026 holdout."""
    if not isinstance(brt_date, date) or isinstance(brt_date, datetime):
        raise HoldoutFirewallError(
            f"brt_date must be a calendar date instance; got {type(brt_date).__name__}."
        )
    day_start_utc = brt_wall_to_utc(brt_date.year, brt_date.month, brt_date.day)
    next_day = brt_date + timedelta(days=1)
    day_end_utc = brt_wall_to_utc(next_day.year, next_day.month, next_day.day)
    assert_window_in_holdout(day_start_utc, day_end_utc)
    return brt_date
