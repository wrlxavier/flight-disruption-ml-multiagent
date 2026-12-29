"""ML Engine application layer.

Responsibility:
    Use cases (tactical prediction, replay scenario listing, backup flight search),
    holdout firewall enforcement, and port interfaces for snapshots, predictors,
    model registries, and schedule repositories.

Allowed dependencies:
    Python standard library and ``flight_ml.domain`` only.
"""

from __future__ import annotations

from flight_ml.application.holdout_firewall import (
    DEFAULT_SCANNED_MODULE_PREFIXES,
    FORBIDDEN_CALLER_FUNCTION_PREFIXES,
    FORBIDDEN_CALLER_MODULE_SEGMENTS,
    AuthorizedHoldoutEntrypoint,
    CallFrameInfo,
    assert_timestamp_in_holdout_window,
    verify_holdout_access,
)

__all__ = [
    "DEFAULT_SCANNED_MODULE_PREFIXES",
    "FORBIDDEN_CALLER_FUNCTION_PREFIXES",
    "FORBIDDEN_CALLER_MODULE_SEGMENTS",
    "AuthorizedHoldoutEntrypoint",
    "CallFrameInfo",
    "assert_timestamp_in_holdout_window",
    "verify_holdout_access",
]
