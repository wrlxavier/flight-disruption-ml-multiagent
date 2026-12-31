"""Serving-safe loader and atomic writer for versioned drift monitoring configs.

Kept strictly inside ``flight_ml.infrastructure.ml`` with zero imports from
``flight_ml.infrastructure.evaluation`` so future governance endpoints
(``M4-07`` ``GET /v1/governance/summary``) and offline drift routines share one
validated configuration loader.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from flight_ml.domain import (
    DriftMonitoringPolicy,
    InvalidDriftPolicyError,
)

DEFAULT_DRIFT_THRESHOLDS_REL_PATH: Path = Path("config/drift_thresholds.json")


def load_drift_monitoring_policy(
    path: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> DriftMonitoringPolicy:
    """Load and strictly validate a :class:`DriftMonitoringPolicy` from JSON."""
    resolved = (
        path.resolve()
        if path is not None
        else ((repo_root or Path.cwd()).resolve() / DEFAULT_DRIFT_THRESHOLDS_REL_PATH)
    )
    if not resolved.is_file():
        raise FileNotFoundError(f"Drift monitoring thresholds config not found: {resolved}")

    try:
        raw_payload: Any = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InvalidDriftPolicyError(
            f"Drift monitoring thresholds config {resolved} contains invalid JSON: {exc}"
        ) from exc

    return DriftMonitoringPolicy.from_dict(raw_payload)


def save_drift_monitoring_policy(
    policy: DriftMonitoringPolicy,
    path: Path,
) -> Path:
    """Atomically write ``policy`` as deterministic, sorted-key JSON."""
    if not isinstance(policy, DriftMonitoringPolicy):
        raise InvalidDriftPolicyError(
            f"policy must be a DriftMonitoringPolicy; got {type(policy).__name__}."
        )
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(policy.to_dict(), indent=2, sort_keys=True) + "\n"
    tmp_path = resolved.with_name(f"{resolved.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, resolved)
    return resolved
