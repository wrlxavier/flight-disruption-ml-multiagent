"""Serving-safe loader and atomic writer for versioned criticality threshold configs.

Kept strictly inside ``flight_ml.infrastructure.ml`` with zero imports from
``flight_ml.infrastructure.evaluation`` or any Holdout Firewall forbidden
module segment so ``M1-14`` blind holdout evaluation and ``M2`` tactical
inference / 2026 replay serving can load ``config/decision_thresholds.json``
cleanly without triggering the Holdout Firewall.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from flight_ml.domain import (
    InvalidThresholdPolicyError,
    VersionedThresholdPolicy,
)

DEFAULT_DECISION_THRESHOLDS_REL_PATH: Path = Path("config/decision_thresholds.json")


def load_versioned_threshold_policy(
    path: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> VersionedThresholdPolicy:
    """Load and strictly validate a :class:`VersionedThresholdPolicy` from JSON.

    Args:
        path: Explicit path to a threshold policy JSON file. When omitted,
            resolves ``<repo_root>/config/decision_thresholds.json`` (defaulting
            ``repo_root`` to ``Path.cwd()``).
        repo_root: Optional repository root used when ``path`` is omitted.

    Returns:
        A validated, immutable :class:`VersionedThresholdPolicy`.

    Raises:
        FileNotFoundError: If the target file does not exist.
        InvalidThresholdPolicyError: If the JSON payload is malformed or violates
            domain monotonicity, completeness, rationale, or holdout invariants.
        InvalidCostError: If any ``C_FP`` / ``C_FN`` / ``t*`` entry is invalid.
        InvalidCriticalityError: If any criticality key is unrecognized.
    """
    resolved = (
        path.resolve()
        if path is not None
        else ((repo_root or Path.cwd()).resolve() / DEFAULT_DECISION_THRESHOLDS_REL_PATH)
    )
    if not resolved.is_file():
        raise FileNotFoundError(f"Decision thresholds config not found: {resolved}")

    try:
        raw_payload: Any = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InvalidThresholdPolicyError(
            f"Decision thresholds config {resolved} contains invalid JSON: {exc}"
        ) from exc

    return VersionedThresholdPolicy.from_dict(raw_payload)


def save_versioned_threshold_policy(
    policy: VersionedThresholdPolicy,
    path: Path,
) -> Path:
    """Atomically write ``policy`` as deterministic, sorted-key JSON."""
    if not isinstance(policy, VersionedThresholdPolicy):
        raise InvalidThresholdPolicyError(
            f"policy must be a VersionedThresholdPolicy; got {type(policy).__name__}."
        )
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(policy.to_dict(), indent=2, sort_keys=True) + "\n"
    tmp_path = resolved.with_name(f"{resolved.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, resolved)
    return resolved
