"""Authorized entry points for reading the Jan-Oct/2026 blind holdout split.

These two functions are the **only** callers registered in
:data:`flight_ml.infrastructure.data.splits.AUTHORIZED_HOLDOUT_ENTRYPOINTS`:

1. :func:`load_holdout_for_final_evaluation` — for one-shot blind holdout
   scoring (``M1-14``) and frozen evaluation scenario selection (``M3-02``).
   Requires an explicit ``confirm_final_evaluation=True`` confirmation and emits
   a warning-level structured JSON audit log.
2. :func:`load_holdout_for_replay` — for the operational 2026 crisis replay
   service (``M2-05``). Compatible with both ``vra_scheduled.parquet`` and
   ``vra_clean.parquet``, projecting and stripping all post-cutoff outcome and
   target columns (:data:`FORBIDDEN_POST_CUTOFF_FEATURE_NAMES`) so replay
   decisions never observe hindsight outcomes.

Note:
    Even when called through these entry points, :func:`load_holdout_split`
    walks the full active Python call stack via ``sys._getframe()`` and raises
    :class:`HoldoutFirewallError` if any training, fitting, calibration,
    hyperparameter-tuning, rolling-origin, or ablation frame is an ancestor.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from common.logging import StructuredLogger
from flight_ml.domain import (
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    HoldoutAccessPurpose,
    HoldoutFirewallError,
)
from flight_ml.infrastructure.data.splits import load_holdout_split

_FIREWALL_AUDIT_LOGGER = StructuredLogger(
    logging.getLogger("flight_disruption.ml_engine.holdout_firewall"),
    service="ml-engine",
)


def _safe_pre_cutoff_columns(column_names: Sequence[str]) -> list[str]:
    """Filter out all post-cutoff outcome, cancellation, status, and target columns."""
    return [col for col in column_names if col.lower() not in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES]


def load_holdout_for_final_evaluation(
    clean_source: pl.DataFrame | Path,
    *,
    confirm_final_evaluation: bool = False,
    extra_scanned_module_prefixes: Sequence[str] = (),
) -> pl.DataFrame:
    """Authorized final-evaluation entry point for reading the 2026 blind holdout.

    Args:
        clean_source: Path to ``vra_clean.parquet`` or an in-memory clean VRA
            DataFrame.
        confirm_final_evaluation: Must be explicitly set to ``True`` to make
            reading holdout outcomes a deliberate, visible act.
        extra_scanned_module_prefixes: Optional extra top-level module prefixes
            scanned for forbidden training callers (used in dynamic-module tests).

    Returns:
        Polars DataFrame filtered strictly to ``[2026-01-01 00:00 BRT,
        2026-11-01 00:00 BRT)``.

    Raises:
        HoldoutFirewallError: If ``confirm_final_evaluation`` is not ``True`` or
            if any training/calibration/tuning/ablation frame is on the stack.
    """
    if not isinstance(confirm_final_evaluation, bool) or not confirm_final_evaluation:
        raise HoldoutFirewallError(
            "Final holdout evaluation requires explicit confirmation "
            "(confirm_final_evaluation=True)."
        )

    holdout_df = load_holdout_split(
        clean_source,
        purpose=HoldoutAccessPurpose.FINAL_EVALUATION,
        extra_scanned_module_prefixes=extra_scanned_module_prefixes,
    )
    source_kind = str(clean_source) if isinstance(clean_source, Path) else "in_memory_dataframe"
    _FIREWALL_AUDIT_LOGGER.warning(
        "holdout_final_evaluation_accessed",
        purpose=HoldoutAccessPurpose.FINAL_EVALUATION.value,
        row_count=holdout_df.height,
        source=source_kind,
    )
    return holdout_df


def load_holdout_for_replay(
    source: pl.DataFrame | Path,
    *,
    extra_scanned_module_prefixes: Sequence[str] = (),
) -> pl.DataFrame:
    """Authorized operational-replay entry point for the 2026 blind holdout.

    Works identically on ``vra_scheduled.parquet`` (recommended for ``M2-05`` so
    later-cancelled flights remain in the scheduled population without hindsight
    filtering) and ``vra_clean.parquet``, stripping every post-cutoff outcome,
    cancellation, status, justification, and target column before returning.
    """
    projected_cols: list[str] | None = None
    if isinstance(source, Path) and source.is_file():
        schema_names = pl.scan_parquet(source).collect_schema().names()
        projected_cols = _safe_pre_cutoff_columns(schema_names)

    holdout_df = load_holdout_split(
        source,
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY,
        projected_columns=projected_cols,
        extra_scanned_module_prefixes=extra_scanned_module_prefixes,
    )

    cols_to_drop = [
        col for col in holdout_df.columns if col.lower() in FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
    ]
    if cols_to_drop:
        holdout_df = holdout_df.drop(cols_to_drop)

    source_kind = str(source) if isinstance(source, Path) else "in_memory_dataframe"
    _FIREWALL_AUDIT_LOGGER.info(
        "holdout_replay_accessed",
        purpose=HoldoutAccessPurpose.OPERATIONAL_REPLAY.value,
        row_count=holdout_df.height,
        columns=list(holdout_df.columns),
        source=source_kind,
    )
    return holdout_df
