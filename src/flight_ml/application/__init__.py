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
    assert_brt_date_in_holdout,
    assert_flight_in_holdout,
    assert_timestamp_in_holdout_window,
    assert_window_in_holdout,
    verify_holdout_access,
)
from flight_ml.application.ports import (
    ChampionModelInfo,
    ContextSnapshotPort,
    ModelRegistryPort,
    PredictorPort,
    PredictorResult,
    ScheduleRepositoryPort,
)
from flight_ml.application.use_cases import (
    DEFAULT_BACKUP_MAX_OFFSET_HOURS,
    DEFAULT_BACKUP_MIN_OFFSET_HOURS,
    GROUND_TRANSFER_NOT_VALIDATED_NOTICE,
    OVERNIGHT_DEPARTURE_HOUR_BRT,
    BackupFlightCandidate,
    BackupFlightSearchResult,
    FindBackupFlights,
    FindBackupFlightsRequest,
    ListReplayScenarios,
    PredictTactical,
    PredictTacticalRequest,
    ReplayScenarioBatch,
    ReplayScenarioDefinition,
)

__all__ = [
    "DEFAULT_BACKUP_MAX_OFFSET_HOURS",
    "DEFAULT_BACKUP_MIN_OFFSET_HOURS",
    "DEFAULT_SCANNED_MODULE_PREFIXES",
    "FORBIDDEN_CALLER_FUNCTION_PREFIXES",
    "FORBIDDEN_CALLER_MODULE_SEGMENTS",
    "GROUND_TRANSFER_NOT_VALIDATED_NOTICE",
    "OVERNIGHT_DEPARTURE_HOUR_BRT",
    "AuthorizedHoldoutEntrypoint",
    "BackupFlightCandidate",
    "BackupFlightSearchResult",
    "CallFrameInfo",
    "ChampionModelInfo",
    "ContextSnapshotPort",
    "FindBackupFlights",
    "FindBackupFlightsRequest",
    "ListReplayScenarios",
    "ModelRegistryPort",
    "PredictTactical",
    "PredictTacticalRequest",
    "PredictorPort",
    "PredictorResult",
    "ReplayScenarioBatch",
    "ReplayScenarioDefinition",
    "ScheduleRepositoryPort",
    "assert_brt_date_in_holdout",
    "assert_flight_in_holdout",
    "assert_timestamp_in_holdout_window",
    "assert_window_in_holdout",
    "verify_holdout_access",
]
