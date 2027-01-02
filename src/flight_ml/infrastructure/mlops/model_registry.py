"""MLflow 3 alias-based Model Registry adapter for atomic champion lifecycle (`M1-12`).

Key invariants enforced by this module:
- **Aliases only (zero stages):** assigns ``@challenger`` to every registered
  candidate version, promotes ``@champion`` only after automated promotion
  checks pass, and rolls back by reassigning ``@champion`` to the previous
  version via ``MlflowClient.set_registered_model_alias``. Deprecated MLflow 2
  stage APIs are never used.
- **Atomic unit:** logs and loads the LightGBM booster, serialized categorical
  encoder, ``FrozenEstimator``-derived calibrator, feature-registry contract,
  and zero-truncation lineage files as one MLflow 3 ``pyfunc`` model version
  via ``loader_module="flight_ml.infrastructure.ml.champion_bundle"`` (zero
  ``cloudpickle`` / ``pickle`` model serialization).
- **Zero-truncation lineage tags:** records fixed-length SHA-256 hashes from
  ``data/manifest.json``, Git commit metadata, feature-registry version/hash,
  and training/calibration windows on every registered model version.
- **Serving-safe imports:** never imports offline training, rolling-origin,
  calibration, or ablation modules so ``M1-14`` holdout evaluation and
  ``M2-02`` 2026 replay serving can load ``models:/<name>@champion`` cleanly.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from flight_ml.infrastructure.ml.champion_bundle import (
    AtomicChampionBundle,
    AtomicChampionMetadata,
    AtomicChampionPyFuncWrapper,
)
from flight_ml.infrastructure.mlops.lineage import (
    DataManifestLineage,
    FeatureListLineage,
    FeatureMatrixManifestLineage,
    GitLineage,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker

CHALLENGER_ALIAS: str = "challenger"
CHAMPION_ALIAS: str = "champion"
ATOMIC_MODEL_LOG_NAME: str = "atomic_champion"
ATOMIC_LOADER_MODULE: str = "flight_ml.infrastructure.ml.champion_bundle"

# Explicit offline-safe pip requirements preventing MLflow from shelling out or
# scanning environment metadata during local / offline pytest execution.
ATOMIC_BUNDLE_PIP_REQUIREMENTS: tuple[str, ...] = (
    "lightgbm>=4.6.0",
    "numpy>=2.2.0",
)

_MAX_MODEL_VERSION_TAG_LEN: int = 250


def _validate_alias_name(alias: str) -> str:
    cleaned = alias.strip().lstrip("@")
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ValueError(f"MLflow model alias must be a non-empty token; got {alias!r}.")
    return cleaned


def _validate_model_name(model_name: str) -> str:
    cleaned = model_name.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ValueError(
            f"MLflow registered model name must be a non-empty token; got {model_name!r}."
        )
    return cleaned


def _set_model_version_tags_checked(
    client: Any,
    *,
    model_name: str,
    version: str,
    tags: Mapping[str, str],
) -> None:
    """Attach model-version tags while enforcing zero silent value truncation."""
    for key in sorted(tags.keys()):
        val_str = str(tags[key])
        if len(key) > _MAX_MODEL_VERSION_TAG_LEN:
            raise ValueError(f"MLflow model version tag key exceeds 250 chars: {key!r}")
        if len(val_str) > _MAX_MODEL_VERSION_TAG_LEN:
            raise ValueError(
                f"MLflow model version tag {key!r} length ({len(val_str)}) exceeds "
                f"{_MAX_MODEL_VERSION_TAG_LEN} chars; store full payloads as bundle artifacts."
            )
        client.set_model_version_tag(name=model_name, version=str(version), key=key, value=val_str)


def build_model_version_lineage_tags(
    *,
    metadata: AtomicChampionMetadata,
    data_manifest_lineage: DataManifestLineage,
    feature_lineage: FeatureListLineage,
    git_lineage: GitLineage,
    feature_matrix_lineage: FeatureMatrixManifestLineage | None = None,
    extra_tags: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build fixed-length searchable version tags linking model to data, Git, and windows."""
    tags: dict[str, str] = {
        "causality.calibration_arrivals_in_2026_or_later": str(
            metadata.calibration_arrivals_in_2026_or_later
        ),
        "causality.holdout_rows_accessed": str(metadata.holdout_rows_accessed),
        "causality.train_arrivals_in_2025_or_later": str(metadata.train_arrivals_in_2025_or_later),
        "lineage.calibration_arrival_cutoff_utc": metadata.calibration_arrival_cutoff_utc,
        "lineage.calibration_rows": str(metadata.calibration_rows),
        "lineage.calibration_window": metadata.calibration_window,
        "lineage.calibration_window_end_utc": metadata.calibration_window_end_utc,
        "lineage.calibration_window_start_utc": metadata.calibration_window_start_utc,
        "lineage.calibrator_method": metadata.calibrator_method,
        "lineage.model_config_id": metadata.model_config_id,
        "lineage.target_column": metadata.target_column,
        "lineage.training_arrival_cutoff_utc": metadata.training_arrival_cutoff_utc,
        "lineage.training_rows": str(metadata.training_rows),
        "lineage.training_window": metadata.training_window,
        "lineage.training_window_end_utc": metadata.training_window_end_utc,
        "lineage.training_window_start_utc": metadata.training_window_start_utc,
        "mlops.atomic_bundle_schema_version": str(metadata.schema_version),
        "mlops.packaging_mode": "pickle_free_pyfunc_loader_module",
        "mlops.registry_policy": "aliases_only_no_stages",
        **data_manifest_lineage.to_tags(),
        **feature_lineage.to_tags(),
        **git_lineage.to_tags(),
    }
    if feature_matrix_lineage is not None:
        tags.update(feature_matrix_lineage.to_tags())
    if extra_tags is not None:
        for k, v in extra_tags.items():
            tags[str(k)] = str(v)
    return tags


@dataclass(frozen=True)
class RegisteredModelVersionInfo:
    """Resolved MLflow 3 registered model version metadata."""

    model_name: str
    version: str
    run_id: str | None
    source: str
    aliases: tuple[str, ...]
    tags: dict[str, str]
    current_stage: str
    model_uri: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "aliases": list(self.aliases),
            "current_stage": self.current_stage,
            "model_name": self.model_name,
            "model_uri": self.model_uri,
            "run_id": self.run_id,
            "source": self.source,
            "tags": dict(sorted(self.tags.items())),
            "version": self.version,
        }


@dataclass(frozen=True)
class LoadedChampionArtifact:
    """Atomically loaded serving bundle paired with its resolved MLflow version metadata."""

    bundle: AtomicChampionBundle
    version_info: RegisteredModelVersionInfo
    loaded_uri: str


@dataclass(frozen=True)
class PromotionCheckResult:
    """Outcome of a single automated promotion gate check."""

    name: str
    passed: bool
    summary: str
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "details": self.details,
            "name": self.name,
            "passed": self.passed,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class PromotionGateReport:
    """Aggregated outcome of all automated promotion checks for a ``@challenger``."""

    checks: tuple[PromotionCheckResult, ...]

    @property
    def passed(self) -> bool:
        """True iff at least one check ran and every check passed."""
        return bool(self.checks) and all(check.passed for check in self.checks)

    @property
    def failed_check_names(self) -> tuple[str, ...]:
        return tuple(check.name for check in self.checks if not check.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checks": [check.to_dict() for check in self.checks],
            "failed_checks": list(self.failed_check_names),
            "passed": self.passed,
        }


@dataclass(frozen=True)
class CandidateRegistrationResult:
    """Metadata returned after logging and tagging a new ``@challenger`` version."""

    version_info: RegisteredModelVersionInfo
    challenger_alias: str
    experiment_id: str
    experiment_name: str
    run_id: str
    tracking_uri: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "challenger_alias": self.challenger_alias,
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "run_id": self.run_id,
            "tracking_uri": self.tracking_uri,
            "version_info": self.version_info.to_dict(),
        }


@dataclass(frozen=True)
class PromotionDecisionResult:
    """Result of evaluating promotion gates and conditionally moving ``@champion``."""

    model_name: str
    candidate_version: str
    promoted: bool
    previous_champion_version: str | None
    active_champion_version: str | None
    gate_report: PromotionGateReport
    version_info: RegisteredModelVersionInfo

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_champion_version": self.active_champion_version,
            "candidate_version": self.candidate_version,
            "gate_report": self.gate_report.to_dict(),
            "model_name": self.model_name,
            "previous_champion_version": self.previous_champion_version,
            "promoted": self.promoted,
            "version_info": self.version_info.to_dict(),
        }


@dataclass(frozen=True)
class RollbackResult:
    """Auditable outcome of rolling ``@champion`` back to a previous registered version."""

    model_name: str
    previous_active_version: str
    rolled_back_to_version: str
    reason: str
    timestamp_utc: str
    verified_feature_registry_version: str
    verified_calibrator_method: str
    version_info: RegisteredModelVersionInfo

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "previous_active_version": self.previous_active_version,
            "reason": self.reason,
            "rolled_back_to_version": self.rolled_back_to_version,
            "timestamp_utc": self.timestamp_utc,
            "verified_calibrator_method": self.verified_calibrator_method,
            "verified_feature_registry_version": self.verified_feature_registry_version,
            "version_info": self.version_info.to_dict(),
        }


def _model_version_to_info(
    mv: Any,
    *,
    alias: str | None = None,
) -> RegisteredModelVersionInfo:
    name = str(mv.name)
    version = str(mv.version)
    aliases_raw = getattr(mv, "aliases", None) or ()
    tags_raw = getattr(mv, "tags", None) or {}
    uri = f"models:/{name}@{alias}" if alias is not None else f"models:/{name}/{version}"
    return RegisteredModelVersionInfo(
        model_name=name,
        version=version,
        run_id=str(mv.run_id) if getattr(mv, "run_id", None) else None,
        source=str(getattr(mv, "source", "")),
        aliases=tuple(sorted(str(a) for a in aliases_raw)),
        tags={str(k): str(v) for k, v in tags_raw.items()},
        current_stage=str(getattr(mv, "current_stage", "None")),
        model_uri=uri,
    )


def get_version_info(
    tracker: Mlflow3SqliteTracker,
    model_name: str,
    version: str,
) -> RegisteredModelVersionInfo:
    """Fetch metadata for an explicit registered model version."""
    clean_name = _validate_model_name(model_name)
    mv = tracker.client.get_model_version(name=clean_name, version=str(version))
    return _model_version_to_info(mv)


def get_version_info_by_alias(
    tracker: Mlflow3SqliteTracker,
    model_name: str,
    alias: str = CHAMPION_ALIAS,
) -> RegisteredModelVersionInfo | None:
    """Resolve a registered model alias, returning ``None`` if the model or alias does not exist."""
    clean_name = _validate_model_name(model_name)
    clean_alias = _validate_alias_name(alias)
    try:
        mv = tracker.client.get_model_version_by_alias(name=clean_name, alias=clean_alias)
    except Exception as exc:
        err_code = str(getattr(exc, "error_code", ""))
        if err_code == "RESOURCE_DOES_NOT_EXIST" or "not found" in str(exc).lower():
            return None
        raise
    return _model_version_to_info(mv, alias=clean_alias)


def _extract_bundle_from_pyfunc(pyfunc_model: Any, *, loaded_uri: str) -> AtomicChampionBundle:
    impl = getattr(pyfunc_model, "_model_impl", None)
    if isinstance(impl, AtomicChampionPyFuncWrapper):
        return impl.bundle
    bundle_attr = getattr(impl, "bundle", None)
    if isinstance(bundle_attr, AtomicChampionBundle):
        return bundle_attr
    raise TypeError(
        f"Loaded MLflow pyfunc model from {loaded_uri!r} does not wrap an "
        f"AtomicChampionBundle (got impl={type(impl).__name__})."
    )


def load_atomic_bundle_by_alias(
    tracker: Mlflow3SqliteTracker,
    model_name: str,
    alias: str = CHAMPION_ALIAS,
) -> LoadedChampionArtifact:
    """Atomically load ``models:/<model_name>@<alias>`` and return bundle + version info."""
    clean_name = _validate_model_name(model_name)
    clean_alias = _validate_alias_name(alias)
    version_info = get_version_info_by_alias(tracker, clean_name, alias=clean_alias)
    if version_info is None:
        raise LookupError(
            f"MLflow registered model alias 'models:/{clean_name}@{clean_alias}' does not exist "
            f"in {tracker.backend.tracking_uri}."
        )
    model_uri = f"models:/{clean_name}@{clean_alias}"
    with tracker.scoped_mlflow_uris() as mlflow_mod:
        pyfunc_model = mlflow_mod.pyfunc.load_model(model_uri)

    # Guard against TOCTOU alias reassignment between metadata lookup and pyfunc load.
    loaded_meta = getattr(pyfunc_model, "metadata", None)
    loaded_run_id = getattr(loaded_meta, "run_id", None)
    if (
        version_info.run_id is not None
        and loaded_run_id is not None
        and str(loaded_run_id) != version_info.run_id
    ):
        raise RuntimeError(
            f"Atomic load consistency error for {model_uri!r}: alias resolved to version "
            f"{version_info.version} (run_id={version_info.run_id!r}) but loaded artifact "
            f"carries run_id={loaded_run_id!r}."
        )
    after_info = get_version_info_by_alias(tracker, clean_name, alias=clean_alias)
    if after_info is None or after_info.version != version_info.version:
        raise RuntimeError(
            f"Atomic load consistency error for {model_uri!r}: alias moved during load "
            f"from version {version_info.version!r} to "
            f"{after_info.version if after_info is not None else None!r}."
        )

    bundle = _extract_bundle_from_pyfunc(pyfunc_model, loaded_uri=model_uri)
    return LoadedChampionArtifact(
        bundle=bundle,
        version_info=version_info,
        loaded_uri=model_uri,
    )


def load_atomic_bundle_by_version(
    tracker: Mlflow3SqliteTracker,
    model_name: str,
    version: str,
) -> LoadedChampionArtifact:
    """Atomically load ``models:/<model_name>/<version>`` and return bundle + version info."""
    clean_name = _validate_model_name(model_name)
    version_info = get_version_info(tracker, clean_name, version=str(version))
    model_uri = f"models:/{clean_name}/{version_info.version}"
    with tracker.scoped_mlflow_uris() as mlflow_mod:
        pyfunc_model = mlflow_mod.pyfunc.load_model(model_uri)
    bundle = _extract_bundle_from_pyfunc(pyfunc_model, loaded_uri=model_uri)
    return LoadedChampionArtifact(
        bundle=bundle,
        version_info=version_info,
        loaded_uri=model_uri,
    )


def register_atomic_champion_candidate(
    *,
    tracker: Mlflow3SqliteTracker,
    model_name: str,
    experiment_name: str,
    run_name: str,
    bundle: AtomicChampionBundle,
    version_tags: Mapping[str, str],
    run_params: Mapping[str, Any] | None = None,
    run_metrics: Mapping[str, float] | None = None,
    run_tags: Mapping[str, str] | None = None,
    extra_json_artifacts: Mapping[str, dict[str, Any]] | None = None,
    challenger_alias: str = CHALLENGER_ALIAS,
) -> CandidateRegistrationResult:
    """Package, log, register, tag, and assign ``@challenger`` to an atomic candidate version.

    Never promotes ``@champion`` and never calls deprecated stage APIs.
    """
    clean_name = _validate_model_name(model_name)
    clean_challenger = _validate_alias_name(challenger_alias)

    with tracker.start_run(experiment_name, run_name=run_name) as (experiment_id, run_id):
        if run_tags:
            tracker.log_tags(run_id, run_tags)
        if run_params:
            tracker.log_params(run_id, run_params)
        if run_metrics:
            tracker.log_metrics(run_id, run_metrics, step=0)

        tracker.log_json_artifact(
            run_id,
            bundle.feature_list_artifact,
            "lineage/feature_list.json",
        )
        tracker.log_json_artifact(
            run_id,
            bundle.data_manifest_artifact,
            "lineage/data_manifest_hashes.json",
        )
        tracker.log_json_artifact(
            run_id,
            bundle.metadata.to_dict(),
            "lineage/atomic_champion_metadata.json",
        )
        if extra_json_artifacts:
            for rel_path, payload in sorted(extra_json_artifacts.items()):
                tracker.log_json_artifact(run_id, payload, rel_path)

        with (
            tempfile.TemporaryDirectory(prefix="atomic_champion_bundle_") as tmp_dir,
            tracker.scoped_mlflow_uris() as mlflow_mod,
        ):
            bundle_dir = bundle.save_to_dir(Path(tmp_dir) / "bundle")
            with mlflow_mod.start_run(run_id=run_id):
                model_info = mlflow_mod.pyfunc.log_model(
                    name=ATOMIC_MODEL_LOG_NAME,
                    loader_module=ATOMIC_LOADER_MODULE,
                    data_path=str(bundle_dir),
                    pip_requirements=list(ATOMIC_BUNDLE_PIP_REQUIREMENTS),
                    registered_model_name=clean_name,
                    metadata={
                        "calibrator_method": bundle.metadata.calibrator_method,
                        "feature_registry_schema_hash": (
                            bundle.metadata.feature_registry_schema_hash
                        ),
                        "feature_registry_version": bundle.metadata.feature_registry_version,
                        "model_config_id": bundle.metadata.model_config_id,
                        "target_column": bundle.metadata.target_column,
                    },
                )

        reg_version_raw = getattr(model_info, "registered_model_version", None)
        if reg_version_raw is not None:
            version_str = str(reg_version_raw)
        else:
            versions = tracker.client.search_model_versions(f"name='{clean_name}'")
            matching = [mv for mv in versions if str(getattr(mv, "run_id", "")) == run_id]
            if not matching:
                raise RuntimeError(
                    f"Registered model version for {clean_name!r} and run_id={run_id!r} "
                    "was not found after mlflow.pyfunc.log_model()."
                )
            matching.sort(key=lambda mv: int(mv.version), reverse=True)
            version_str = str(matching[0].version)

        initial_tags = {
            **{str(k): str(v) for k, v in version_tags.items()},
            "promotion.status": "challenger_pending",
        }
        _set_model_version_tags_checked(
            tracker.client,
            model_name=clean_name,
            version=version_str,
            tags=initial_tags,
        )
        tracker.client.set_registered_model_alias(
            name=clean_name,
            alias=clean_challenger,
            version=version_str,
        )
        version_info = get_version_info_by_alias(tracker, clean_name, alias=clean_challenger)
        if version_info is None or version_info.version != version_str:
            raise RuntimeError(
                f"Failed to verify alias '@{clean_challenger}' -> version {version_str} "
                f"on registered model {clean_name!r}."
            )

    return CandidateRegistrationResult(
        version_info=version_info,
        challenger_alias=clean_challenger,
        experiment_id=experiment_id,
        experiment_name=experiment_name,
        run_id=run_id,
        tracking_uri=tracker.backend.tracking_uri,
    )


def promote_challenger_to_champion(
    *,
    tracker: Mlflow3SqliteTracker,
    model_name: str,
    candidate_version: str,
    gate_report: PromotionGateReport,
    champion_alias: str = CHAMPION_ALIAS,
) -> PromotionDecisionResult:
    """Reassign ``@champion`` to ``candidate_version`` iff all automated gates passed.

    If any check failed, ``@champion`` is left untouched (preserving any
    existing champion) and ``candidate_version`` is tagged ``rejected``.
    """
    clean_name = _validate_model_name(model_name)
    clean_champion = _validate_alias_name(champion_alias)
    candidate_str = str(candidate_version)

    # Verify candidate exists before mutating tags or aliases.
    _ = get_version_info(tracker, clean_name, version=candidate_str)

    existing_champion = get_version_info_by_alias(tracker, clean_name, alias=clean_champion)
    previous_champion_version = existing_champion.version if existing_champion is not None else None

    check_summary = ",".join(
        f"{c.name}:{'pass' if c.passed else 'fail'}" for c in gate_report.checks
    )
    now_utc = datetime.now(UTC).isoformat()

    if not gate_report.passed:
        _set_model_version_tags_checked(
            tracker.client,
            model_name=clean_name,
            version=candidate_str,
            tags={
                "promotion.checks_summary": check_summary,
                "promotion.evaluated_at_utc": now_utc,
                "promotion.failed_checks": ",".join(gate_report.failed_check_names) or "none",
                "promotion.gate_passed": "false",
                "promotion.status": "rejected",
            },
        )
        updated_info = get_version_info(tracker, clean_name, version=candidate_str)
        return PromotionDecisionResult(
            model_name=clean_name,
            candidate_version=candidate_str,
            promoted=False,
            previous_champion_version=previous_champion_version,
            active_champion_version=previous_champion_version,
            gate_report=gate_report,
            version_info=updated_info,
        )

    promo_tags: dict[str, str] = {
        "promotion.checks_summary": check_summary,
        "promotion.evaluated_at_utc": now_utc,
        "promotion.failed_checks": "none",
        "promotion.gate_passed": "true",
        "promotion.promoted_at_utc": now_utc,
        "promotion.status": "promoted",
    }
    if previous_champion_version is not None and previous_champion_version != candidate_str:
        promo_tags["promotion.previous_champion_version"] = previous_champion_version

    _set_model_version_tags_checked(
        tracker.client,
        model_name=clean_name,
        version=candidate_str,
        tags=promo_tags,
    )
    tracker.client.set_registered_model_alias(
        name=clean_name,
        alias=clean_champion,
        version=candidate_str,
    )
    promoted_info = get_version_info_by_alias(tracker, clean_name, alias=clean_champion)
    if promoted_info is None or promoted_info.version != candidate_str:
        raise RuntimeError(
            f"Failed to verify alias '@{clean_champion}' -> version {candidate_str} "
            f"on registered model {clean_name!r}."
        )

    return PromotionDecisionResult(
        model_name=clean_name,
        candidate_version=candidate_str,
        promoted=True,
        previous_champion_version=previous_champion_version,
        active_champion_version=candidate_str,
        gate_report=gate_report,
        version_info=promoted_info,
    )


def rollback_champion(
    *,
    tracker: Mlflow3SqliteTracker,
    model_name: str,
    target_version: str | None = None,
    reason: str = "rollback_to_previous_champion",
    champion_alias: str = CHAMPION_ALIAS,
) -> RollbackResult:
    """Reassign ``@champion`` to the previous version via MLflow 3 aliases (never stages).

    When ``target_version`` is omitted, resolves ``promotion.previous_champion_version``
    from the currently active ``@champion`` model version tags. Verifies the target
    version loads atomically before reassigning ``@champion``.
    """
    clean_name = _validate_model_name(model_name)
    clean_champion = _validate_alias_name(champion_alias)
    clean_reason = reason.strip() or "rollback_to_previous_champion"

    current_champion = get_version_info_by_alias(tracker, clean_name, alias=clean_champion)
    if current_champion is None:
        raise LookupError(
            f"Cannot roll back: registered model {clean_name!r} has no active '@{clean_champion}'."
        )

    resolved_target = (
        str(target_version).strip()
        if target_version is not None
        else current_champion.tags.get("promotion.previous_champion_version", "").strip()
    )
    if not resolved_target:
        raise ValueError(
            f"Cannot roll back {clean_name!r} version {current_champion.version}: "
            "no target_version was provided and tag 'promotion.previous_champion_version' "
            "is not set on the active champion."
        )
    if resolved_target == current_champion.version:
        raise ValueError(
            f"Rollback target version ({resolved_target}) equals current '@{clean_champion}' "
            f"version ({current_champion.version})."
        )

    # Verify target version exists and loads atomically BEFORE moving the alias.
    verified_target = load_atomic_bundle_by_version(tracker, clean_name, version=resolved_target)

    now_utc = datetime.now(UTC).isoformat()
    tracker.client.set_registered_model_alias(
        name=clean_name,
        alias=clean_champion,
        version=resolved_target,
    )
    _set_model_version_tags_checked(
        tracker.client,
        model_name=clean_name,
        version=resolved_target,
        tags={
            "promotion.rollback_at_utc": now_utc,
            "promotion.rollback_from_version": current_champion.version,
            "promotion.rollback_reason": clean_reason[:_MAX_MODEL_VERSION_TAG_LEN],
            "promotion.status": "rolled_back_active",
        },
    )
    _set_model_version_tags_checked(
        tracker.client,
        model_name=clean_name,
        version=current_champion.version,
        tags={
            "promotion.rolled_back_at_utc": now_utc,
            "promotion.rolled_back_to_version": resolved_target,
            "promotion.status": "rolled_back",
        },
    )

    reloaded = load_atomic_bundle_by_alias(tracker, clean_name, alias=clean_champion)
    if reloaded.version_info.version != resolved_target:
        raise RuntimeError(
            f"Rollback verification failed: '@{clean_champion}' resolved to "
            f"{reloaded.version_info.version}, expected {resolved_target}."
        )

    return RollbackResult(
        model_name=clean_name,
        previous_active_version=current_champion.version,
        rolled_back_to_version=resolved_target,
        reason=clean_reason,
        timestamp_utc=now_utc,
        verified_feature_registry_version=(
            verified_target.bundle.metadata.feature_registry_version
        ),
        verified_calibrator_method=verified_target.bundle.metadata.calibrator_method,
        version_info=reloaded.version_info,
    )
