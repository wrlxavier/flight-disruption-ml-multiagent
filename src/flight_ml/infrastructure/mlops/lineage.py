"""Deterministic data-manifest, feature-list, feature-matrix, and Git lineage builders.

Produces both short fixed-length SHA-256 tags (safe under MLflow backend tag
length limits) and complete zero-truncation JSON artifacts recording 100% of
file hashes from ``data/manifest.json`` (including ``holiday_calendar``
metadata) and the exact ordered feature list from ``FEATURE_REGISTRY_V1``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    FORBIDDEN_OBSERVATION_HELPER_COLUMNS,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    FeatureRegistry,
    FeatureStep,
    InvalidFeatureParameterError,
    PostCutoffFeatureError,
    SplitLeakageError,
)
from flight_ml.infrastructure.data.manifest import (
    SOURCE_ANAC_VRA,
    SOURCE_IEM_ASOS_METAR,
    SOURCE_OURAIRPORTS,
    compute_sha256,
    read_manifest,
)


def _aggregate_pair_sha256(pairs: Sequence[tuple[str, str]]) -> str:
    """Compute a deterministic SHA-256 over sorted ``(relative_path, sha256)`` pairs."""
    hasher = hashlib.sha256()
    for rel_path, digest in sorted(pairs):
        hasher.update(f"{rel_path}:{digest}\n".encode())
    return hasher.hexdigest()


@dataclass(frozen=True)
class DataManifestLineage:
    """Complete lineage extracted from ``data/manifest.json``."""

    manifest_path: str
    manifest_sha256: str
    schema_version: int
    files_count: int
    vra_files_count: int
    metar_files_count: int
    ourairports_files_count: int
    vra_aggregate_sha256: str
    metar_aggregate_sha256: str
    ourairports_sha256: str
    holiday_calendar: dict[str, str]
    files: tuple[dict[str, Any], ...]

    @property
    def holiday_calendar_label(self) -> str:
        """Compact ``<package>==<version>`` identifier for MLflow tags."""
        pkg = self.holiday_calendar.get("package", "unknown")
        ver = self.holiday_calendar.get("version", "unknown")
        return f"{pkg}=={ver}"

    def to_tags(self) -> dict[str, str]:
        """Return searchable, fixed-length MLflow run tags (zero truncation)."""
        return {
            "lineage.data_manifest_files_count": str(self.files_count),
            "lineage.data_manifest_metar_files_count": str(self.metar_files_count),
            "lineage.data_manifest_metar_sha256": self.metar_aggregate_sha256,
            "lineage.data_manifest_ourairports_sha256": self.ourairports_sha256,
            "lineage.data_manifest_sha256": self.manifest_sha256,
            "lineage.data_manifest_vra_files_count": str(self.vra_files_count),
            "lineage.data_manifest_vra_sha256": self.vra_aggregate_sha256,
            "lineage.holiday_calendar_version": self.holiday_calendar_label,
        }

    def to_artifact_dict(self) -> dict[str, Any]:
        """Return zero-truncation JSON payload for ``lineage/data_manifest_hashes.json``."""
        return {
            "aggregate_hashes": {
                "anac_vra_sha256": self.vra_aggregate_sha256,
                "iem_asos_metar_sha256": self.metar_aggregate_sha256,
                "ourairports_sha256": self.ourairports_sha256,
            },
            "counts": {
                "anac_vra": self.vra_files_count,
                "iem_asos_metar": self.metar_files_count,
                "ourairports": self.ourairports_files_count,
                "total_files": self.files_count,
            },
            "files": list(self.files),
            "holiday_calendar": dict(sorted(self.holiday_calendar.items())),
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "schema_version": self.schema_version,
        }


def load_data_manifest_lineage(manifest_path: Path) -> DataManifestLineage:
    """Read ``data/manifest.json`` fail-fast and build tag + artifact lineage."""
    resolved = manifest_path.resolve()
    manifest = read_manifest(resolved)
    manifest_digest = compute_sha256(resolved)

    vra_pairs: list[tuple[str, str]] = []
    metar_pairs: list[tuple[str, str]] = []
    ourairports_pairs: list[tuple[str, str]] = []
    file_records: list[dict[str, Any]] = []

    for entry in sorted(manifest.files, key=lambda item: item.relative_path):
        pair = (entry.relative_path, entry.sha256)
        if entry.source == SOURCE_ANAC_VRA:
            vra_pairs.append(pair)
        elif entry.source == SOURCE_IEM_ASOS_METAR:
            metar_pairs.append(pair)
        elif entry.source == SOURCE_OURAIRPORTS:
            ourairports_pairs.append(pair)

        file_records.append(
            {
                "relative_path": entry.relative_path,
                "retrieved_at": entry.retrieved_at,
                "sha256": entry.sha256,
                "size_bytes": entry.size_bytes,
                "source": entry.source,
            }
        )

    ourairports_digest = (
        ourairports_pairs[0][1]
        if len(ourairports_pairs) == 1
        else _aggregate_pair_sha256(ourairports_pairs)
    )

    return DataManifestLineage(
        manifest_path=manifest_path.as_posix(),
        manifest_sha256=manifest_digest,
        schema_version=manifest.schema_version,
        files_count=len(file_records),
        vra_files_count=len(vra_pairs),
        metar_files_count=len(metar_pairs),
        ourairports_files_count=len(ourairports_pairs),
        vra_aggregate_sha256=_aggregate_pair_sha256(vra_pairs),
        metar_aggregate_sha256=_aggregate_pair_sha256(metar_pairs),
        ourairports_sha256=ourairports_digest,
        holiday_calendar=manifest.holiday_calendar.to_dict(),
        files=tuple(file_records),
    )


@dataclass(frozen=True)
class FeatureListLineage:
    """Versioned, validated feature list lineage for MLflow params, tags, and artifacts."""

    registry_version: str
    registry_schema_hash: str
    feature_step: str
    feature_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    feature_list_sha256: str
    feature_specs: tuple[dict[str, Any], ...]

    def to_params(self) -> dict[str, str]:
        """Return compact MLflow run parameters describing the feature set."""
        return {
            "categorical_feature_count": str(len(self.categorical_columns)),
            "feature_count": str(len(self.feature_columns)),
            "feature_list_sha256": self.feature_list_sha256,
            "feature_registry_schema_hash": self.registry_schema_hash,
            "feature_registry_version": self.registry_version,
            "feature_step": self.feature_step,
            "numeric_feature_count": str(len(self.numeric_columns)),
        }

    def to_tags(self) -> dict[str, str]:
        """Return searchable MLflow run tags for feature-registry traceability."""
        return {
            "lineage.feature_list_sha256": self.feature_list_sha256,
            "lineage.feature_registry_schema_hash": self.registry_schema_hash,
            "lineage.feature_registry_version": self.registry_version,
            "lineage.feature_step": self.feature_step,
        }

    def to_artifact_dict(self) -> dict[str, Any]:
        """Return complete zero-truncation JSON payload for ``lineage/feature_list.json``."""
        return {
            "categorical_columns": list(self.categorical_columns),
            "categorical_feature_count": len(self.categorical_columns),
            "feature_columns": list(self.feature_columns),
            "feature_count": len(self.feature_columns),
            "feature_list_sha256": self.feature_list_sha256,
            "feature_specs": list(self.feature_specs),
            "feature_step": self.feature_step,
            "numeric_columns": list(self.numeric_columns),
            "numeric_feature_count": len(self.numeric_columns),
            "registry_schema_hash": self.registry_schema_hash,
            "registry_version": self.registry_version,
        }


def build_feature_list_lineage(
    feature_columns: Sequence[str],
    *,
    step: FeatureStep,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
) -> FeatureListLineage:
    """Validate ``feature_columns`` against ``registry`` and compute lineage metadata."""
    col_tuple = tuple(feature_columns)
    if not col_tuple:
        raise InvalidFeatureParameterError("feature_columns must contain at least one feature.")

    forbidden = tuple(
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
    if forbidden:
        raise PostCutoffFeatureError(forbidden)

    if FLIGHT_KEY_COLUMN in col_tuple:
        raise InvalidFeatureParameterError(
            f"Join key {FLIGHT_KEY_COLUMN!r} must not appear in model feature_columns."
        )

    seen: set[str] = set()
    allowed_for_step = set(registry.columns_for_step(step))
    categoricals: list[str] = []
    numerics: list[str] = []
    specs_dicts: list[dict[str, Any]] = []

    for col in col_tuple:
        if col in seen:
            raise InvalidFeatureParameterError(f"Duplicate column in feature_columns: {col!r}.")
        seen.add(col)
        if col not in allowed_for_step:
            raise InvalidFeatureParameterError(
                f"Feature {col!r} is not registered for step {step.value!r} "
                f"in registry {registry.version}."
            )
        spec = registry.get(col)
        if spec.is_categorical:
            categoricals.append(col)
        else:
            numerics.append(col)
        specs_dicts.append(spec.to_dict())

    canonical = json.dumps(list(col_tuple), separators=(",", ":")).encode("utf-8")
    list_digest = hashlib.sha256(canonical).hexdigest()

    return FeatureListLineage(
        registry_version=registry.version,
        registry_schema_hash=registry.schema_hash,
        feature_step=step.value,
        feature_columns=col_tuple,
        categorical_columns=tuple(categoricals),
        numeric_columns=tuple(numerics),
        feature_list_sha256=list_digest,
        feature_specs=tuple(specs_dicts),
    )


@dataclass(frozen=True)
class FeatureMatrixManifestLineage:
    """Verified metadata extracted from ``data/processed/feature_matrix_manifest.json``."""

    manifest_path: str
    manifest_sha256: str
    data_manifest_sha256: str | None
    feature_registry_version: str
    feature_registry_schema_hash: str
    holdout_rows_accessed: int
    train_content_sha256: str
    bridge_content_sha256: str
    val_2025_content_sha256: str
    targets_content_sha256: str

    def to_tags(self) -> dict[str, str]:
        """Return compact MLflow run tags linking the run to materialized feature matrices."""
        return {
            "lineage.feature_matrix_manifest_sha256": self.manifest_sha256,
            "lineage.matrix_bridge_sha256": self.bridge_content_sha256,
            "lineage.matrix_targets_sha256": self.targets_content_sha256,
            "lineage.matrix_train_sha256": self.train_content_sha256,
            "lineage.matrix_val_2025_sha256": self.val_2025_content_sha256,
        }


def verify_feature_matrix_manifest(
    manifest_json_path: Path,
    *,
    expected_data_manifest_sha256: str | None = None,
    expected_registry_version: str = FEATURE_REGISTRY_V1.version,
    expected_registry_schema_hash: str = FEATURE_REGISTRY_V1.schema_hash,
) -> FeatureMatrixManifestLineage:
    """Verify ``feature_matrix_manifest.json`` for zero holdout access and non-staleness.

    Raises:
        FileNotFoundError: If ``manifest_json_path`` does not exist.
        SplitLeakageError: If the manifest reports non-zero holdout access,
            arrival leaks, or forbidden columns in materialized matrices.
        ValueError: If the feature matrix manifest is stale relative to
            ``FEATURE_REGISTRY_V1`` or ``data/manifest.json``.
    """
    if not manifest_json_path.is_file():
        raise FileNotFoundError(f"Feature matrix manifest not found: {manifest_json_path}")

    payload = json.loads(manifest_json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Feature matrix manifest must be a JSON object: {manifest_json_path}")

    holdout_accessed = int(payload.get("holdout_rows_accessed", -1))
    if holdout_accessed != 0:
        raise SplitLeakageError(
            f"Feature matrix manifest {manifest_json_path} reports "
            f"holdout_rows_accessed={holdout_accessed} (expected strictly 0)."
        )

    arrival_leaks = int(payload.get("initial_train_arrival_leaks", -1))
    if arrival_leaks != 0:
        raise SplitLeakageError(
            f"Feature matrix manifest {manifest_json_path} reports "
            f"initial_train_arrival_leaks={arrival_leaks} (expected strictly 0)."
        )

    forbidden_cols = int(payload.get("forbidden_columns_in_feature_matrices", -1))
    if forbidden_cols != 0:
        raise SplitLeakageError(
            f"Feature matrix manifest {manifest_json_path} reports "
            f"forbidden_columns_in_feature_matrices={forbidden_cols} (expected strictly 0)."
        )

    actual_reg_ver = str(payload.get("feature_registry_version", ""))
    actual_reg_hash = str(payload.get("feature_registry_schema_hash", ""))
    if (
        actual_reg_ver != expected_registry_version
        or actual_reg_hash != expected_registry_schema_hash
    ):
        raise ValueError(
            f"Stale feature matrices in {manifest_json_path}: manifest has "
            f"registry={actual_reg_ver!r} ({actual_reg_hash[:16]}...), expected "
            f"{expected_registry_version!r} ({expected_registry_schema_hash[:16]}...). "
            "Re-run `make features`."
        )

    recorded_data_digest = payload.get("data_manifest_sha256")
    recorded_data_str = str(recorded_data_digest) if recorded_data_digest is not None else None
    if expected_data_manifest_sha256 is not None:
        if recorded_data_str is None:
            raise ValueError(
                f"Feature matrix manifest {manifest_json_path} is missing "
                "'data_manifest_sha256' and cannot be verified against data/manifest.json. "
                "Re-run `make features`."
            )
        if recorded_data_str != expected_data_manifest_sha256:
            raise ValueError(
                f"Stale feature matrices in {manifest_json_path}: recorded "
                f"data_manifest_sha256={recorded_data_str} != current "
                f"data/manifest.json sha256={expected_data_manifest_sha256}. "
                "Re-run `make features`."
            )

    def _extract_content_sha(section_key: str) -> str:
        section = payload.get(section_key)
        if not isinstance(section, dict) or not isinstance(section.get("content_sha256"), str):
            raise ValueError(
                f"Feature matrix manifest {manifest_json_path} missing "
                f"'{section_key}.content_sha256'."
            )
        return str(section["content_sha256"])

    return FeatureMatrixManifestLineage(
        manifest_path=manifest_json_path.as_posix(),
        manifest_sha256=compute_sha256(manifest_json_path),
        data_manifest_sha256=recorded_data_str,
        feature_registry_version=actual_reg_ver,
        feature_registry_schema_hash=actual_reg_hash,
        holdout_rows_accessed=holdout_accessed,
        train_content_sha256=_extract_content_sha("train_matrix"),
        bridge_content_sha256=_extract_content_sha("bridge_matrix"),
        val_2025_content_sha256=_extract_content_sha("val_2025_matrix"),
        targets_content_sha256=_extract_content_sha("targets_table"),
    )


@dataclass(frozen=True)
class GitLineage:
    """Best-effort Git commit metadata that degrades safely outside a Git repo."""

    commit: str
    dirty: str

    def to_tags(self) -> dict[str, str]:
        """Return compact Git lineage tags for MLflow runs."""
        return {
            "lineage.git_commit": self.commit,
            "lineage.git_dirty": self.dirty,
        }


def resolve_git_lineage(repo_root: Path) -> GitLineage:
    """Resolve current HEAD commit and working-tree dirtiness, degrading safely to ``'unknown'``."""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        commit = rev.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return GitLineage(commit="unknown", dirty="unknown")

    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        dirty = "true" if status.stdout.strip() else "false"
    except (OSError, subprocess.SubprocessError):
        dirty = "unknown"

    return GitLineage(commit=commit, dirty=dirty)
