"""MLflow 3 local SQLite tracking adapter and decoupled rolling-origin run logger.

Key invariants enforced by this module:
- **MLflow 3 only:** verifies installed ``mlflow`` major version is ``3`` and
  never uses deprecated MLflow 2 APIs (``transition_model_version_stage``,
  ``run_uuid``).
- **Local SQLite backend (no DVC):** resolves relative and absolute
  ``sqlite://`` URIs cleanly, rejects ``:memory:``, creates missing parent
  directories, formats explicit local ``artifact_location`` URIs via
  ``Path.resolve().as_uri()``, and passes both ``tracking_uri`` and
  ``registry_uri`` explicitly to ``MlflowClient`` to prevent shell environment
  variable leakage.
- **Offline & telemetry safety:** sets ``MLFLOW_DISABLE_TELEMETRY="true"``,
  ``DO_NOT_TRACK="true"``, and ``MLFLOW_DISABLE_AGENT_HINT="1"`` **before**
  lazy-importing ``mlflow`` inside runtime methods so offline pytest runs
  (with sockets blocked) and non-MLflow CLI commands remain clean and fast.
- **Decoupled logging contract:** :func:`log_rolling_origin_run` logs any
  evaluated 12-fold rolling-origin run (LightGBM Steps 1-3 or non-ML Step 0
  baselines in ``M1-09``) with parameters, per-fold metrics (``step=1..12``),
  pooled & fold-dispersion metrics, raw calibration curves (quantile &
  uniform, pooled & per-fold), verbatim feature list, and zero-truncation
  ``data/manifest.json`` hashes.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from common.settings import parse_dotenv_file
from flight_ml.infrastructure.evaluation.metrics import (
    COMPANION_BSS_REFERENCE,
    COMPANION_ECE_STRATEGY,
    PRIMARY_BSS_REFERENCE,
    PRIMARY_ECE_STRATEGY,
    EvaluationMetricBundle,
)
from flight_ml.infrastructure.mlops.lineage import (
    DataManifestLineage,
    FeatureListLineage,
    FeatureMatrixManifestLineage,
    GitLineage,
)

DEFAULT_SQLITE_TRACKING_URI: str = "sqlite:///mlflow.db"
DEFAULT_REGISTERED_MODEL_NAME: str = "flight-disruption-t2h"

_MLFLOW_URI_CONTEXT_LOCK = threading.RLock()

# Conservative MLflow batch limits (REST/SQLite safe) & max tag/param value cap
# enforcing zero silent truncation when MLFLOW_TRUNCATE_LONG_VALUES=false.
_MAX_PARAMS_PER_BATCH: int = 100
_MAX_TAGS_PER_BATCH: int = 100
_MAX_METRICS_PER_BATCH: int = 1000
_MAX_SAFE_SCALAR_VALUE_LEN: int = 250

_FOLD_DISPERSION_METRIC_KEYS: tuple[tuple[str, str], ...] = (
    ("roc_auc", "roc_auc"),
    ("pr_auc", "pr_auc"),
    ("log_loss", "log_loss"),
    ("brier", "brier"),
    ("bss_causal_prior", "bss_causal_prior"),
    ("bss_realized", "bss_realized"),
    ("ece_quantile_10", "ece_quantile_10"),
    ("ece_uniform_10", "ece_uniform_10"),
    ("precision_at_5pct_pooled", "precision_at_5pct_pooled"),
    ("precision_at_5pct_daily_mean", "precision_at_5pct_daily_mean"),
    ("precision_at_5pct_daily_weighted", "precision_at_5pct_daily_weighted"),
)


def _configure_offline_mlflow_env() -> None:
    """Disable MLflow 3 telemetry and agent hints before importing ``mlflow``."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("DO_NOT_TRACK", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _import_mlflow_v3() -> tuple[Any, Any, Any, Any, Any]:
    """Lazy-import MLflow 3 primitives after configuring offline env vars."""
    _configure_offline_mlflow_env()
    import mlflow
    from mlflow.entities import Metric, Param, RunTag
    from mlflow.tracking import MlflowClient

    version_str = str(getattr(mlflow, "__version__", ""))
    major_token = version_str.split(".", 1)[0]
    if not major_token.isdigit() or int(major_token) != 3:
        raise RuntimeError(f"Expected MLflow 3.x; found installed version {version_str!r}.")
    return mlflow, MlflowClient, Metric, Param, RunTag


def resolve_default_tracking_uri(
    *,
    repo_root: Path | None = None,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve ``MLFLOW_TRACKING_URI`` consistently with ``src/common/settings.py``.

    Precedence: explicit ``environ`` (defaults to ``os.environ``) > ``env_file``
    (defaults to ``<repo_root>/.env`` if present) > ``DEFAULT_SQLITE_TRACKING_URI``.
    """
    source_env = os.environ if environ is None else environ
    env_val = source_env.get("MLFLOW_TRACKING_URI", "").strip()
    if env_val:
        return env_val

    candidate_env_file = env_file
    if candidate_env_file is None and repo_root is not None:
        candidate_env_file = repo_root / ".env"

    if candidate_env_file is not None and candidate_env_file.is_file():
        parsed = parse_dotenv_file(candidate_env_file)
        file_val = parsed.get("MLFLOW_TRACKING_URI", "").strip()
        if file_val:
            return file_val

    return DEFAULT_SQLITE_TRACKING_URI


def resolve_default_model_name(
    *,
    repo_root: Path | None = None,
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Resolve ``MLFLOW_MODEL_NAME`` consistently with ``src/common/settings.py``.

    Precedence: explicit ``environ`` (defaults to ``os.environ``) > ``env_file``
    (defaults to ``<repo_root>/.env`` if present) > ``DEFAULT_REGISTERED_MODEL_NAME``.
    """
    source_env = os.environ if environ is None else environ
    env_val = source_env.get("MLFLOW_MODEL_NAME", "").strip()
    if env_val:
        return env_val

    candidate_env_file = env_file
    if candidate_env_file is None and repo_root is not None:
        candidate_env_file = repo_root / ".env"

    if candidate_env_file is not None and candidate_env_file.is_file():
        parsed = parse_dotenv_file(candidate_env_file)
        file_val = parsed.get("MLFLOW_MODEL_NAME", "").strip()
        if file_val:
            return file_val

    return DEFAULT_REGISTERED_MODEL_NAME


@dataclass(frozen=True)
class ResolvedMlflowBackend:
    """Normalized local SQLite MLflow tracking & artifact store locations."""

    tracking_uri: str
    registry_uri: str
    sqlite_path: Path
    artifact_root: Path
    artifact_location_uri: str


def resolve_sqlite_backend(
    tracking_uri: str,
    *,
    base_dir: Path | None = None,
    artifact_root: Path | None = None,
    require_sqlite: bool = True,
) -> ResolvedMlflowBackend:
    """Validate and normalize a local SQLite MLflow URI (relative or absolute).

    Supports:
    - Relative SQLite URIs: ``sqlite:///mlflow.db``, ``sqlite:///sub/mlflow.db``
      (resolved against ``base_dir`` or ``Path.cwd()``).
    - Absolute SQLite URIs: ``sqlite:////abs/path/mlflow.db``.

    Explicitly rejects non-SQLite schemes (when ``require_sqlite=True``) and
    in-memory SQLite URIs (``:memory:``).
    """
    cleaned = tracking_uri.strip()
    if not cleaned:
        raise ValueError("MLflow tracking_uri must be a non-empty string.")

    parsed = urlparse(cleaned)
    if require_sqlite and parsed.scheme != "sqlite":
        raise ValueError(
            "Local MLOps requires a SQLite MLflow backend (sqlite:///...); "
            f"got tracking_uri={tracking_uri!r} (scheme={parsed.scheme!r})."
        )

    lowered = cleaned.lower()
    if ":memory:" in lowered or "mode=memory" in lowered:
        raise ValueError(
            f"In-memory SQLite MLflow tracking URI is not permitted: {tracking_uri!r}."
        )
    if parsed.netloc:
        raise ValueError(
            f"SQLite MLflow URI must use sqlite:///relative.db or sqlite:////abs/path.db "
            f"(empty netloc); got {tracking_uri!r}."
        )

    raw_path = parsed.path
    if not raw_path or raw_path == "/":
        raise ValueError(
            f"SQLite MLflow tracking URI is missing a database path: {tracking_uri!r}."
        )

    # SQLAlchemy/MLflow convention:
    # - sqlite:///rel/path.db   -> parsed.path == "/rel/path.db" (single leading slash -> relative)
    # - sqlite:////abs/path.db  -> parsed.path == "//abs/path.db" (double leading slash -> absolute)
    if raw_path.startswith("//"):
        db_path = Path(raw_path[1:]).resolve()
    else:
        rel_str = raw_path[1:] if raw_path.startswith("/") else raw_path
        anchor = (base_dir if base_dir is not None else Path.cwd()).resolve()
        db_path = (anchor / rel_str).resolve()

    db_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_uri = f"sqlite:///{db_path.as_posix()}"

    resolved_artifacts = (
        artifact_root.resolve()
        if artifact_root is not None
        else (db_path.parent / "mlartifacts").resolve()
    )
    resolved_artifacts.mkdir(parents=True, exist_ok=True)

    return ResolvedMlflowBackend(
        tracking_uri=normalized_uri,
        registry_uri=normalized_uri,
        sqlite_path=db_path,
        artifact_root=resolved_artifacts,
        artifact_location_uri=resolved_artifacts.as_uri(),
    )


class Mlflow3SqliteTracker:
    """Isolated MLflow 3 SQLite tracking client with safe run lifecycle management."""

    def __init__(
        self,
        tracking_uri: str = DEFAULT_SQLITE_TRACKING_URI,
        *,
        base_dir: Path | None = None,
        artifact_root: Path | None = None,
    ) -> None:
        self.backend = resolve_sqlite_backend(
            tracking_uri,
            base_dir=base_dir,
            artifact_root=artifact_root,
            require_sqlite=True,
        )
        mlflow_mod, client_cls, metric_cls, param_cls, tag_cls = _import_mlflow_v3()
        self._mlflow_mod = mlflow_mod
        self.mlflow_version: str = str(mlflow_mod.__version__)
        self._metric_cls = metric_cls
        self._param_cls = param_cls
        self._tag_cls = tag_cls
        # Pass both tracking_uri and registry_uri explicitly to isolate from shell env vars.
        self.client: Any = client_cls(
            tracking_uri=self.backend.tracking_uri,
            registry_uri=self.backend.registry_uri,
        )

    @contextmanager
    def scoped_mlflow_uris(self) -> Iterator[Any]:
        """Temporarily bind module-level MLflow tracking & registry URIs to this SQLite store.

        Ensures ``mlflow.pyfunc.log_model`` and ``mlflow.pyfunc.load_model`` never
        leak or inherit ambient shell URIs across tests or concurrent callers.
        """
        with _MLFLOW_URI_CONTEXT_LOCK:
            prev_tracking = self._mlflow_mod.get_tracking_uri()
            prev_registry = self._mlflow_mod.get_registry_uri()
            self._mlflow_mod.set_tracking_uri(self.backend.tracking_uri)
            self._mlflow_mod.set_registry_uri(self.backend.registry_uri)
            try:
                yield self._mlflow_mod
            finally:
                self._mlflow_mod.set_tracking_uri(prev_tracking)
                self._mlflow_mod.set_registry_uri(prev_registry)

    def ensure_experiment(
        self,
        experiment_name: str,
        *,
        tags: Mapping[str, str] | None = None,
    ) -> str:
        """Return an existing active experiment ID or create one with explicit artifact URI."""
        cleaned_name = experiment_name.strip()
        if not cleaned_name:
            raise ValueError("experiment_name must be a non-empty string.")

        existing = self.client.get_experiment_by_name(cleaned_name)
        if existing is not None:
            lifecycle = str(getattr(existing, "lifecycle_stage", ""))
            if lifecycle != "active":
                raise RuntimeError(
                    f"MLflow experiment {cleaned_name!r} exists in non-active stage "
                    f"{lifecycle!r}; restore or choose a different experiment name."
                )
            return str(existing.experiment_id)

        exp_id = self.client.create_experiment(
            name=cleaned_name,
            artifact_location=self.backend.artifact_location_uri,
            tags=dict(tags) if tags is not None else None,
        )
        return str(exp_id)

    @contextmanager
    def start_run(
        self,
        experiment_name: str,
        *,
        run_name: str | None = None,
        tags: Mapping[str, str] | None = None,
        experiment_tags: Mapping[str, str] | None = None,
    ) -> Iterator[tuple[str, str]]:
        """Manage an MLflow run lifecycle guaranteeing ``FINISHED`` or ``FAILED`` termination."""
        experiment_id = self.ensure_experiment(experiment_name, tags=experiment_tags)
        run = self.client.create_run(
            experiment_id=experiment_id,
            run_name=run_name,
            tags=dict(tags) if tags is not None else None,
        )
        run_id = str(run.info.run_id)
        try:
            yield experiment_id, run_id
        except BaseException:
            self.client.set_terminated(run_id, status="FAILED")
            raise
        else:
            self.client.set_terminated(run_id, status="FINISHED")

    def log_params(self, run_id: str, params: Mapping[str, Any]) -> None:
        """Log run parameters in safe batches, asserting zero over-length truncation."""
        items: list[Any] = []
        for key in sorted(params.keys()):
            val_str = str(params[key])
            if len(key) > _MAX_SAFE_SCALAR_VALUE_LEN:
                raise ValueError(f"MLflow param key exceeds 250 chars: {key!r}")
            if len(val_str) > _MAX_SAFE_SCALAR_VALUE_LEN:
                raise ValueError(
                    f"MLflow param {key!r} value length ({len(val_str)}) exceeds safe "
                    f"{_MAX_SAFE_SCALAR_VALUE_LEN}-char limit; log large payloads as artifacts."
                )
            items.append(self._param_cls(key=key, value=val_str))

        for start in range(0, len(items), _MAX_PARAMS_PER_BATCH):
            self.client.log_batch(
                run_id=run_id, params=items[start : start + _MAX_PARAMS_PER_BATCH]
            )

    def log_tags(self, run_id: str, tags: Mapping[str, str]) -> None:
        """Log run tags in safe batches, asserting zero over-length truncation."""
        items: list[Any] = []
        for key in sorted(tags.keys()):
            val_str = str(tags[key])
            if len(key) > _MAX_SAFE_SCALAR_VALUE_LEN:
                raise ValueError(f"MLflow tag key exceeds 250 chars: {key!r}")
            if len(val_str) > _MAX_SAFE_SCALAR_VALUE_LEN:
                raise ValueError(
                    f"MLflow tag {key!r} value length ({len(val_str)}) exceeds safe "
                    f"{_MAX_SAFE_SCALAR_VALUE_LEN}-char limit; log large payloads as artifacts."
                )
            items.append(self._tag_cls(key=key, value=val_str))

        for start in range(0, len(items), _MAX_TAGS_PER_BATCH):
            self.client.log_batch(run_id=run_id, tags=items[start : start + _MAX_TAGS_PER_BATCH])

    def log_metrics(
        self,
        run_id: str,
        metrics: Mapping[str, float],
        *,
        step: int = 0,
        timestamp_ms: int | None = None,
    ) -> None:
        """Log finite scalar metrics in safe batches at ``step``."""
        import time

        ts = int(time.time() * 1000) if timestamp_ms is None else int(timestamp_ms)
        items: list[Any] = []
        for key in sorted(metrics.keys()):
            raw_val = float(metrics[key])
            if not np.isfinite(raw_val):
                raise ValueError(
                    f"MLflow metric {key!r} at step={step} is non-finite: {raw_val!r}."
                )
            items.append(self._metric_cls(key=key, value=raw_val, timestamp=ts, step=step))

        for start in range(0, len(items), _MAX_METRICS_PER_BATCH):
            self.client.log_batch(
                run_id=run_id,
                metrics=items[start : start + _MAX_METRICS_PER_BATCH],
            )

    def log_json_artifact(
        self,
        run_id: str,
        payload: dict[str, Any],
        artifact_file: str,
    ) -> None:
        """Persist a JSON artifact via ``MlflowClient.log_dict``."""
        self.client.log_dict(run_id, payload, artifact_file)


@dataclass(frozen=True)
class RollingOriginFoldLogRecord:
    """Model-agnostic per-fold evaluation payload accepted by :func:`log_rolling_origin_run`."""

    fold_index: int
    fold_label: str
    train_start_utc: str
    departure_cutoff_utc: str
    arrival_completion_cutoff_utc: str
    val_start_utc: str
    val_end_utc: str
    train_rows: int
    purged_by_departure: int
    purged_by_arrival_tail: int
    train_prevalence: float
    train_seconds: float
    metrics: EvaluationMetricBundle

    def to_flat_metrics(self) -> dict[str, float]:
        """Return flat ``fold/*`` scalar metrics for MLflow step logging."""
        flat = self.metrics.to_flat_metrics(prefix="fold")
        flat.update(
            {
                "fold/purged_by_arrival_tail": float(self.purged_by_arrival_tail),
                "fold/purged_by_departure": float(self.purged_by_departure),
                "fold/train_prevalence": float(self.train_prevalence),
                "fold/train_rows": float(self.train_rows),
                "fold/train_seconds": float(self.train_seconds),
            }
        )
        return flat

    def to_dict(self) -> dict[str, Any]:
        """Serialize fold provenance and scalar metrics to a JSON-compatible dictionary."""
        return {
            "arrival_completion_cutoff_utc": self.arrival_completion_cutoff_utc,
            "departure_cutoff_utc": self.departure_cutoff_utc,
            "fold_index": self.fold_index,
            "fold_label": self.fold_label,
            "metrics": self.metrics.to_dict(include_calibration_curves=False),
            "purged_by_arrival_tail": self.purged_by_arrival_tail,
            "purged_by_departure": self.purged_by_departure,
            "train_prevalence": self.train_prevalence,
            "train_rows": self.train_rows,
            "train_seconds": self.train_seconds,
            "train_start_utc": self.train_start_utc,
            "val_end_utc": self.val_end_utc,
            "val_start_utc": self.val_start_utc,
        }


@dataclass(frozen=True)
class LoggedRunSummary:
    """Identifiers and artifact inventory of a completed MLflow 3 run."""

    experiment_id: str
    experiment_name: str
    run_id: str
    run_name: str
    tracking_uri: str
    artifact_uri: str
    artifact_files: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "artifact_files": list(self.artifact_files),
            "artifact_uri": self.artifact_uri,
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "run_id": self.run_id,
            "run_name": self.run_name,
            "tracking_uri": self.tracking_uri,
        }


def _compute_fold_dispersion_metrics(
    fold_records: Sequence[RollingOriginFoldLogRecord],
) -> dict[str, float]:
    """Compute mean/std/min/max dispersion across rolling-origin folds."""
    if not fold_records:
        return {}
    dispersion: dict[str, float] = {}
    for flat_suffix, out_key in _FOLD_DISPERSION_METRIC_KEYS:
        values = np.array(
            [rec.metrics.to_flat_metrics()[flat_suffix] for rec in fold_records],
            dtype=np.float64,
        )
        dispersion[f"fold_summary/{out_key}_mean"] = float(np.mean(values))
        dispersion[f"fold_summary/{out_key}_std"] = float(np.std(values, ddof=0))
        dispersion[f"fold_summary/{out_key}_min"] = float(np.min(values))
        dispersion[f"fold_summary/{out_key}_max"] = float(np.max(values))
    return dispersion


def log_rolling_origin_run(
    *,
    tracker: Mlflow3SqliteTracker,
    experiment_name: str,
    run_name: str,
    model_family: str,
    target_column: str,
    params: Mapping[str, Any],
    fold_records: Sequence[RollingOriginFoldLogRecord],
    pooled_metrics: EvaluationMetricBundle,
    feature_lineage: FeatureListLineage,
    data_manifest_lineage: DataManifestLineage,
    git_lineage: GitLineage,
    feature_matrix_lineage: FeatureMatrixManifestLineage | None = None,
    extra_tags: Mapping[str, str] | None = None,
    holdout_rows_accessed: int = 0,
) -> LoggedRunSummary:
    """Log any evaluated 2025 rolling-origin run to MLflow 3 SQLite (model-agnostic).

    Reusable across CPU LightGBM runs (`M1-08`/`M1-09`) and non-ML Step 0
    causal historical-rate baselines (`M1-09`) under the exact same logging and
    lineage schema.
    """
    if holdout_rows_accessed != 0:
        raise ValueError(
            f"Rolling-origin runs must never read 2026 holdout rows; "
            f"got holdout_rows_accessed={holdout_rows_accessed}."
        )
    if not fold_records:
        raise ValueError("fold_records must contain at least one rolling-origin fold.")

    all_params: dict[str, Any] = {
        **feature_lineage.to_params(),
        **{str(k): v for k, v in params.items()},
        "fold_count": len(fold_records),
        "holdout_rows_accessed": holdout_rows_accessed,
        "metric_bss_companion_reference": COMPANION_BSS_REFERENCE,
        "metric_bss_primary_reference": PRIMARY_BSS_REFERENCE,
        "metric_ece_companion_strategy": COMPANION_ECE_STRATEGY,
        "metric_ece_n_bins": pooled_metrics.calibration_curve_quantile.requested_n_bins,
        "metric_ece_primary_strategy": PRIMARY_ECE_STRATEGY,
        "metric_precision_top_fraction": pooled_metrics.top_fraction,
        "model_family": model_family,
        "target_column": target_column,
    }

    all_tags: dict[str, str] = {
        "causality.holdout_rows_accessed": "0",
        "causality.validation_window": "2025-01..2025-12 BRT",
        "mlops.backend_type": "sqlite",
        "mlops.dvc_used": "false",
        "mlops.mlflow_version": tracker.mlflow_version,
        "mlops.model_family": model_family,
        "mlops.target_column": target_column,
        **feature_lineage.to_tags(),
        **data_manifest_lineage.to_tags(),
        **git_lineage.to_tags(),
    }
    if feature_matrix_lineage is not None:
        all_tags.update(feature_matrix_lineage.to_tags())
    if extra_tags is not None:
        for k, v in extra_tags.items():
            all_tags[str(k)] = str(v)

    artifact_files: tuple[str, ...] = (
        "calibration/raw_calibration_curve_pooled_quantile.json",
        "calibration/raw_calibration_curve_pooled_uniform.json",
        "calibration/raw_calibration_curves_per_fold.json",
        "evaluation/per_fold_metrics.json",
        "evaluation/pooled_summary.json",
        "lineage/data_manifest_hashes.json",
        "lineage/feature_list.json",
    )

    with tracker.start_run(experiment_name, run_name=run_name) as (experiment_id, run_id):
        tracker.log_tags(run_id, all_tags)
        tracker.log_params(run_id, all_params)

        # Per-fold metrics indexed by step = fold_index (1..12).
        for rec in fold_records:
            tracker.log_metrics(run_id, rec.to_flat_metrics(), step=rec.fold_index)

        # Pooled 2025 + fold-dispersion metrics at step=0.
        pooled_flat = pooled_metrics.to_flat_metrics(prefix="pooled")
        pooled_flat["pooled/holdout_rows_accessed"] = 0.0
        dispersion_flat = _compute_fold_dispersion_metrics(fold_records)
        tracker.log_metrics(run_id, {**pooled_flat, **dispersion_flat}, step=0)

        # Raw calibration curves (pooled quantile, pooled uniform, and per-fold).
        tracker.log_json_artifact(
            run_id,
            pooled_metrics.calibration_curve_quantile.to_dict(),
            "calibration/raw_calibration_curve_pooled_quantile.json",
        )
        tracker.log_json_artifact(
            run_id,
            pooled_metrics.calibration_curve_uniform.to_dict(),
            "calibration/raw_calibration_curve_pooled_uniform.json",
        )
        tracker.log_json_artifact(
            run_id,
            {
                "ece_companion_strategy": COMPANION_ECE_STRATEGY,
                "ece_n_bins": pooled_metrics.calibration_curve_quantile.requested_n_bins,
                "ece_primary_strategy": PRIMARY_ECE_STRATEGY,
                "folds": [
                    {
                        "fold_index": rec.fold_index,
                        "fold_label": rec.fold_label,
                        "quantile": rec.metrics.calibration_curve_quantile.to_dict(),
                        "uniform": rec.metrics.calibration_curve_uniform.to_dict(),
                    }
                    for rec in fold_records
                ],
            },
            "calibration/raw_calibration_curves_per_fold.json",
        )

        # Per-fold and pooled structured evaluation summaries.
        tracker.log_json_artifact(
            run_id,
            {
                "fold_dispersion": dispersion_flat,
                "folds": [rec.to_dict() for rec in fold_records],
                "model_family": model_family,
                "target_column": target_column,
            },
            "evaluation/per_fold_metrics.json",
        )
        tracker.log_json_artifact(
            run_id,
            {
                "holdout_rows_accessed": 0,
                "metric_protocol": {
                    "bss_companion_reference": COMPANION_BSS_REFERENCE,
                    "bss_primary_reference": PRIMARY_BSS_REFERENCE,
                    "ece_companion_strategy": COMPANION_ECE_STRATEGY,
                    "ece_n_bins": pooled_metrics.calibration_curve_quantile.requested_n_bins,
                    "ece_primary_strategy": PRIMARY_ECE_STRATEGY,
                    "precision_top_fraction": pooled_metrics.top_fraction,
                },
                "model_family": model_family,
                "pooled_metrics": pooled_metrics.to_dict(include_calibration_curves=False),
                "target_column": target_column,
            },
            "evaluation/pooled_summary.json",
        )

        # Verbatim lineage artifacts (zero truncation).
        tracker.log_json_artifact(
            run_id,
            feature_lineage.to_artifact_dict(),
            "lineage/feature_list.json",
        )
        tracker.log_json_artifact(
            run_id,
            data_manifest_lineage.to_artifact_dict(),
            "lineage/data_manifest_hashes.json",
        )

        run_obj = tracker.client.get_run(run_id)
        artifact_uri = str(run_obj.info.artifact_uri)

    return LoggedRunSummary(
        experiment_id=experiment_id,
        experiment_name=experiment_name,
        run_id=run_id,
        run_name=run_name,
        tracking_uri=tracker.backend.tracking_uri,
        artifact_uri=artifact_uri,
        artifact_files=artifact_files,
    )
