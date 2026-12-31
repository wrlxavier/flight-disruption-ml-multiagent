"""Single-thread CPU latency and additivity benchmark for native TreeSHAP (`M1-11`).

Measures single-flight CPU inference latency on **1 thread** (``num_threads=1``)
with and without LightGBM C++ TreeSHAP contributions (``pred_contrib=True`` vs.
``raw_score=True``), comparing against:

- Local CPU SLO target: ``P95 < 25.0 ms`` on 1 CPU thread (`docs/SCOPE.md`, `MILESTONES.md`)
- ``docs/SCOPE.md`` v1 reference latencies: ``4.60 ms`` (with TreeSHAP) and
  ``0.06 ms`` (without TreeSHAP) on 1 CPU thread

Anti-leakage guarantee
----------------------
Reads **exclusively** from the holdout-free ``2023-2025`` processed matrices in
``data/processed/`` (zero 2026 holdout rows accessed; never imports
``holdout_entrypoints`` or ``load_holdout_split``). The benchmark booster is
trained strictly on the dual-purged ``2023-2024`` initial training window
(matching the pre-registered ``M1-12`` champion geometry) and benchmarked on a
seeded sample of single flights drawn strictly from ``2025``.
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import polars as pl

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    HOLDOUT_START_UTC,
    TRAIN_START_UTC,
    VALIDATION_START_UTC,
    FeatureRegistry,
    FeatureStep,
    SplitLeakageError,
    build_2025_2026_boundary_purge_spec,
    build_initial_train_purge_spec,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.splits import materialize_purged_training_window
from flight_ml.infrastructure.evaluation.ablation import (
    DEFAULT_STEP3_CONFIG_REL_PATH,
    Step3ModelConfig,
    load_step3_model_config,
)
from flight_ml.infrastructure.evaluation.calibration import (
    DEFAULT_CALIBRATION_CONFIG_REL_PATH,
    CalibrationConfig,
    CalibratorMethod,
    ScoreCalibrator,
    load_calibration_config,
)
from flight_ml.infrastructure.evaluation.rolling_origin import (
    CategoricalVocabEncoder,
    RollingOriginConfig,
    load_processed_development_dataset,
)
from flight_ml.infrastructure.ml.treeshap import (
    DEFAULT_ADDITIVITY_TOLERANCE,
    DEFAULT_TOP_K_DRIVERS,
    TREESHAP_CONTRIBUTION_SCALE,
    TREESHAP_INTERPRETATION_DISCLAIMER,
    TreeShapAdditivityReport,
    TreeShapExplainer,
)
from flight_ml.infrastructure.mlops.lineage import (
    load_data_manifest_lineage,
    resolve_git_lineage,
)

DEFAULT_BENCHMARK_SAMPLES: int = 1000
DEFAULT_BENCHMARK_WARMUP: int = 100
DEFAULT_BENCHMARK_SEED: int = 20261230
DEFAULT_BENCHMARK_THREADS: int = 1
TREESHAP_P95_SLO_MS: float = 25.0

SCOPE_REFERENCE_WITH_CONTRIB_P95_MS: float = 4.60
SCOPE_REFERENCE_WITHOUT_CONTRIB_P95_MS: float = 0.06

DEFAULT_BENCHMARK_REPORT_REL_PATH: Path = Path("docs/reports/treeshap_benchmark_m1_11.json")


def _utc_lit(ts: Any) -> pl.Expr:
    return pl.lit(ts, dtype=pl.Datetime("us", "UTC"))


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


def _read_linux_cpu_info() -> tuple[str | None, int | None]:
    cpuinfo_path = Path("/proc/cpuinfo")
    if not cpuinfo_path.is_file():
        return None, None
    model_name: str | None = None
    core_pairs: set[tuple[str, str]] = set()
    physical_id: str | None = None
    core_id: str | None = None
    for line in cpuinfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            if physical_id is not None and core_id is not None:
                core_pairs.add((physical_id, core_id))
            physical_id = None
            core_id = None
            continue
        key, val = (part.strip() for part in line.split(":", 1))
        if key == "model name" and model_name is None and val:
            model_name = val
        elif key == "physical id":
            physical_id = val
        elif key == "core id":
            core_id = val
    if physical_id is not None and core_id is not None:
        core_pairs.add((physical_id, core_id))
    return model_name, (len(core_pairs) if core_pairs else None)


def _read_linux_ram_gib() -> float | None:
    meminfo_path = Path("/proc/meminfo")
    if not meminfo_path.is_file():
        return None
    for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    kb = int(parts[1])
                except ValueError:
                    return None
                return round(kb / (1024.0 * 1024.0), 2)
    return None


@dataclass(frozen=True)
class HardwareProfile:
    """Captured host hardware and runtime software environment for benchmark traceability."""

    cpu_model: str
    cpu_logical_count: int | None
    cpu_physical_cores: int | None
    ram_total_gib: float | None
    os_platform: str
    machine: str
    python_version: str
    lightgbm_version: str
    numpy_version: str
    polars_version: str
    omp_num_threads_env: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cpu_logical_count": self.cpu_logical_count,
            "cpu_model": self.cpu_model,
            "cpu_physical_cores": self.cpu_physical_cores,
            "lightgbm_version": self.lightgbm_version,
            "machine": self.machine,
            "numpy_version": self.numpy_version,
            "omp_num_threads_env": self.omp_num_threads_env,
            "os_platform": self.os_platform,
            "polars_version": self.polars_version,
            "python_version": self.python_version,
            "ram_total_gib": self.ram_total_gib,
        }


def collect_hardware_profile() -> HardwareProfile:
    """Inspect local CPU, memory, OS, and runtime library versions."""
    linux_model, physical_cores = _read_linux_cpu_info()
    cpu_model = linux_model or platform.processor() or platform.machine() or "unknown"
    return HardwareProfile(
        cpu_model=cpu_model,
        cpu_logical_count=os.cpu_count(),
        cpu_physical_cores=physical_cores,
        ram_total_gib=_read_linux_ram_gib(),
        os_platform=platform.platform(),
        machine=platform.machine(),
        python_version=platform.python_version(),
        lightgbm_version=str(lgb.__version__),
        numpy_version=str(np.__version__),
        polars_version=str(pl.__version__),
        omp_num_threads_env=os.environ.get("OMP_NUM_THREADS"),
    )


@dataclass(frozen=True)
class LatencySummary:
    """Distribution statistics (milliseconds) for a timed single-flight benchmark mode."""

    mode: str
    sample_count: int
    warmup_count: int
    num_threads: int
    mean_ms: float
    std_ms: float
    min_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    slo_target_p95_ms: float
    passes_slo: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_ms": self.max_ms,
            "mean_ms": self.mean_ms,
            "min_ms": self.min_ms,
            "mode": self.mode,
            "num_threads": self.num_threads,
            "p50_ms": self.p50_ms,
            "p90_ms": self.p90_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "passes_slo": self.passes_slo,
            "sample_count": self.sample_count,
            "slo_target_p95_ms": self.slo_target_p95_ms,
            "std_ms": self.std_ms,
            "warmup_count": self.warmup_count,
        }


def summarize_latencies_ms(
    latencies_ms: Sequence[float] | npt.NDArray[np.float64],
    *,
    mode: str,
    warmup_count: int,
    num_threads: int,
    slo_target_p95_ms: float = TREESHAP_P95_SLO_MS,
) -> LatencySummary:
    """Summarize raw latency observations (in ms) into percentiles and SLO status."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("latencies_ms must be a non-empty 1-D sequence.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("latencies_ms must contain finite non-negative numbers.")

    p50, p90, p95, p99 = (float(v) for v in np.quantile(arr, [0.50, 0.90, 0.95, 0.99]))
    return LatencySummary(
        mode=mode,
        sample_count=int(arr.size),
        warmup_count=warmup_count,
        num_threads=num_threads,
        mean_ms=float(np.mean(arr)),
        std_ms=float(np.std(arr, ddof=0)),
        min_ms=float(np.min(arr)),
        p50_ms=p50,
        p90_ms=p90,
        p95_ms=p95,
        p99_ms=p99,
        max_ms=float(np.max(arr)),
        slo_target_p95_ms=float(slo_target_p95_ms),
        passes_slo=bool(p95 < float(slo_target_p95_ms)),
    )


@dataclass(frozen=True)
class TreeShapBenchmarkReport:
    """Complete aggregated report for the M1-11 1-thread CPU TreeSHAP latency benchmark."""

    schema_version: int
    benchmark_timestamp_utc: str
    model_config_id: str
    calibrator_method: str
    feature_registry_version: str
    feature_registry_schema_hash: str
    feature_count: int
    num_trees: int
    num_leaves: int
    train_rows: int
    calibration_rows: int
    validation_pool_rows: int
    holdout_rows_accessed: int
    sample_seed: int
    num_threads: int
    top_k: int
    hardware: HardwareProfile
    additivity: TreeShapAdditivityReport
    booster_without_contrib: LatencySummary
    booster_with_contrib: LatencySummary
    serving_without_contrib: LatencySummary
    serving_with_contrib: LatencySummary
    git_commit: str | None = None
    git_dirty: str | None = None
    data_manifest_sha256: str | None = None

    @property
    def slo_passed(self) -> bool:
        """True iff both raw booster and full serving TreeSHAP P95 are < 25 ms."""
        return (
            self.booster_with_contrib.passes_slo
            and self.serving_with_contrib.passes_slo
            and self.additivity.passed
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize aggregated benchmark metadata and measurements (zero row-level data)."""
        return {
            "additivity": self.additivity.to_dict(),
            "benchmark_timestamp_utc": self.benchmark_timestamp_utc,
            "calibrator_method": self.calibrator_method,
            "data_manifest_sha256": self.data_manifest_sha256,
            "feature_count": self.feature_count,
            "feature_registry_schema_hash": self.feature_registry_schema_hash,
            "feature_registry_version": self.feature_registry_version,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "hardware": self.hardware.to_dict(),
            "holdout_rows_accessed": self.holdout_rows_accessed,
            "interpretability_semantics": {
                "disclaimer": TREESHAP_INTERPRETATION_DISCLAIMER,
                "scale": TREESHAP_CONTRIBUTION_SCALE,
                "uses_external_shap_library": False,
            },
            "latencies": {
                "booster_with_contrib": self.booster_with_contrib.to_dict(),
                "booster_without_contrib": self.booster_without_contrib.to_dict(),
                "serving_with_contrib": self.serving_with_contrib.to_dict(),
                "serving_without_contrib": self.serving_without_contrib.to_dict(),
            },
            "model_geometry": {
                "calibration_rows": self.calibration_rows,
                "model_config_id": self.model_config_id,
                "num_leaves": self.num_leaves,
                "num_trees": self.num_trees,
                "train_rows": self.train_rows,
                "validation_pool_rows": self.validation_pool_rows,
            },
            "num_threads": self.num_threads,
            "reference_scope_v1_ms": {
                "slo_p95_target_ms": TREESHAP_P95_SLO_MS,
                "with_contrib_p95_ms": SCOPE_REFERENCE_WITH_CONTRIB_P95_MS,
                "without_contrib_p95_ms": SCOPE_REFERENCE_WITHOUT_CONTRIB_P95_MS,
            },
            "sample_seed": self.sample_seed,
            "schema_version": self.schema_version,
            "slo_passed": self.slo_passed,
            "top_k": self.top_k,
        }

    def format_text(self) -> str:
        """Render a concise human-readable summary of latency, additivity, and hardware."""
        hw = self.hardware
        bw = self.booster_without_contrib
        bc = self.booster_with_contrib
        sw = self.serving_without_contrib
        sc = self.serving_with_contrib
        lines = [
            "=== Native LightGBM TreeSHAP 1-Thread CPU Latency Benchmark (M1-11) ===",
            (
                f"Model: {self.model_config_id} | trees={self.num_trees} | "
                f"leaves={self.num_leaves} | features={self.feature_count} | "
                f"calibrator={self.calibrator_method}"
            ),
            (
                f"Data: train_2023_2024={self.train_rows:,} | cal_2025={self.calibration_rows:,} | "
                f"val_pool_2025={self.validation_pool_rows:,} | "
                f"holdout_rows_accessed={self.holdout_rows_accessed}"
            ),
            (
                f"Hardware: {hw.cpu_model} | physical_cores={hw.cpu_physical_cores} | "
                f"logical_cpus={hw.cpu_logical_count} | RAM={hw.ram_total_gib} GiB | "
                f"Python={hw.python_version} | LightGBM={hw.lightgbm_version}"
            ),
            (
                f"Benchmark: num_threads={self.num_threads} | samples={bc.sample_count:,} | "
                f"warmup={bc.warmup_count} | seed={self.sample_seed} | top_k={self.top_k}"
            ),
            "",
            "--- Single-Flight Latency on 1 CPU Thread (ms) ---",
            (
                f"  {'Mode':<28} {'P50':>8} {'P90':>8} {'P95':>8} "
                f"{'P99':>8} {'Mean':>8} {'SLO (<25ms)':>12}"
            ),
            (
                f"  {'booster_without_contrib':<28} {bw.p50_ms:>8.3f} {bw.p90_ms:>8.3f} "
                f"{bw.p95_ms:>8.3f} {bw.p99_ms:>8.3f} {bw.mean_ms:>8.3f} "
                f"{'PASS' if bw.passes_slo else 'FAIL':>12}"
            ),
            (
                f"  {'booster_with_contrib':<28} {bc.p50_ms:>8.3f} {bc.p90_ms:>8.3f} "
                f"{bc.p95_ms:>8.3f} {bc.p99_ms:>8.3f} {bc.mean_ms:>8.3f} "
                f"{'PASS' if bc.passes_slo else 'FAIL':>12}"
            ),
            (
                f"  {'serving_without_contrib':<28} {sw.p50_ms:>8.3f} {sw.p90_ms:>8.3f} "
                f"{sw.p95_ms:>8.3f} {sw.p99_ms:>8.3f} {sw.mean_ms:>8.3f} "
                f"{'PASS' if sw.passes_slo else 'FAIL':>12}"
            ),
            (
                f"  {'serving_with_contrib':<28} {sc.p50_ms:>8.3f} {sc.p90_ms:>8.3f} "
                f"{sc.p95_ms:>8.3f} {sc.p99_ms:>8.3f} {sc.mean_ms:>8.3f} "
                f"{'PASS' if sc.passes_slo else 'FAIL':>12}"
            ),
            "",
            (
                "Reference (SCOPE.md v1, 1 thread): without_contrib=0.060 ms P95 | "
                "with_contrib=4.600 ms P95"
            ),
            (
                f"Additivity check ({self.additivity.row_count:,} flights): "
                f"max_abs_err={self.additivity.max_abs_error:.3e} | "
                f"mean_abs_err={self.additivity.mean_abs_error:.3e} | "
                f"tol={self.additivity.tolerance:.1e} | "
                f"{'PASS' if self.additivity.passed else 'FAIL'}"
            ),
            f"Overall M1-11 SLO status: {'PASS' if self.slo_passed else 'FAIL'}",
        ]
        return "\n".join(lines)


def run_treeshap_benchmark_on_booster(
    *,
    booster: lgb.Booster,
    encoder: CategoricalVocabEncoder,
    calibrator: ScoreCalibrator,
    raw_rows: Sequence[Mapping[str, Any]],
    model_config_id: str,
    num_leaves: int,
    train_rows: int,
    calibration_rows: int,
    validation_pool_rows: int,
    sample_seed: int = DEFAULT_BENCHMARK_SEED,
    warmup_runs: int = DEFAULT_BENCHMARK_WARMUP,
    num_threads: int = DEFAULT_BENCHMARK_THREADS,
    top_k: int = DEFAULT_TOP_K_DRIVERS,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    additivity_atol: float = DEFAULT_ADDITIVITY_TOLERANCE,
    git_commit: str | None = None,
    git_dirty: str | None = None,
    data_manifest_sha256: str | None = None,
) -> TreeShapBenchmarkReport:
    """Benchmark 1-thread single-flight inference & additivity on an already-fitted booster."""
    if not raw_rows:
        raise ValueError("raw_rows must be non-empty.")
    if isinstance(warmup_runs, bool) or not isinstance(warmup_runs, int) or warmup_runs < 0:
        raise ValueError(f"warmup_runs must be a non-negative integer; got {warmup_runs!r}.")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise ValueError(f"num_threads must be a positive integer >= 1; got {num_threads!r}.")

    explainer = TreeShapExplainer(
        booster,
        feature_columns=encoder.feature_columns,
        registry=registry,
        num_threads=num_threads,
        top_k=top_k,
    )

    n_samples = len(raw_rows)
    encoded_rows = [encoder.transform_row(row) for row in raw_rows]
    x_sample_matrix = np.vstack(encoded_rows)

    # Verify exact additivity across all benchmarked rows before timing.
    additivity_report = explainer.verify_additivity(
        x_sample_matrix,
        atol=additivity_atol,
        num_threads=num_threads,
    )

    # Warmup passes (both with and without contributions) to stabilize CPU caches/allocators.
    for idx in range(warmup_runs):
        row_idx = idx % n_samples
        raw_row = raw_rows[row_idx]
        x_row = encoded_rows[row_idx]
        _ = explainer.predict_raw_score(x_row, num_threads=num_threads)
        exp = explainer.explain_row(
            x_row,
            raw_values=raw_row,
            top_k=top_k,
            num_threads=num_threads,
        )
        _ = calibrator.predict_proba(np.array([exp.raw_score], dtype=np.float64))

    # 1. Raw LightGBM booster without contributions (raw_score=True).
    booster_no_contrib_ms = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        x_row = encoded_rows[idx]
        t0 = time.perf_counter_ns()
        _ = booster.predict(
            x_row,
            raw_score=True,
            num_threads=num_threads,
            validate_features=False,
        )
        booster_no_contrib_ms[idx] = (time.perf_counter_ns() - t0) / 1_000_000.0

    # 2. Raw LightGBM booster with TreeSHAP contributions (pred_contrib=True).
    booster_with_contrib_ms = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        x_row = encoded_rows[idx]
        t0 = time.perf_counter_ns()
        _ = booster.predict(
            x_row,
            pred_contrib=True,
            num_threads=num_threads,
            validate_features=False,
        )
        booster_with_contrib_ms[idx] = (time.perf_counter_ns() - t0) / 1_000_000.0

    # 3. Full serving path without contributions (encode + raw_score + calibrate).
    serving_no_contrib_ms = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        raw_row = raw_rows[idx]
        t0 = time.perf_counter_ns()
        x_row = encoder.transform_row(raw_row)
        raw_scores = explainer.predict_raw_score(x_row, num_threads=num_threads)
        _ = calibrator.predict_proba(raw_scores)
        serving_no_contrib_ms[idx] = (time.perf_counter_ns() - t0) / 1_000_000.0

    # 4. Full serving path with TreeSHAP (encode + pred_contrib + top-3 drivers + calibrate).
    serving_with_contrib_ms = np.empty(n_samples, dtype=np.float64)
    for idx in range(n_samples):
        raw_row = raw_rows[idx]
        t0 = time.perf_counter_ns()
        x_row = encoder.transform_row(raw_row)
        explanation = explainer.explain_row(
            x_row,
            raw_values=raw_row,
            top_k=top_k,
            num_threads=num_threads,
        )
        _ = calibrator.predict_proba(np.array([explanation.raw_score], dtype=np.float64))
        serving_with_contrib_ms[idx] = (time.perf_counter_ns() - t0) / 1_000_000.0

    return TreeShapBenchmarkReport(
        schema_version=1,
        benchmark_timestamp_utc=datetime.now(UTC).isoformat(),
        model_config_id=model_config_id,
        calibrator_method=calibrator.method.value,
        feature_registry_version=registry.version,
        feature_registry_schema_hash=registry.schema_hash,
        feature_count=len(encoder.feature_columns),
        num_trees=int(booster.num_trees()),
        num_leaves=num_leaves,
        train_rows=train_rows,
        calibration_rows=calibration_rows,
        validation_pool_rows=validation_pool_rows,
        holdout_rows_accessed=0,
        sample_seed=sample_seed,
        num_threads=num_threads,
        top_k=top_k,
        hardware=collect_hardware_profile(),
        additivity=additivity_report,
        booster_without_contrib=summarize_latencies_ms(
            booster_no_contrib_ms,
            mode="booster_without_contrib",
            warmup_count=warmup_runs,
            num_threads=num_threads,
        ),
        booster_with_contrib=summarize_latencies_ms(
            booster_with_contrib_ms,
            mode="booster_with_contrib",
            warmup_count=warmup_runs,
            num_threads=num_threads,
        ),
        serving_without_contrib=summarize_latencies_ms(
            serving_no_contrib_ms,
            mode="serving_without_contrib",
            warmup_count=warmup_runs,
            num_threads=num_threads,
        ),
        serving_with_contrib=summarize_latencies_ms(
            serving_with_contrib_ms,
            mode="serving_with_contrib",
            warmup_count=warmup_runs,
            num_threads=num_threads,
        ),
        git_commit=git_commit,
        git_dirty=git_dirty,
        data_manifest_sha256=data_manifest_sha256,
    )


def run_treeshap_latency_benchmark_from_processed(
    processed_dir: Path,
    *,
    model_config: Step3ModelConfig | None = None,
    calibration_config: CalibrationConfig | None = None,
    repo_root: Path | None = None,
    manifest_path: Path | None = None,
    n_samples: int = DEFAULT_BENCHMARK_SAMPLES,
    warmup_runs: int = DEFAULT_BENCHMARK_WARMUP,
    sample_seed: int = DEFAULT_BENCHMARK_SEED,
    num_threads: int = DEFAULT_BENCHMARK_THREADS,
    top_k: int = DEFAULT_TOP_K_DRIVERS,
    output_report_path: Path | None = None,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
) -> TreeShapBenchmarkReport:
    """Train the frozen 2023-2024 Step 3 booster and benchmark 1-thread TreeSHAP on 2025.

    Zero 2026 holdout rows are accessed. Fits the exact ``2023-2024`` dual-purged
    booster and boundary-purged ``2025`` calibrator matching the pre-registered
    ``M1-12`` champion geometry, then measures single-flight latency and
    additivity on ``n_samples`` flights sampled deterministically from ``2025``.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError(f"n_samples must be a positive integer >= 1; got {n_samples!r}.")

    root = repo_root.resolve() if repo_root is not None else Path.cwd().resolve()
    cfg = (
        model_config
        if model_config is not None
        else load_step3_model_config(root / DEFAULT_STEP3_CONFIG_REL_PATH)
    )
    cal_cfg = (
        calibration_config
        if calibration_config is not None
        else load_calibration_config(root / DEFAULT_CALIBRATION_CONFIG_REL_PATH)
    )
    resolved_manifest = (
        manifest_path.resolve() if manifest_path is not None else root / DEFAULT_MANIFEST_REL_PATH
    )
    manifest_lineage = (
        load_data_manifest_lineage(resolved_manifest) if resolved_manifest.is_file() else None
    )
    git_lineage = resolve_git_lineage(repo_root=root)

    ro_config = RollingOriginConfig(
        target_column=cfg.target_column,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        feature_columns=cfg.selected_feature_columns,
        seed=cfg.seed,
        num_threads=cfg.num_threads,
        num_boost_round=cfg.num_boost_round,
        lgbm_params=dict(cfg.lgbm_params),
        registry=registry,
    )

    dataset = load_processed_development_dataset(
        processed_dir,
        target_column=cfg.target_column,
        step=FeatureStep.STEP_3_WEATHER_METAR,
        feature_columns=cfg.selected_feature_columns,
        expected_data_manifest_sha256=(
            manifest_lineage.manifest_sha256 if manifest_lineage is not None else None
        ),
        registry=registry,
    )
    if dataset.holdout_rows_accessed != 0:
        raise SplitLeakageError("Benchmark dataset unexpectedly reported holdout rows accessed.")

    aligned_df = dataset.aligned_df
    feat_cols = ro_config.resolved_feature_columns
    cat_cols = ro_config.resolved_categorical_columns

    # Dual-purged 2023-2024 initial training window (0 arrivals in 2025+).
    train_mat = materialize_purged_training_window(
        aligned_df,
        purge_spec=build_initial_train_purge_spec(),
        window_start_utc=TRAIN_START_UTC,
        label="m1_11_benchmark_train_2023_2024",
    )
    train_df = train_mat.train_df
    if train_df.height == 0:
        raise SplitLeakageError("Dual-purged 2023-2024 training split is empty.")

    # Boundary-purged 2025 calibration split (0 arrivals in 2026+).
    cal_mat = materialize_purged_training_window(
        aligned_df,
        purge_spec=build_2025_2026_boundary_purge_spec(),
        window_start_utc=VALIDATION_START_UTC,
        label="m1_11_benchmark_cal_2025",
    )
    cal_df = cal_mat.train_df
    val_pool_df = aligned_df.filter(
        (pl.col("dep_sched_utc") >= _utc_lit(VALIDATION_START_UTC))
        & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
    )
    if val_pool_df.height == 0:
        raise SplitLeakageError("2025 validation pool is empty.")

    encoder = CategoricalVocabEncoder.fit(
        train_df,
        feature_columns=feat_cols,
        categorical_columns=cat_cols,
    )
    x_train = encoder.transform(train_df)
    y_train = train_df["_target"].to_numpy().astype(np.int32)

    train_params = ro_config.build_lgbm_train_params(train_rows=train_df.height)
    train_dataset = lgb.Dataset(
        x_train,
        label=y_train,
        feature_name=list(feat_cols),
        categorical_feature=list(cat_cols),
        free_raw_data=True,
    )
    booster = lgb.train(
        train_params,
        train_dataset,
        num_boost_round=cfg.num_boost_round,
    )

    # Fit the selected calibrator on the 2023-2024 booster's OOS 2025 predictions.
    if cal_cfg.selected_method is CalibratorMethod.IDENTITY or cal_df.height < 4:
        calibrator = ScoreCalibrator.identity()
    else:
        x_cal = encoder.transform(cal_df)
        y_cal = cal_df["_target"].to_numpy().astype(np.int8)
        cal_raw_scores = np.asarray(
            booster.predict(
                x_cal,
                raw_score=True,
                num_threads=cfg.num_threads,
                validate_features=False,
            ),
            dtype=np.float64,
        )
        calibrator = ScoreCalibrator.fit_from_raw_scores(
            cal_raw_scores,
            y_cal,
            method=cal_cfg.selected_method,
        )

    # Deterministic sample of single flights strictly from 2025 validation pool.
    rng = np.random.default_rng(sample_seed)
    replace = n_samples > val_pool_df.height
    sampled_indices = rng.choice(val_pool_df.height, size=n_samples, replace=replace).tolist()
    sampled_df = val_pool_df.select(list(feat_cols))[sampled_indices]
    raw_rows = sampled_df.to_dicts()

    num_leaves = int(cfg.lgbm_params.get("num_leaves", 31))
    report = run_treeshap_benchmark_on_booster(
        booster=booster,
        encoder=encoder,
        calibrator=calibrator,
        raw_rows=raw_rows,
        model_config_id=cfg.config_id,
        num_leaves=num_leaves,
        train_rows=train_df.height,
        calibration_rows=cal_df.height,
        validation_pool_rows=val_pool_df.height,
        sample_seed=sample_seed,
        warmup_runs=warmup_runs,
        num_threads=num_threads,
        top_k=top_k,
        registry=registry,
        git_commit=git_lineage.commit,
        git_dirty=git_lineage.dirty,
        data_manifest_sha256=(
            manifest_lineage.manifest_sha256 if manifest_lineage is not None else None
        ),
    )

    if output_report_path is not None:
        _write_json_atomic(report.to_dict(), output_report_path)

    return report
