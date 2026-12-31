"""Drift monitoring, 27-day ANAC label-lag reconciliation, and regime-shift governance (`M1-15`).

Implements pure-NumPy statistical drift diagnostics and holdout-isolated 2024-2025
governance reporting strictly over the ``2023-2025`` development population
(``holdout_rows_accessed == 0``):

1. **Covariate & Score Drift (Immediate, 0-Day Lag):**
   - :func:`compute_numeric_psi`: reference-anchored quantile PSI (10 bins by
     default) with automatic exact discrete-value binning for low-cardinality
     features (preventing binary 1-bin collapse), explicit ``__MISSING__`` and
     ``__OUT_OF_SUPPORT__`` buckets, and symmetric ``eps`` floor +
     renormalization guaranteeing exact non-negativity (``PSI >= 0``) and
     ``PSI(P, P) == 0``.
   - :func:`compute_categorical_psi`: exact category-share PSI with explicit
     ``__UNSEEN__`` and ``__MISSING__`` buckets plus disappeared-category
     tracking (capturing ``SBPA`` closure and ``PTB`` exit).
   - :func:`compute_ks_two_sample`: exact two-sample Kolmogorov-Smirnov
     statistic ``D = sup_x |F_ref(x) - F_cur(x)|`` (handling arbitrary ties
     identically to standard two-sample KS) and Stephens finite-sample
     asymptotic p-value. Alerting gates strictly on effect size ``D``.
2. **Prior Shift & Delayed Reconciliation (~27-Day ANAC Label Lag):**
   - :func:`compute_prior_shift`: prevalence delta (absolute, relative, ratio),
     Bayes log-odds shift, 95% Wilson CIs, and two-proportion z-test.
   - :func:`reconcile_monthly_cohort_as_of` and :func:`reconcile_flights_as_of`:
     strictly enforce ``ANAC_VRA_PUBLICATION_LAG`` (27 days) in both ANAC
     monthly-batch and rolling-flight modes, returning ``pending_label_lag``
     with ``null`` outcome metrics whenever ``as_of_utc < available_utc``.
3. **Regime-Shift Case Studies (Governance Reports Only):**
   - :func:`analyze_sbpa_closure_2024`: Salgado Filho (`SBPA`) May-Oct/2024
     flood closure and regional diversion spillover (`SBCO`, `SBCX`, `SBFL`).
   - :func:`analyze_ptb_suspension_2025`: Voepass (`PTB`) Mar-Jun/2025
     precautionary suspension/revocation, equipment footprint shift, and
     national ``y_sev60`` prior-shift decomposition.
   - Both case studies carry ``governance_report_only = True`` and
     ``excluded_from_replay_simulator = True``.

Zero 2026 Holdout Invariant:
    This module **never** imports ``load_holdout_split`` or
    ``holdout_entrypoints``, verifies ``feature_matrix_manifest.json`` before
    reading processed matrices, and fails closed with :class:`SplitLeakageError`
    if any row with ``dep_sched_utc >= HOLDOUT_START_UTC`` is encountered.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from flight_ml.domain import (
    BRT_UTC_OFFSET,
    CRITICALITY_ORDER,
    DEFAULT_PSI_EPSILON,
    DEFAULT_PSI_N_BINS,
    FEATURE_REGISTRY_V1,
    FLIGHT_KEY_COLUMN,
    HOLDOUT_START_UTC,
    PTB_SUSPENSION_AIRLINE_ICAO,
    PTB_SUSPENSION_END_MONTH,
    PTB_SUSPENSION_START_MONTH,
    SBPA_CLOSURE_END_MONTH,
    SBPA_CLOSURE_ICAO,
    SBPA_CLOSURE_START_MONTH,
    SBPA_DIVERSION_AIRPORTS,
    TRAIN_START_UTC,
    DriftMonitoringPolicy,
    DriftSeverity,
    FeatureRegistry,
    FeatureStep,
    InvalidSnapshotError,
    PriorShiftThresholdConfig,
    ReconciliationStatus,
    SplitLeakageError,
    TargetName,
    VersionedThresholdPolicy,
    brt_wall_to_utc,
    build_default_drift_monitoring_policy,
    classify_reconciliation_status,
    compute_brt_month_bounds_utc,
    compute_monthly_reconciliation_available_utc,
    ensure_utc_datetime,
    max_drift_severity,
    utc_to_brt,
)
from flight_ml.infrastructure.data.manifest import DEFAULT_MANIFEST_REL_PATH
from flight_ml.infrastructure.data.vra_sanitizer import VRA_SCHEDULED_FILENAME
from flight_ml.infrastructure.evaluation.ablation import DEFAULT_STEP3_OOF_FILENAME
from flight_ml.infrastructure.evaluation.calibration import DEFAULT_CALIBRATED_OOF_FILENAME
from flight_ml.infrastructure.evaluation.metrics import (
    DEFAULT_ECE_N_BINS,
    brier_score,
    brier_skill_score,
    expected_calibration_error,
)
from flight_ml.infrastructure.features.materializer import (
    FEATURE_MATRIX_MANIFEST_FILENAME,
    FEATURES_BRIDGE_FILENAME,
    FEATURES_TRAIN_FILENAME,
    FEATURES_VAL_2025_FILENAME,
    TARGETS_DEV_FILENAME,
)
from flight_ml.infrastructure.ml.drift_policy import (
    DEFAULT_DRIFT_THRESHOLDS_REL_PATH,
    load_drift_monitoring_policy,
)
from flight_ml.infrastructure.ml.threshold_policy import (
    DEFAULT_DECISION_THRESHOLDS_REL_PATH,
    load_versioned_threshold_policy,
)
from flight_ml.infrastructure.mlops.lineage import (
    DataManifestLineage,
    FeatureMatrixManifestLineage,
    GitLineage,
    load_data_manifest_lineage,
    resolve_git_lineage,
    verify_feature_matrix_manifest,
)
from flight_ml.infrastructure.mlops.mlflow_tracking import Mlflow3SqliteTracker

DRIFT_REPORT_SCHEMA_VERSION: int = 1
DEFAULT_DRIFT_EXPERIMENT_NAME: str = "m1-15-drift-governance"
DEFAULT_DRIFT_REPORT_REL_PATH: Path = Path("docs/reports/drift_governance_2024_2025.json")
DEFAULT_LAST_DRIFT_RUN_FILENAME: str = "last_drift_run.json"

type PsiBinningMode = Literal["quantile", "discrete", "all_missing"]

_MISSING_TOKEN: str = "__MISSING__"
_UNSEEN_TOKEN: str = "__UNSEEN__"
_OUT_OF_SUPPORT_TOKEN: str = "__OUT_OF_SUPPORT__"
_Z_95: float = 1.959963984540054
_LOGIT_CLIP_EPS: float = 1e-12
_TOP_DRIFTED_MONTHLY_LIMIT: int = 10
_TOP_SHIFTED_CATEGORIES_LIMIT: int = 8

# Key operational features persisted across all 24 monthly trajectories for M4-07 UI charts.
KEY_MONITORED_FEATURES: tuple[str, ...] = (
    "airline_icao",
    "origin_icao",
    "dest_icao",
    "equipment_model",
    "route_clean_count_30d",
    "airline_clean_count_30d",
    "route_sev60_rate_30d",
    "airline_sev60_rate_30d",
    "route_cancel_rate_30d",
    "airline_cancel_rate_30d",
    "orig_dep_mean_delay_2h",
    "system_arr_sev60_rate_2h",
    "origin_visibility_sm",
    "origin_metar_missing",
    "metar_missing",
)

# Canonical 24 BRT monitoring months covering 2024-2025.
MONITORING_MONTHS_2024_2025: tuple[tuple[int, int], ...] = tuple(
    (year, month) for year in (2024, 2025) for month in range(1, 13)
)
MONITORING_MONTHS_2025: tuple[tuple[int, int], ...] = tuple((2025, m) for m in range(1, 13))

# Canonical operational as_of snapshots demonstrating the ~27-day ANAC label lag.
SNAPSHOT_PTB_MID_EVENT_BRT: datetime = brt_wall_to_utc(2025, 3, 31, 23, 59, 59)
SNAPSHOT_YEAR_END_2025_BRT: datetime = brt_wall_to_utc(2025, 12, 31, 23, 59, 59)
SNAPSHOT_RETROSPECTIVE_AUDIT_BRT: datetime = brt_wall_to_utc(2026, 2, 1, 0, 0, 0)

_REQUIRED_TARGET_COLUMNS: tuple[str, ...] = (
    FLIGHT_KEY_COLUMN,
    "dep_sched_utc",
    "arr_act_utc",
    "y_sev60",
    "y_sev45",
    "y_del15",
)
_REQUIRED_SCHEDULED_COLUMNS: tuple[str, ...] = (
    FLIGHT_KEY_COLUMN,
    "airline_icao",
    "origin_icao",
    "dest_icao",
    "equipment_model",
    "dep_sched_utc",
    "is_cancelled",
)


def _utc_lit(ts: datetime) -> pl.Expr:
    return pl.lit(ensure_utc_datetime(ts), dtype=pl.Datetime("us", "UTC"))


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, path)


def _month_label(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def _format_brt_date(ts_utc: datetime) -> str:
    return utc_to_brt(ts_utc).strftime("%Y-%m-%d")


def _format_brt_iso(ts_utc: datetime) -> str:
    return utc_to_brt(ts_utc).isoformat()


def _to_float_array_with_nans(
    values: Sequence[float | int | None] | npt.NDArray[Any] | pl.Series,
) -> npt.NDArray[np.float64]:
    """Convert any 1-D numeric sequence / Polars Series to ``float64`` with ``None -> NaN``."""
    if isinstance(values, pl.Series):
        arr = values.cast(pl.Float64).fill_null(float("nan")).to_numpy()
        out = np.asarray(arr, dtype=np.float64)
    elif isinstance(values, np.ndarray):
        if values.dtype == object:
            out = np.array(
                [float("nan") if v is None else float(v) for v in values.tolist()],
                dtype=np.float64,
            )
        else:
            out = values.astype(np.float64, copy=False)
    else:
        out = np.array(
            [float("nan") if v is None else float(v) for v in values],
            dtype=np.float64,
        )
    if out.ndim != 1:
        raise ValueError(f"Expected 1-D numeric input; got shape {out.shape}.")
    if np.any(np.isinf(out)):
        raise ValueError("Numeric drift input must not contain +/-inf values.")
    return out


def _to_optional_str_list(
    values: Sequence[str | None] | npt.NDArray[Any] | pl.Series,
) -> tuple[list[str], int]:
    """Normalize categorical inputs into non-null string tokens plus explicit null count."""
    if isinstance(values, pl.Series):
        raw_list = values.to_list()
    elif isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"Expected 1-D categorical input; got shape {values.shape}.")
        raw_list = values.tolist()
    else:
        raw_list = list(values)

    tokens: list[str] = []
    null_count = 0
    for item in raw_list:
        if item is None or (isinstance(item, float) and math.isnan(item)):
            null_count += 1
        else:
            token = str(item)
            if not token:
                null_count += 1
            else:
                tokens.append(token)
    return tokens, null_count


def _smoothed_psi_from_shares(
    ref_shares: npt.NDArray[np.float64],
    cur_shares: npt.NDArray[np.float64],
    *,
    eps: float = DEFAULT_PSI_EPSILON,
) -> tuple[float, npt.NDArray[np.float64]]:
    """Compute symmetrically smoothed and renormalized PSI ``>= 0.0`` per bin and total."""
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"PSI epsilon must be finite and > 0; got {eps!r}.")
    if ref_shares.shape != cur_shares.shape or ref_shares.ndim != 1 or ref_shares.size == 0:
        raise ValueError("PSI share vectors must be matching non-empty 1-D arrays.")

    p = np.maximum(ref_shares.astype(np.float64, copy=False), eps)
    q = np.maximum(cur_shares.astype(np.float64, copy=False), eps)
    p /= float(np.sum(p))
    q /= float(np.sum(q))

    contribs = (q - p) * np.log(q / p)
    # Clamp numerical rounding noise near -1e-18 to exact 0.0.
    total = float(np.sum(contribs))
    if total < 0.0 and total > -1e-12:
        total = 0.0
    return total, contribs


@dataclass(frozen=True)
class PsiBinSummary:
    """Per-bin breakdown of a Population Stability Index calculation."""

    bin_label: str
    lower_edge: float | None
    upper_edge: float | None
    ref_count: int
    cur_count: int
    ref_share: float
    cur_share: float
    psi_contribution: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin_label": self.bin_label,
            "cur_count": self.cur_count,
            "cur_share": self.cur_share,
            "lower_edge": self.lower_edge,
            "psi_contribution": self.psi_contribution,
            "ref_count": self.ref_count,
            "ref_share": self.ref_share,
            "upper_edge": self.upper_edge,
        }


@dataclass(frozen=True)
class NumericPsiResult:
    """Structured PSI and missingness-shift output for one numeric feature or score."""

    psi: float
    binning_mode: PsiBinningMode
    n_bins: int
    ref_total: int
    cur_total: int
    ref_missing_count: int
    cur_missing_count: int
    ref_missing_rate: float
    cur_missing_rate: float
    missing_rate_delta: float
    out_of_support_count: int
    out_of_support_share: float
    bins: tuple[PsiBinSummary, ...]

    def to_dict(self, *, include_bins: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "binning_mode": self.binning_mode,
            "cur_missing_count": self.cur_missing_count,
            "cur_missing_rate": self.cur_missing_rate,
            "cur_total": self.cur_total,
            "missing_rate_delta": self.missing_rate_delta,
            "n_bins": self.n_bins,
            "out_of_support_count": self.out_of_support_count,
            "out_of_support_share": self.out_of_support_share,
            "psi": self.psi,
            "ref_missing_count": self.ref_missing_count,
            "ref_missing_rate": self.ref_missing_rate,
            "ref_total": self.ref_total,
        }
        if include_bins:
            payload["bins"] = [b.to_dict() for b in self.bins]
        return payload


@dataclass(frozen=True)
class CategoricalPsiResult:
    """Structured PSI and category-turnover output for one nominal categorical feature."""

    psi: float
    ref_total: int
    cur_total: int
    ref_missing_count: int
    cur_missing_count: int
    ref_missing_rate: float
    cur_missing_rate: float
    missing_rate_delta: float
    category_count_ref: int
    category_count_cur: int
    unseen_category_count: int
    unseen_category_share: float
    top_unseen_categories: tuple[str, ...]
    disappeared_category_count: int
    disappeared_ref_share: float
    top_disappeared_categories: tuple[str, ...]
    top_shifted_categories: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "category_count_cur": self.category_count_cur,
            "category_count_ref": self.category_count_ref,
            "cur_missing_count": self.cur_missing_count,
            "cur_missing_rate": self.cur_missing_rate,
            "cur_total": self.cur_total,
            "disappeared_category_count": self.disappeared_category_count,
            "disappeared_ref_share": self.disappeared_ref_share,
            "missing_rate_delta": self.missing_rate_delta,
            "psi": self.psi,
            "ref_missing_count": self.ref_missing_count,
            "ref_missing_rate": self.ref_missing_rate,
            "ref_total": self.ref_total,
            "top_disappeared_categories": list(self.top_disappeared_categories),
            "top_shifted_categories": list(self.top_shifted_categories),
            "top_unseen_categories": list(self.top_unseen_categories),
            "unseen_category_count": self.unseen_category_count,
            "unseen_category_share": self.unseen_category_share,
        }


@dataclass(frozen=True)
class KsTestResult:
    """Exact two-sample Kolmogorov-Smirnov statistic and asymptotic p-value."""

    ks_statistic: float | None
    pvalue_asymptotic: float | None
    n_ref_valid: int
    n_cur_valid: int
    ks_applicable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "ks_applicable": self.ks_applicable,
            "ks_statistic": self.ks_statistic,
            "n_cur_valid": self.n_cur_valid,
            "n_ref_valid": self.n_ref_valid,
            "pvalue_asymptotic": self.pvalue_asymptotic,
        }


@dataclass(frozen=True)
class PriorShiftResult:
    """Binary target prevalence shift with Wilson CIs, log-odds delta, and z-test."""

    ref_total: int
    ref_positives: int
    ref_prevalence: float
    ref_ci95_low: float
    ref_ci95_high: float
    cur_total: int
    cur_positives: int
    cur_prevalence: float
    cur_ci95_low: float
    cur_ci95_high: float
    abs_delta: float
    abs_delta_pp: float
    abs_magnitude: float
    rel_delta: float | None
    rel_magnitude: float | None
    prevalence_ratio: float | None
    log_odds_shift: float | None
    z_statistic: float | None
    pvalue_two_sided: float | None
    severity: DriftSeverity

    def to_dict(self) -> dict[str, Any]:
        return {
            "abs_delta": self.abs_delta,
            "abs_delta_pp": self.abs_delta_pp,
            "abs_magnitude": self.abs_magnitude,
            "cur_ci95_high": self.cur_ci95_high,
            "cur_ci95_low": self.cur_ci95_low,
            "cur_positives": self.cur_positives,
            "cur_prevalence": self.cur_prevalence,
            "cur_total": self.cur_total,
            "log_odds_shift": self.log_odds_shift,
            "prevalence_ratio": self.prevalence_ratio,
            "pvalue_two_sided": self.pvalue_two_sided,
            "ref_ci95_high": self.ref_ci95_high,
            "ref_ci95_low": self.ref_ci95_low,
            "ref_positives": self.ref_positives,
            "ref_prevalence": self.ref_prevalence,
            "ref_total": self.ref_total,
            "rel_delta": self.rel_delta,
            "rel_magnitude": self.rel_magnitude,
            "severity": self.severity.value,
            "z_statistic": self.z_statistic,
        }


def compute_wilson_ci95(positives: int, total: int) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError(f"total must be > 0 for Wilson CI; got {total}.")
    if positives < 0 or positives > total:
        raise ValueError(f"positives ({positives}) must lie in [0, {total}].")
    p = float(positives) / float(total)
    z2 = _Z_95 * _Z_95
    n = float(total)
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (_Z_95 * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def kolmogorov_asymptotic_pvalue(ks_stat: float, n_ref: int, n_cur: int) -> float:
    """Compute two-sided asymptotic KS p-value with Stephens finite-sample correction."""
    if n_ref <= 0 or n_cur <= 0:
        raise ValueError("KS sample sizes must be strictly positive.")
    d = float(ks_stat)
    if not math.isfinite(d) or d < 0.0:
        raise ValueError(f"ks_stat must be finite and >= 0; got {ks_stat!r}.")
    if d == 0.0:
        return 1.0
    if d >= 1.0:
        return 0.0

    n_eff = (float(n_ref) * float(n_cur)) / float(n_ref + n_cur)
    sqrt_n = math.sqrt(n_eff)
    z = (sqrt_n + 0.12 + (0.11 / sqrt_n)) * d
    if z <= 0.0:
        return 1.0

    # Alternating Kolmogorov series: P(K >= z) = 2 * sum_{k=1..inf} (-1)^{k-1} exp(-2 k^2 z^2)
    z2 = -2.0 * z * z
    if z2 < -700.0:
        return 0.0

    total = 0.0
    for k in range(1, 200):
        term = math.exp(z2 * float(k * k))
        if k % 2 == 1:
            total += term
        else:
            total -= term
        if term < 1e-15:
            break
    return float(min(1.0, max(0.0, 2.0 * total)))


@dataclass(frozen=True)
class NumericReferenceProfile:
    """Pre-sorted, pre-binned reference profile enabling O(m log n) monthly PSI & KS."""

    ref_total: int
    ref_missing_count: int
    ref_valid_sorted: npt.NDArray[np.float64]
    binning_mode: PsiBinningMode
    n_bins_requested: int
    interior_edges: npt.NDArray[np.float64]
    discrete_values: npt.NDArray[np.float64]
    ref_bin_counts: npt.NDArray[np.int64]
    bin_labels: tuple[str, ...]
    bin_lowers: tuple[float | None, ...]
    bin_uppers: tuple[float | None, ...]

    @classmethod
    def from_array(
        cls,
        ref_values: Sequence[float | int | None] | npt.NDArray[Any] | pl.Series,
        *,
        n_bins: int = DEFAULT_PSI_N_BINS,
    ) -> NumericReferenceProfile:
        """Build a reusable numeric reference profile strictly from ``ref_values``."""
        if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
            raise ValueError(f"n_bins must be an integer >= 2; got {n_bins!r}.")
        arr = _to_float_array_with_nans(ref_values)
        ref_total = int(arr.size)
        if ref_total == 0:
            raise ValueError("Reference array must be non-empty.")

        valid_mask = ~np.isnan(arr)
        ref_valid = np.sort(arr[valid_mask])
        ref_missing = int(ref_total - ref_valid.size)

        if ref_valid.size == 0:
            return cls(
                ref_total=ref_total,
                ref_missing_count=ref_missing,
                ref_valid_sorted=ref_valid,
                binning_mode="all_missing",
                n_bins_requested=n_bins,
                interior_edges=np.array([], dtype=np.float64),
                discrete_values=np.array([], dtype=np.float64),
                ref_bin_counts=np.array([], dtype=np.int64),
                bin_labels=(),
                bin_lowers=(),
                bin_uppers=(),
            )

        # Check cardinality without full hash table overhead using sorted array diffs.
        change_mask = np.empty(ref_valid.size, dtype=np.bool_)
        change_mask[0] = True
        if ref_valid.size > 1:
            change_mask[1:] = ref_valid[1:] != ref_valid[:-1]
        unique_indices = np.flatnonzero(change_mask)
        n_unique = int(unique_indices.size)

        if n_unique <= n_bins:
            unique_vals = ref_valid[unique_indices]
            ends = np.append(unique_indices[1:], ref_valid.size)
            counts = (ends - unique_indices).astype(np.int64)
            labels = tuple(f"={v:g}" for v in unique_vals.tolist())
            lowers = tuple(float(v) for v in unique_vals.tolist())
            uppers = tuple(float(v) for v in unique_vals.tolist())
            return cls(
                ref_total=ref_total,
                ref_missing_count=ref_missing,
                ref_valid_sorted=ref_valid,
                binning_mode="discrete",
                n_bins_requested=n_bins,
                interior_edges=np.array([], dtype=np.float64),
                discrete_values=unique_vals,
                ref_bin_counts=counts,
                bin_labels=labels,
                bin_lowers=lowers,
                bin_uppers=uppers,
            )

        raw_edges = np.quantile(ref_valid, np.linspace(0.0, 1.0, n_bins + 1))
        unique_edges = np.unique(raw_edges).astype(np.float64)
        # If heavy ties collapse quantiles to 2 edges (min, max), fall back to
        # exact midpoint or interior split so at least 2 bins exist when n_unique > 1.
        if unique_edges.size <= 2:
            interior = np.array([float(unique_edges[0])], dtype=np.float64)
        else:
            interior = unique_edges[1:-1]

        bin_ids = np.searchsorted(interior, ref_valid, side="left")
        num_bins = int(interior.size + 1)
        counts = np.bincount(bin_ids, minlength=num_bins).astype(np.int64)

        labels_list: list[str] = []
        lowers_list: list[float | None] = []
        uppers_list: list[float | None] = []
        for idx in range(num_bins):
            lo: float | None = None if idx == 0 else float(interior[idx - 1])
            hi: float | None = None if idx == num_bins - 1 else float(interior[idx])
            lo_str = "-inf" if lo is None else f"{lo:.6g}"
            hi_str = "+inf" if hi is None else f"{hi:.6g}"
            bracket_r = "]" if hi is not None else ")"
            labels_list.append(f"({lo_str}, {hi_str}{bracket_r}")
            lowers_list.append(lo)
            uppers_list.append(hi)

        return cls(
            ref_total=ref_total,
            ref_missing_count=ref_missing,
            ref_valid_sorted=ref_valid,
            binning_mode="quantile",
            n_bins_requested=n_bins,
            interior_edges=interior,
            discrete_values=np.array([], dtype=np.float64),
            ref_bin_counts=counts,
            bin_labels=tuple(labels_list),
            bin_lowers=tuple(lowers_list),
            bin_uppers=tuple(uppers_list),
        )

    def evaluate_psi(
        self,
        cur_values: Sequence[float | int | None] | npt.NDArray[Any] | pl.Series,
        *,
        eps: float = DEFAULT_PSI_EPSILON,
    ) -> NumericPsiResult:
        """Compute PSI and missingness shift of ``cur_values`` against this reference."""
        arr = _to_float_array_with_nans(cur_values)
        cur_total = int(arr.size)
        if cur_total == 0:
            raise ValueError("Current monitoring array must be non-empty.")

        cur_valid = arr[~np.isnan(arr)]
        cur_missing = int(cur_total - cur_valid.size)
        ref_miss_rate = float(self.ref_missing_count) / float(self.ref_total)
        cur_miss_rate = float(cur_missing) / float(cur_total)
        miss_delta = cur_miss_rate - ref_miss_rate

        out_of_support_count = 0
        labels: list[str] = list(self.bin_labels)
        lowers: list[float | None] = list(self.bin_lowers)
        uppers: list[float | None] = list(self.bin_uppers)

        if self.binning_mode == "all_missing":
            if cur_valid.size == 0:
                ref_counts_list = [self.ref_missing_count]
                cur_counts_list = [cur_missing]
                labels = [_MISSING_TOKEN]
                lowers = [None]
                uppers = [None]
            else:
                out_of_support_count = int(cur_valid.size)
                ref_counts_list = [self.ref_missing_count, 0]
                cur_counts_list = [cur_missing, out_of_support_count]
                labels = [_MISSING_TOKEN, _OUT_OF_SUPPORT_TOKEN]
                lowers = [None, None]
                uppers = [None, None]
        elif self.binning_mode == "discrete":
            ref_counts_list = [int(c) for c in self.ref_bin_counts.tolist()]
            num_disc = int(self.discrete_values.size)
            cur_disc_counts = np.zeros(num_disc, dtype=np.int64)
            if cur_valid.size > 0:
                pos = np.searchsorted(self.discrete_values, cur_valid, side="left")
                in_bounds = pos < num_disc
                matched = np.zeros(cur_valid.size, dtype=np.bool_)
                matched[in_bounds] = self.discrete_values[pos[in_bounds]] == cur_valid[in_bounds]
                if np.any(matched):
                    cur_disc_counts = np.bincount(pos[matched], minlength=num_disc).astype(np.int64)
                out_of_support_count = int(np.sum(~matched))
            cur_counts_list = [int(c) for c in cur_disc_counts.tolist()]
            if out_of_support_count > 0:
                ref_counts_list.append(0)
                cur_counts_list.append(out_of_support_count)
                labels.append(_OUT_OF_SUPPORT_TOKEN)
                lowers.append(None)
                uppers.append(None)
            if self.ref_missing_count > 0 or cur_missing > 0:
                ref_counts_list.append(self.ref_missing_count)
                cur_counts_list.append(cur_missing)
                labels.append(_MISSING_TOKEN)
                lowers.append(None)
                uppers.append(None)
        else:
            ref_counts_list = [int(c) for c in self.ref_bin_counts.tolist()]
            num_q = int(self.interior_edges.size + 1)
            if cur_valid.size > 0:
                cur_ids = np.searchsorted(self.interior_edges, cur_valid, side="left")
                cur_q_counts = np.bincount(cur_ids, minlength=num_q).astype(np.int64)
            else:
                cur_q_counts = np.zeros(num_q, dtype=np.int64)
            cur_counts_list = [int(c) for c in cur_q_counts.tolist()]
            if self.ref_missing_count > 0 or cur_missing > 0:
                ref_counts_list.append(self.ref_missing_count)
                cur_counts_list.append(cur_missing)
                labels.append(_MISSING_TOKEN)
                lowers.append(None)
                uppers.append(None)

        ref_counts_arr = np.asarray(ref_counts_list, dtype=np.float64)
        cur_counts_arr = np.asarray(cur_counts_list, dtype=np.float64)
        ref_shares = ref_counts_arr / float(self.ref_total)
        cur_shares = cur_counts_arr / float(cur_total)

        psi_total, contribs = _smoothed_psi_from_shares(ref_shares, cur_shares, eps=eps)
        bins_tuple = tuple(
            PsiBinSummary(
                bin_label=labels[i],
                lower_edge=lowers[i],
                upper_edge=uppers[i],
                ref_count=ref_counts_list[i],
                cur_count=cur_counts_list[i],
                ref_share=float(ref_shares[i]),
                cur_share=float(cur_shares[i]),
                psi_contribution=float(contribs[i]),
            )
            for i in range(len(labels))
        )
        return NumericPsiResult(
            psi=psi_total,
            binning_mode=self.binning_mode,
            n_bins=len(bins_tuple),
            ref_total=self.ref_total,
            cur_total=cur_total,
            ref_missing_count=self.ref_missing_count,
            cur_missing_count=cur_missing,
            ref_missing_rate=ref_miss_rate,
            cur_missing_rate=cur_miss_rate,
            missing_rate_delta=miss_delta,
            out_of_support_count=out_of_support_count,
            out_of_support_share=float(out_of_support_count) / float(cur_total),
            bins=bins_tuple,
        )

    def evaluate_ks(
        self,
        cur_values: Sequence[float | int | None] | npt.NDArray[Any] | pl.Series,
    ) -> KsTestResult:
        """Compute exact two-sample KS statistic against pre-sorted reference in O(m log n)."""
        arr = _to_float_array_with_nans(cur_values)
        cur_valid = np.sort(arr[~np.isnan(arr)])
        n_ref = int(self.ref_valid_sorted.size)
        n_cur = int(cur_valid.size)
        if n_ref == 0 or n_cur == 0:
            return KsTestResult(
                ks_statistic=None,
                pvalue_asymptotic=None,
                n_ref_valid=n_ref,
                n_cur_valid=n_cur,
                ks_applicable=False,
            )

        # Evaluate both left-limit (side="left") and right-limit (side="right")
        # CDF differences at the distinct values of the smaller sorted array.
        # Because the complementary ECDF is constant between jumps, its extremum
        # on every open interval occurs at the interval endpoints, making this
        # mathematically identical to sup_{x in R} |F_ref(x) - F_cur(x)|.
        if n_cur <= n_ref:
            probe_sorted = cur_valid
            other_sorted = self.ref_valid_sorted
            n_probe, n_other = n_cur, n_ref
        else:
            probe_sorted = self.ref_valid_sorted
            other_sorted = cur_valid
            n_probe, n_other = n_ref, n_cur

        change_mask = np.empty(n_probe, dtype=np.bool_)
        change_mask[0] = True
        if n_probe > 1:
            change_mask[1:] = probe_sorted[1:] != probe_sorted[:-1]
        starts = np.flatnonzero(change_mask)
        ends = np.append(starts[1:], n_probe)
        distinct_vals = probe_sorted[starts]

        cdf_probe_left = starts.astype(np.float64) / float(n_probe)
        cdf_probe_right = ends.astype(np.float64) / float(n_probe)

        other_left_idx = np.searchsorted(other_sorted, distinct_vals, side="left")
        other_right_idx = np.searchsorted(other_sorted, distinct_vals, side="right")
        cdf_other_left = other_left_idx.astype(np.float64) / float(n_other)
        cdf_other_right = other_right_idx.astype(np.float64) / float(n_other)

        max_left = float(np.max(np.abs(cdf_other_left - cdf_probe_left)))
        max_right = float(np.max(np.abs(cdf_other_right - cdf_probe_right)))
        d_stat = min(1.0, max(max_left, max_right))
        pval = kolmogorov_asymptotic_pvalue(d_stat, n_ref, n_cur)

        return KsTestResult(
            ks_statistic=d_stat,
            pvalue_asymptotic=pval,
            n_ref_valid=n_ref,
            n_cur_valid=n_cur,
            ks_applicable=True,
        )


@dataclass(frozen=True)
class CategoricalReferenceProfile:
    """Reusable reference category counts for exact categorical PSI and turnover analysis."""

    ref_total: int
    ref_missing_count: int
    ref_category_counts: Mapping[str, int]
    ordered_categories: tuple[str, ...]

    @classmethod
    def from_values(
        cls,
        ref_values: Sequence[str | None] | npt.NDArray[Any] | pl.Series,
    ) -> CategoricalReferenceProfile:
        """Build a categorical reference profile from a Polars Series or sequence."""
        if isinstance(ref_values, pl.Series):
            ref_total = int(ref_values.len())
            if ref_total == 0:
                raise ValueError("Reference categorical input must be non-empty.")
            cleaned = ref_values.cast(pl.String)
            missing_mask = cleaned.is_null() | (cleaned == "")
            ref_missing = int(missing_mask.sum())
            non_null = cleaned.filter(~missing_mask)
            counts_df = non_null.value_counts()
            val_col = counts_df.columns[0]
            cnt_col = counts_df.columns[1]
            counts: dict[str, int] = {
                str(row[0]): int(row[1]) for row in counts_df.select([val_col, cnt_col]).iter_rows()
            }
        else:
            tokens, ref_missing = _to_optional_str_list(ref_values)
            ref_total = len(tokens) + ref_missing
            if ref_total == 0:
                raise ValueError("Reference categorical input must be non-empty.")
            counts = {}
            for tok in tokens:
                counts[tok] = counts.get(tok, 0) + 1

        ordered = tuple(sorted(counts.keys()))
        return cls(
            ref_total=ref_total,
            ref_missing_count=ref_missing,
            ref_category_counts=counts,
            ordered_categories=ordered,
        )

    def evaluate_psi(
        self,
        cur_values: Sequence[str | None] | npt.NDArray[Any] | pl.Series,
        *,
        eps: float = DEFAULT_PSI_EPSILON,
    ) -> CategoricalPsiResult:
        """Compute categorical PSI, unseen mass, and disappeared categories."""
        if isinstance(cur_values, pl.Series):
            cur_total = int(cur_values.len())
            if cur_total == 0:
                raise ValueError("Current categorical input must be non-empty.")
            cleaned = cur_values.cast(pl.String)
            missing_mask = cleaned.is_null() | (cleaned == "")
            cur_missing = int(missing_mask.sum())
            non_null = cleaned.filter(~missing_mask)
            counts_df = non_null.value_counts()
            val_col = counts_df.columns[0]
            cnt_col = counts_df.columns[1]
            cur_counts: dict[str, int] = {
                str(row[0]): int(row[1]) for row in counts_df.select([val_col, cnt_col]).iter_rows()
            }
        else:
            tokens, cur_missing = _to_optional_str_list(cur_values)
            cur_total = len(tokens) + cur_missing
            if cur_total == 0:
                raise ValueError("Current categorical input must be non-empty.")
            cur_counts = {}
            for tok in tokens:
                cur_counts[tok] = cur_counts.get(tok, 0) + 1

        ref_miss_rate = float(self.ref_missing_count) / float(self.ref_total)
        cur_miss_rate = float(cur_missing) / float(cur_total)
        miss_delta = cur_miss_rate - ref_miss_rate

        unseen_items = sorted(
            ((cat, cnt) for cat, cnt in cur_counts.items() if cat not in self.ref_category_counts),
            key=lambda kv: (-kv[1], kv[0]),
        )
        unseen_total_count = sum(cnt for _, cnt in unseen_items)
        unseen_share = float(unseen_total_count) / float(cur_total)

        disappeared_items = sorted(
            (
                (cat, self.ref_category_counts[cat])
                for cat in self.ordered_categories
                if cur_counts.get(cat, 0) == 0
            ),
            key=lambda kv: (-kv[1], kv[0]),
        )
        disappeared_ref_share = float(sum(cnt for _, cnt in disappeared_items)) / float(
            self.ref_total
        )

        bin_names: list[str] = list(self.ordered_categories)
        ref_bin_counts: list[int] = [self.ref_category_counts[cat] for cat in bin_names]
        cur_bin_counts: list[int] = [cur_counts.get(cat, 0) for cat in bin_names]

        if unseen_total_count > 0:
            bin_names.append(_UNSEEN_TOKEN)
            ref_bin_counts.append(0)
            cur_bin_counts.append(unseen_total_count)

        if self.ref_missing_count > 0 or cur_missing > 0 or not bin_names:
            bin_names.append(_MISSING_TOKEN)
            ref_bin_counts.append(self.ref_missing_count)
            cur_bin_counts.append(cur_missing)

        ref_shares = np.asarray(ref_bin_counts, dtype=np.float64) / float(self.ref_total)
        cur_shares = np.asarray(cur_bin_counts, dtype=np.float64) / float(cur_total)
        psi_total, contribs = _smoothed_psi_from_shares(ref_shares, cur_shares, eps=eps)

        ranked_indices = sorted(
            range(len(bin_names)),
            key=lambda i: (-float(contribs[i]), bin_names[i]),
        )
        top_shifted: list[dict[str, Any]] = []
        for idx in ranked_indices[:_TOP_SHIFTED_CATEGORIES_LIMIT]:
            r_sh = float(ref_shares[idx])
            c_sh = float(cur_shares[idx])
            top_shifted.append(
                {
                    "category": bin_names[idx],
                    "cur_count": cur_bin_counts[idx],
                    "cur_share": c_sh,
                    "psi_contribution": float(contribs[idx]),
                    "ref_count": ref_bin_counts[idx],
                    "ref_share": r_sh,
                    "share_delta": c_sh - r_sh,
                }
            )

        return CategoricalPsiResult(
            psi=psi_total,
            ref_total=self.ref_total,
            cur_total=cur_total,
            ref_missing_count=self.ref_missing_count,
            cur_missing_count=cur_missing,
            ref_missing_rate=ref_miss_rate,
            cur_missing_rate=cur_miss_rate,
            missing_rate_delta=miss_delta,
            category_count_ref=len(self.ordered_categories),
            category_count_cur=len(cur_counts),
            unseen_category_count=len(unseen_items),
            unseen_category_share=unseen_share,
            top_unseen_categories=tuple(cat for cat, _ in unseen_items[:5]),
            disappeared_category_count=len(disappeared_items),
            disappeared_ref_share=disappeared_ref_share,
            top_disappeared_categories=tuple(cat for cat, _ in disappeared_items[:5]),
            top_shifted_categories=tuple(top_shifted),
        )


def compute_numeric_psi(
    ref_values: Sequence[float | int | None] | npt.NDArray[Any] | pl.Series,
    cur_values: Sequence[float | int | None] | npt.NDArray[Any] | pl.Series,
    *,
    n_bins: int = DEFAULT_PSI_N_BINS,
    eps: float = DEFAULT_PSI_EPSILON,
) -> NumericPsiResult:
    """Compute numeric PSI with reference quantile/discrete binning and missing bucket."""
    profile = NumericReferenceProfile.from_array(ref_values, n_bins=n_bins)
    return profile.evaluate_psi(cur_values, eps=eps)


def compute_categorical_psi(
    ref_values: Sequence[str | None] | npt.NDArray[Any] | pl.Series,
    cur_values: Sequence[str | None] | npt.NDArray[Any] | pl.Series,
    *,
    eps: float = DEFAULT_PSI_EPSILON,
) -> CategoricalPsiResult:
    """Compute categorical PSI with explicit unseen and missing buckets."""
    profile = CategoricalReferenceProfile.from_values(ref_values)
    return profile.evaluate_psi(cur_values, eps=eps)


def compute_ks_two_sample(
    ref_values: Sequence[float | int | None] | npt.NDArray[Any] | pl.Series,
    cur_values: Sequence[float | int | None] | npt.NDArray[Any] | pl.Series,
) -> KsTestResult:
    """Compute exact two-sample KS statistic and Stephens asymptotic p-value."""
    profile = NumericReferenceProfile.from_array(ref_values, n_bins=DEFAULT_PSI_N_BINS)
    return profile.evaluate_ks(cur_values)


def _to_binary_int_array(
    values: Sequence[int | bool] | npt.NDArray[Any] | pl.Series,
) -> npt.NDArray[np.int8]:
    if isinstance(values, pl.Series):
        if values.null_count() > 0:
            raise ValueError("Binary label series must not contain nulls.")
        arr = values.to_numpy()
    else:
        arr = np.asarray(values)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Binary label input must be a non-empty 1-D array.")
    if arr.dtype == np.bool_:
        return np.asarray(arr, dtype=np.int8)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Binary labels must be finite values in {0, 1}.")
    unique = np.unique(arr)
    if not np.all(np.isin(unique, [0, 1])):
        raise ValueError(f"Binary labels must lie in {{0, 1}}; found {unique.tolist()}.")
    return np.asarray(arr, dtype=np.int8)


def compute_prior_shift(
    y_ref: Sequence[int | bool] | npt.NDArray[Any] | pl.Series,
    y_cur: Sequence[int | bool] | npt.NDArray[Any] | pl.Series,
    *,
    threshold_config: PriorShiftThresholdConfig | None = None,
) -> PriorShiftResult:
    """Compute binary prior shift (prevalence delta, relative change, log-odds, z-test)."""
    ref_arr = _to_binary_int_array(y_ref)
    cur_arr = _to_binary_int_array(y_cur)
    return compute_prior_shift_from_counts(
        ref_positives=int(np.sum(ref_arr == 1)),
        ref_total=int(ref_arr.size),
        cur_positives=int(np.sum(cur_arr == 1)),
        cur_total=int(cur_arr.size),
        threshold_config=threshold_config,
    )


def compute_prior_shift_from_counts(
    *,
    ref_positives: int,
    ref_total: int,
    cur_positives: int,
    cur_total: int,
    threshold_config: PriorShiftThresholdConfig | None = None,
) -> PriorShiftResult:
    """Compute binary prior shift directly from positive and total counts."""
    cfg = (
        threshold_config
        if threshold_config is not None
        else build_default_drift_monitoring_policy().prior_shift
    )
    ref_lo, ref_hi = compute_wilson_ci95(ref_positives, ref_total)
    cur_lo, cur_hi = compute_wilson_ci95(cur_positives, cur_total)

    p_ref = float(ref_positives) / float(ref_total)
    p_cur = float(cur_positives) / float(cur_total)
    abs_delta = p_cur - p_ref
    abs_mag = abs(abs_delta)

    if p_ref > 0.0:
        rel_delta: float | None = abs_delta / p_ref
        rel_mag: float | None = abs_mag / p_ref
        ratio: float | None = p_cur / p_ref
    else:
        rel_delta = None
        rel_mag = math.inf if abs_mag > 0.0 else 0.0
        ratio = None

    if 0.0 < p_ref < 1.0 and 0.0 < p_cur < 1.0:
        logit_ref = math.log(p_ref / (1.0 - p_ref))
        logit_cur = math.log(p_cur / (1.0 - p_cur))
        log_odds_shift: float | None = logit_cur - logit_ref
    else:
        p_ref_c = min(1.0 - _LOGIT_CLIP_EPS, max(_LOGIT_CLIP_EPS, p_ref))
        p_cur_c = min(1.0 - _LOGIT_CLIP_EPS, max(_LOGIT_CLIP_EPS, p_cur))
        log_odds_shift = math.log(p_cur_c / (1.0 - p_cur_c)) - math.log(p_ref_c / (1.0 - p_ref_c))

    pooled = float(ref_positives + cur_positives) / float(ref_total + cur_total)
    se = math.sqrt(pooled * (1.0 - pooled) * ((1.0 / float(ref_total)) + (1.0 / float(cur_total))))
    if se > 0.0:
        z_val = abs_delta / se
        z_stat: float | None = z_val
        pval: float | None = float(math.erfc(abs(z_val) / math.sqrt(2.0)))
    else:
        z_stat = 0.0 if abs_mag == 0.0 else None
        pval = 1.0 if abs_mag == 0.0 else 0.0

    severity = cfg.classify(abs_delta=abs_mag, rel_delta=rel_mag)
    return PriorShiftResult(
        ref_total=ref_total,
        ref_positives=ref_positives,
        ref_prevalence=p_ref,
        ref_ci95_low=ref_lo,
        ref_ci95_high=ref_hi,
        cur_total=cur_total,
        cur_positives=cur_positives,
        cur_prevalence=p_cur,
        cur_ci95_low=cur_lo,
        cur_ci95_high=cur_hi,
        abs_delta=abs_delta,
        abs_delta_pp=abs_delta * 100.0,
        abs_magnitude=abs_mag,
        rel_delta=rel_delta,
        rel_magnitude=None if rel_mag is None or math.isinf(rel_mag) else rel_mag,
        prevalence_ratio=ratio,
        log_odds_shift=log_odds_shift,
        z_statistic=z_stat,
        pvalue_two_sided=pval,
        severity=severity,
    )


@dataclass(frozen=True)
class FeatureDriftRecord:
    """Unified covariate drift evaluation for a single registered feature."""

    feature_name: str
    step: str
    family: str
    is_categorical: bool
    requires_live_feed: bool
    psi: float
    psi_severity: DriftSeverity
    ks_statistic: float | None
    ks_pvalue_asymptotic: float | None
    ks_applicable: bool
    ks_severity: DriftSeverity
    ref_missing_rate: float
    cur_missing_rate: float
    missing_rate_delta: float
    missing_severity: DriftSeverity
    overall_severity: DriftSeverity
    binning_mode: str | None = None
    unseen_category_count: int | None = None
    unseen_category_share: float | None = None
    disappeared_category_count: int | None = None
    disappeared_ref_share: float | None = None
    top_shifted_categories: tuple[dict[str, Any], ...] = ()

    def to_dict(self, *, compact: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cur_missing_rate": self.cur_missing_rate,
            "family": self.family,
            "feature_name": self.feature_name,
            "is_categorical": self.is_categorical,
            "ks_applicable": self.ks_applicable,
            "ks_pvalue_asymptotic": self.ks_pvalue_asymptotic,
            "ks_severity": self.ks_severity.value,
            "ks_statistic": self.ks_statistic,
            "missing_rate_delta": self.missing_rate_delta,
            "missing_severity": self.missing_severity.value,
            "overall_severity": self.overall_severity.value,
            "psi": self.psi,
            "psi_severity": self.psi_severity.value,
            "ref_missing_rate": self.ref_missing_rate,
            "requires_live_feed": self.requires_live_feed,
            "step": self.step,
        }
        if self.binning_mode is not None:
            payload["binning_mode"] = self.binning_mode
        if self.is_categorical:
            payload["disappeared_category_count"] = self.disappeared_category_count
            payload["disappeared_ref_share"] = self.disappeared_ref_share
            payload["unseen_category_count"] = self.unseen_category_count
            payload["unseen_category_share"] = self.unseen_category_share
            if not compact:
                payload["top_shifted_categories"] = list(self.top_shifted_categories)
        return payload


@dataclass(frozen=True)
class FeatureDriftSuiteSummary:
    """Aggregated summary across all evaluated features for one window."""

    feature_count: int
    ok_count: int
    warning_count: int
    critical_count: int
    psi_warning_count: int
    psi_critical_count: int
    ks_warning_count: int
    ks_critical_count: int
    missing_warning_count: int
    missing_critical_count: int
    max_psi: float
    max_psi_feature: str
    max_ks: float | None
    max_ks_feature: str | None
    max_abs_missing_delta: float
    max_missing_delta_feature: str
    overall_severity: DriftSeverity
    records: tuple[FeatureDriftRecord, ...]

    def to_dict(
        self,
        *,
        include_all_features: bool = True,
        top_n: int = _TOP_DRIFTED_MONTHLY_LIMIT,
        key_features: Sequence[str] = KEY_MONITORED_FEATURES,
    ) -> dict[str, Any]:
        ranked = sorted(
            self.records,
            key=lambda r: (-r.psi, -(r.ks_statistic or 0.0), r.feature_name),
        )
        payload: dict[str, Any] = {
            "critical_count": self.critical_count,
            "feature_count": self.feature_count,
            "ks_critical_count": self.ks_critical_count,
            "ks_warning_count": self.ks_warning_count,
            "max_abs_missing_delta": self.max_abs_missing_delta,
            "max_ks": self.max_ks,
            "max_ks_feature": self.max_ks_feature,
            "max_missing_delta_feature": self.max_missing_delta_feature,
            "max_psi": self.max_psi,
            "max_psi_feature": self.max_psi_feature,
            "missing_critical_count": self.missing_critical_count,
            "missing_warning_count": self.missing_warning_count,
            "ok_count": self.ok_count,
            "overall_severity": self.overall_severity.value,
            "psi_critical_count": self.psi_critical_count,
            "psi_warning_count": self.psi_warning_count,
            "top_drifted_by_psi": [r.to_dict(compact=True) for r in ranked[:top_n]],
            "warning_count": self.warning_count,
        }
        if include_all_features:
            payload["features"] = [r.to_dict(compact=False) for r in self.records]
        else:
            key_set = set(key_features)
            payload["key_features"] = {
                r.feature_name: r.to_dict(compact=True)
                for r in self.records
                if r.feature_name in key_set
            }
        non_cal = [r for r in self.records if r.family != "calendar_holiday"]
        if non_cal:
            top_nc_psi = max(non_cal, key=lambda r: (r.psi, r.feature_name))
            payload["non_calendar_critical_count"] = sum(
                1 for r in non_cal if r.overall_severity is DriftSeverity.CRITICAL
            )
            payload["non_calendar_warning_count"] = sum(
                1 for r in non_cal if r.overall_severity is DriftSeverity.WARNING
            )
            payload["non_calendar_max_psi"] = top_nc_psi.psi
            payload["non_calendar_max_psi_feature"] = top_nc_psi.feature_name
        return payload


class ReferenceFeatureProfiles:
    """Precomputed reference profiles for all registered features in one baseline window."""

    def __init__(
        self,
        ref_df: pl.DataFrame,
        *,
        policy: DriftMonitoringPolicy,
        registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    ) -> None:
        if ref_df.height == 0:
            raise ValueError("Reference feature DataFrame must be non-empty.")
        self.policy = policy
        self.registry = registry
        self.feature_columns = registry.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR)
        missing = [c for c in self.feature_columns if c not in ref_df.columns]
        if missing:
            raise InvalidSnapshotError(
                "Reference feature DataFrame is missing registry feature(s): " + ", ".join(missing)
            )
        self.ref_rows = ref_df.height
        self._numeric_profiles: dict[str, NumericReferenceProfile] = {}
        self._categorical_profiles: dict[str, CategoricalReferenceProfile] = {}

        for col in self.feature_columns:
            spec = registry.get(col)
            if spec.is_categorical:
                self._categorical_profiles[col] = CategoricalReferenceProfile.from_values(
                    ref_df[col]
                )
            else:
                self._numeric_profiles[col] = NumericReferenceProfile.from_array(
                    ref_df[col],
                    n_bins=policy.psi_n_bins,
                )

    def evaluate(self, cur_df: pl.DataFrame) -> FeatureDriftSuiteSummary:
        """Evaluate PSI, KS, and missingness drift across all registered features."""
        if cur_df.height == 0:
            raise ValueError("Current monitoring feature DataFrame must be non-empty.")
        records: list[FeatureDriftRecord] = []

        for col in self.feature_columns:
            spec = self.registry.get(col)
            if spec.is_categorical:
                cat_res = self._categorical_profiles[col].evaluate_psi(
                    cur_df[col],
                    eps=self.policy.psi_epsilon,
                )
                psi_sev = self.policy.feature_psi.classify(cat_res.psi)
                miss_sev = self.policy.missing_rate_delta.classify(
                    cat_res.missing_rate_delta,
                    use_abs=True,
                )
                overall = max_drift_severity(psi_sev, miss_sev)
                records.append(
                    FeatureDriftRecord(
                        feature_name=col,
                        step=spec.step.value,
                        family=spec.family.value,
                        is_categorical=True,
                        requires_live_feed=spec.requires_live_feed,
                        psi=cat_res.psi,
                        psi_severity=psi_sev,
                        ks_statistic=None,
                        ks_pvalue_asymptotic=None,
                        ks_applicable=False,
                        ks_severity=DriftSeverity.OK,
                        ref_missing_rate=cat_res.ref_missing_rate,
                        cur_missing_rate=cat_res.cur_missing_rate,
                        missing_rate_delta=cat_res.missing_rate_delta,
                        missing_severity=miss_sev,
                        overall_severity=overall,
                        unseen_category_count=cat_res.unseen_category_count,
                        unseen_category_share=cat_res.unseen_category_share,
                        disappeared_category_count=cat_res.disappeared_category_count,
                        disappeared_ref_share=cat_res.disappeared_ref_share,
                        top_shifted_categories=cat_res.top_shifted_categories,
                    )
                )
            else:
                num_prof = self._numeric_profiles[col]
                num_psi = num_prof.evaluate_psi(cur_df[col], eps=self.policy.psi_epsilon)
                ks_res = num_prof.evaluate_ks(cur_df[col])
                psi_sev = self.policy.feature_psi.classify(num_psi.psi)
                ks_sev = (
                    self.policy.feature_ks.classify(ks_res.ks_statistic)
                    if ks_res.ks_statistic is not None
                    else DriftSeverity.OK
                )
                miss_sev = self.policy.missing_rate_delta.classify(
                    num_psi.missing_rate_delta,
                    use_abs=True,
                )
                overall = max_drift_severity(psi_sev, ks_sev, miss_sev)
                records.append(
                    FeatureDriftRecord(
                        feature_name=col,
                        step=spec.step.value,
                        family=spec.family.value,
                        is_categorical=False,
                        requires_live_feed=spec.requires_live_feed,
                        psi=num_psi.psi,
                        psi_severity=psi_sev,
                        ks_statistic=ks_res.ks_statistic,
                        ks_pvalue_asymptotic=ks_res.pvalue_asymptotic,
                        ks_applicable=ks_res.ks_applicable,
                        ks_severity=ks_sev,
                        ref_missing_rate=num_psi.ref_missing_rate,
                        cur_missing_rate=num_psi.cur_missing_rate,
                        missing_rate_delta=num_psi.missing_rate_delta,
                        missing_severity=miss_sev,
                        overall_severity=overall,
                        binning_mode=num_psi.binning_mode,
                    )
                )

        ok_cnt = sum(1 for r in records if r.overall_severity is DriftSeverity.OK)
        warn_cnt = sum(1 for r in records if r.overall_severity is DriftSeverity.WARNING)
        crit_cnt = sum(1 for r in records if r.overall_severity is DriftSeverity.CRITICAL)
        psi_warn = sum(1 for r in records if r.psi_severity is DriftSeverity.WARNING)
        psi_crit = sum(1 for r in records if r.psi_severity is DriftSeverity.CRITICAL)
        ks_warn = sum(1 for r in records if r.ks_severity is DriftSeverity.WARNING)
        ks_crit = sum(1 for r in records if r.ks_severity is DriftSeverity.CRITICAL)
        miss_warn = sum(1 for r in records if r.missing_severity is DriftSeverity.WARNING)
        miss_crit = sum(1 for r in records if r.missing_severity is DriftSeverity.CRITICAL)

        max_psi_rec = max(records, key=lambda r: (r.psi, r.feature_name))
        ks_records = [r for r in records if r.ks_statistic is not None]
        if ks_records:
            max_ks_rec = max(ks_records, key=lambda r: (r.ks_statistic or 0.0, r.feature_name))
            max_ks_val: float | None = max_ks_rec.ks_statistic
            max_ks_feat: str | None = max_ks_rec.feature_name
        else:
            max_ks_val = None
            max_ks_feat = None

        max_miss_rec = max(records, key=lambda r: (abs(r.missing_rate_delta), r.feature_name))
        overall_suite = max_drift_severity(*(r.overall_severity for r in records))

        return FeatureDriftSuiteSummary(
            feature_count=len(records),
            ok_count=ok_cnt,
            warning_count=warn_cnt,
            critical_count=crit_cnt,
            psi_warning_count=psi_warn,
            psi_critical_count=psi_crit,
            ks_warning_count=ks_warn,
            ks_critical_count=ks_crit,
            missing_warning_count=miss_warn,
            missing_critical_count=miss_crit,
            max_psi=max_psi_rec.psi,
            max_psi_feature=max_psi_rec.feature_name,
            max_ks=max_ks_val,
            max_ks_feature=max_ks_feat,
            max_abs_missing_delta=abs(max_miss_rec.missing_rate_delta),
            max_missing_delta_feature=max_miss_rec.feature_name,
            overall_severity=overall_suite,
            records=tuple(records),
        )


@dataclass(frozen=True)
class DelayedMonthlyReconciliationRecord:
    """Reconciliation record enforcing ~27-day ANAC label lag for one BRT month."""

    month_label: str
    year: int
    month: int
    month_start_brt: str
    month_end_brt: str
    covariate_score_available_brt: str
    reconciliation_available_utc: str
    reconciliation_available_brt: str
    as_of_utc: str
    as_of_brt: str
    label_lag_days: int
    status: ReconciliationStatus
    days_until_reconciliation: float
    # Immediate-layer diagnostics (available at 0-day lag; independent of labels)
    scheduled_count: int
    mean_predicted_prob: float | None
    gate_alert_rates: Mapping[str, float] | None
    # Delayed-layer outcomes (strictly None whenever status == PENDING_LABEL_LAG)
    operated_count: int | None
    cancelled_count: int | None
    cancellation_rate: float | None
    cancellation_rate_delta: float | None
    cancellation_severity: DriftSeverity | None
    prior_shift_y_sev60: PriorShiftResult | None
    y_sev45_prevalence: float | None
    y_del15_prevalence: float | None
    calibration_bias: float | None
    ece_quantile_10: float | None
    brier: float | None
    bss_causal_prior: float | None
    calibration_severity: DriftSeverity | None
    reconciled_severity: DriftSeverity | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of_brt": self.as_of_brt,
            "as_of_utc": self.as_of_utc,
            "brier": self.brier,
            "bss_causal_prior": self.bss_causal_prior,
            "calibration_bias": self.calibration_bias,
            "calibration_severity": (
                self.calibration_severity.value if self.calibration_severity is not None else None
            ),
            "cancellation_rate": self.cancellation_rate,
            "cancellation_rate_delta": self.cancellation_rate_delta,
            "cancellation_severity": (
                self.cancellation_severity.value if self.cancellation_severity is not None else None
            ),
            "cancelled_count": self.cancelled_count,
            "covariate_score_available_brt": self.covariate_score_available_brt,
            "days_until_reconciliation": self.days_until_reconciliation,
            "ece_quantile_10": self.ece_quantile_10,
            "gate_alert_rates": (
                dict(self.gate_alert_rates) if self.gate_alert_rates is not None else None
            ),
            "label_lag_days": self.label_lag_days,
            "mean_predicted_prob": self.mean_predicted_prob,
            "month": self.month,
            "month_end_brt": self.month_end_brt,
            "month_label": self.month_label,
            "month_start_brt": self.month_start_brt,
            "operated_count": self.operated_count,
            "prior_shift_y_sev60": (
                self.prior_shift_y_sev60.to_dict() if self.prior_shift_y_sev60 is not None else None
            ),
            "reconciled_severity": (
                self.reconciled_severity.value if self.reconciled_severity is not None else None
            ),
            "reconciliation_available_brt": self.reconciliation_available_brt,
            "reconciliation_available_utc": self.reconciliation_available_utc,
            "scheduled_count": self.scheduled_count,
            "status": self.status.value,
            "y_del15_prevalence": self.y_del15_prevalence,
            "y_sev45_prevalence": self.y_sev45_prevalence,
            "year": self.year,
        }


def reconcile_monthly_cohort_as_of(
    *,
    year: int,
    month: int,
    as_of_utc: datetime,
    policy: DriftMonitoringPolicy,
    ref_positives: int,
    ref_total: int,
    ref_cancellation_rate: float | None,
    scheduled_count: int,
    cancelled_count: int,
    y_sev60: npt.NDArray[np.int8],
    y_sev45: npt.NDArray[np.int8] | None = None,
    y_del15: npt.NDArray[np.int8] | None = None,
    pred_probs: npt.NDArray[np.float64] | None = None,
    causal_prior_prevalence: float | None = None,
    threshold_policy: VersionedThresholdPolicy | None = None,
) -> DelayedMonthlyReconciliationRecord:
    """Reconcile one monthly BRT cohort strictly respecting the ~27-day ANAC label lag.

    When ``as_of_utc < reconciliation_available_utc``, **zero** realized outcome
    or cancellation labels are read or reported (every delayed field is ``None``).
    """
    as_of = ensure_utc_datetime(as_of_utc, field_name="as_of_utc")
    month_start_utc, month_end_utc = compute_brt_month_bounds_utc(year, month)
    avail_utc = compute_monthly_reconciliation_available_utc(
        year,
        month,
        label_lag=policy.label_lag,
    )
    status = classify_reconciliation_status(avail_utc, as_of_utc=as_of)
    days_until = max(0.0, (avail_utc - as_of).total_seconds() / 86400.0)

    mean_pred: float | None = None
    gate_rates: dict[str, float] | None = None
    if pred_probs is not None and pred_probs.size > 0:
        mean_pred = float(np.mean(pred_probs))
        if threshold_policy is not None:
            gate_rates = {
                level.value: float(
                    np.mean(pred_probs >= threshold_policy.for_criticality(level).threshold)
                )
                for level in CRITICALITY_ORDER
            }

    if status is ReconciliationStatus.PENDING_LABEL_LAG:
        return DelayedMonthlyReconciliationRecord(
            month_label=_month_label(year, month),
            year=year,
            month=month,
            month_start_brt=_format_brt_date(month_start_utc),
            month_end_brt=_format_brt_date(month_end_utc),
            covariate_score_available_brt=_format_brt_date(month_end_utc),
            reconciliation_available_utc=avail_utc.isoformat(),
            reconciliation_available_brt=_format_brt_date(avail_utc),
            as_of_utc=as_of.isoformat(),
            as_of_brt=_format_brt_iso(as_of),
            label_lag_days=policy.anac_label_lag_days,
            status=status,
            days_until_reconciliation=days_until,
            scheduled_count=scheduled_count,
            mean_predicted_prob=mean_pred,
            gate_alert_rates=gate_rates,
            operated_count=None,
            cancelled_count=None,
            cancellation_rate=None,
            cancellation_rate_delta=None,
            cancellation_severity=None,
            prior_shift_y_sev60=None,
            y_sev45_prevalence=None,
            y_del15_prevalence=None,
            calibration_bias=None,
            ece_quantile_10=None,
            brier=None,
            bss_causal_prior=None,
            calibration_severity=None,
            reconciled_severity=None,
        )

    operated_count = int(y_sev60.size)
    prior_shift = compute_prior_shift_from_counts(
        ref_positives=ref_positives,
        ref_total=ref_total,
        cur_positives=int(np.sum(y_sev60 == 1)),
        cur_total=operated_count,
        threshold_config=policy.prior_shift,
    )
    y45_prev = float(np.mean(y_sev45)) if (y_sev45 is not None and y_sev45.size > 0) else None
    y15_prev = float(np.mean(y_del15)) if (y_del15 is not None and y_del15.size > 0) else None

    cancel_rate = float(cancelled_count) / float(scheduled_count) if scheduled_count > 0 else None
    cancel_delta = (
        (cancel_rate - ref_cancellation_rate)
        if (cancel_rate is not None and ref_cancellation_rate is not None)
        else None
    )
    cancel_sev = (
        policy.cancellation_rate_delta.classify(cancel_delta, use_abs=True)
        if cancel_delta is not None
        else DriftSeverity.OK
    )

    cal_bias: float | None = None
    ece_q10: float | None = None
    brier_val: float | None = None
    bss_val: float | None = None
    cal_sev: DriftSeverity | None = None
    if pred_probs is not None and pred_probs.size == operated_count and operated_count > 0:
        cal_bias = float(np.mean(pred_probs)) - prior_shift.cur_prevalence
        ece_q10 = expected_calibration_error(
            y_sev60,
            pred_probs,
            n_bins=DEFAULT_ECE_N_BINS,
            strategy="quantile",
        )
        brier_val = brier_score(y_sev60, pred_probs)
        ref_prev = (
            causal_prior_prevalence
            if causal_prior_prevalence is not None
            else prior_shift.ref_prevalence
        )
        if 0.0 < ref_prev < 1.0:
            bss_val = brier_skill_score(y_sev60, pred_probs, reference_prevalence=ref_prev)
        cal_sev = max_drift_severity(
            policy.calibration_bias.classify(cal_bias, use_abs=True),
            policy.calibration_ece_q10.classify(ece_q10),
        )

    reconciled_sev = max_drift_severity(
        prior_shift.severity,
        cancel_sev,
        cal_sev if cal_sev is not None else DriftSeverity.OK,
    )

    return DelayedMonthlyReconciliationRecord(
        month_label=_month_label(year, month),
        year=year,
        month=month,
        month_start_brt=_format_brt_date(month_start_utc),
        month_end_brt=_format_brt_date(month_end_utc),
        covariate_score_available_brt=_format_brt_date(month_end_utc),
        reconciliation_available_utc=avail_utc.isoformat(),
        reconciliation_available_brt=_format_brt_date(avail_utc),
        as_of_utc=as_of.isoformat(),
        as_of_brt=_format_brt_iso(as_of),
        label_lag_days=policy.anac_label_lag_days,
        status=status,
        days_until_reconciliation=0.0,
        scheduled_count=scheduled_count,
        mean_predicted_prob=mean_pred,
        gate_alert_rates=gate_rates,
        operated_count=operated_count,
        cancelled_count=cancelled_count,
        cancellation_rate=cancel_rate,
        cancellation_rate_delta=cancel_delta,
        cancellation_severity=cancel_sev,
        prior_shift_y_sev60=prior_shift,
        y_sev45_prevalence=y45_prev,
        y_del15_prevalence=y15_prev,
        calibration_bias=cal_bias,
        ece_quantile_10=ece_q10,
        brier=brier_val,
        bss_causal_prior=bss_val,
        calibration_severity=cal_sev,
        reconciled_severity=reconciled_sev,
    )


@dataclass(frozen=True)
class RollingFlightReconciliationSummary:
    """Rolling per-flight 27-day label-lag reconciliation summary at ``as_of_utc``."""

    as_of_utc: str
    as_of_brt: str
    label_lag_days: int
    observed_flights_count: int
    reconciled_flights_count: int
    pending_label_lag_count: int
    pending_share: float
    reconciled_max_arr_act_utc: str | None
    earliest_pending_available_utc: str | None
    prior_shift_reconciled: PriorShiftResult | None
    calibration_bias_reconciled: float | None
    ece_quantile_10_reconciled: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of_brt": self.as_of_brt,
            "as_of_utc": self.as_of_utc,
            "calibration_bias_reconciled": self.calibration_bias_reconciled,
            "earliest_pending_available_utc": self.earliest_pending_available_utc,
            "ece_quantile_10_reconciled": self.ece_quantile_10_reconciled,
            "label_lag_days": self.label_lag_days,
            "observed_flights_count": self.observed_flights_count,
            "pending_label_lag_count": self.pending_label_lag_count,
            "pending_share": self.pending_share,
            "prior_shift_reconciled": (
                self.prior_shift_reconciled.to_dict()
                if self.prior_shift_reconciled is not None
                else None
            ),
            "reconciled_flights_count": self.reconciled_flights_count,
            "reconciled_max_arr_act_utc": self.reconciled_max_arr_act_utc,
        }


def reconcile_flights_as_of(
    flights_df: pl.DataFrame,
    *,
    as_of_utc: datetime,
    policy: DriftMonitoringPolicy,
    ref_positives: int,
    ref_total: int,
    label_col: str = "y_sev60",
    pred_col: str | None = None,
) -> RollingFlightReconciliationSummary:
    """Reconcile individual flights under rolling ``max(dep_sched, arr_act) + 27d <= as_of_utc``.

    Flights scheduled at or before ``as_of_utc`` whose label availability
    timestamp exceeds ``as_of_utc`` are strictly masked as ``pending_label_lag``;
    their labels are never read.
    """
    as_of = ensure_utc_datetime(as_of_utc, field_name="as_of_utc")
    required = ["dep_sched_utc", "arr_act_utc", label_col]
    if pred_col is not None:
        required.append(pred_col)
    missing = [c for c in required if c not in flights_df.columns]
    if missing:
        raise InvalidSnapshotError(
            "Rolling reconciliation DataFrame missing column(s): " + ", ".join(missing)
        )

    observed = flights_df.filter(pl.col("dep_sched_utc") <= _utc_lit(as_of))
    observed_count = observed.height
    if observed_count == 0:
        return RollingFlightReconciliationSummary(
            as_of_utc=as_of.isoformat(),
            as_of_brt=_format_brt_iso(as_of),
            label_lag_days=policy.anac_label_lag_days,
            observed_flights_count=0,
            reconciled_flights_count=0,
            pending_label_lag_count=0,
            pending_share=0.0,
            reconciled_max_arr_act_utc=None,
            earliest_pending_available_utc=None,
            prior_shift_reconciled=None,
            calibration_bias_reconciled=None,
            ece_quantile_10_reconciled=None,
        )

    lag_duration = pl.duration(days=policy.anac_label_lag_days)
    with_avail = observed.with_columns(
        (pl.max_horizontal("dep_sched_utc", "arr_act_utc") + lag_duration).alias(
            "_label_available_utc"
        )
    )
    reconciled_df = with_avail.filter(pl.col("_label_available_utc") <= _utc_lit(as_of))
    pending_df = with_avail.filter(pl.col("_label_available_utc") > _utc_lit(as_of))

    rec_count = reconciled_df.height
    pend_count = pending_df.height
    pend_share = float(pend_count) / float(observed_count)

    max_arr_raw = reconciled_df["arr_act_utc"].max() if rec_count > 0 else None
    max_arr_iso = (
        ensure_utc_datetime(max_arr_raw).isoformat() if isinstance(max_arr_raw, datetime) else None
    )
    min_pend_raw = pending_df["_label_available_utc"].min() if pend_count > 0 else None
    min_pend_iso = (
        ensure_utc_datetime(min_pend_raw).isoformat()
        if isinstance(min_pend_raw, datetime)
        else None
    )

    prior_res: PriorShiftResult | None = None
    cal_bias: float | None = None
    ece_q10: float | None = None
    if rec_count > 0:
        y_rec = _to_binary_int_array(reconciled_df[label_col])
        prior_res = compute_prior_shift_from_counts(
            ref_positives=ref_positives,
            ref_total=ref_total,
            cur_positives=int(np.sum(y_rec == 1)),
            cur_total=rec_count,
            threshold_config=policy.prior_shift,
        )
        if pred_col is not None:
            p_rec = reconciled_df[pred_col].cast(pl.Float64).to_numpy()
            p_arr = np.asarray(p_rec, dtype=np.float64)
            cal_bias = float(np.mean(p_arr)) - prior_res.cur_prevalence
            ece_q10 = expected_calibration_error(
                y_rec,
                p_arr,
                n_bins=DEFAULT_ECE_N_BINS,
                strategy="quantile",
            )

    return RollingFlightReconciliationSummary(
        as_of_utc=as_of.isoformat(),
        as_of_brt=_format_brt_iso(as_of),
        label_lag_days=policy.anac_label_lag_days,
        observed_flights_count=observed_count,
        reconciled_flights_count=rec_count,
        pending_label_lag_count=pend_count,
        pending_share=pend_share,
        reconciled_max_arr_act_utc=max_arr_iso,
        earliest_pending_available_utc=min_pend_iso,
        prior_shift_reconciled=prior_res,
        calibration_bias_reconciled=cal_bias,
        ece_quantile_10_reconciled=ece_q10,
    )


def _add_brt_year_month(df: pl.DataFrame) -> pl.DataFrame:
    brt_dt = pl.col("dep_sched_utc") + pl.duration(
        hours=int(BRT_UTC_OFFSET.total_seconds() // 3600)
    )
    return df.with_columns(
        brt_dt.dt.year().cast(pl.Int32).alias("_brt_year"),
        brt_dt.dt.month().cast(pl.Int8).alias("_brt_month"),
        brt_dt.dt.strftime("%Y-%m").alias("_brt_ym"),
    )


def _validate_zero_holdout_dataframe(df: pl.DataFrame, *, name: str) -> None:
    if "dep_sched_utc" not in df.columns:
        raise InvalidSnapshotError(f"{name} is missing required column 'dep_sched_utc'.")
    dep_dtype = df.schema["dep_sched_utc"]
    if not isinstance(dep_dtype, pl.Datetime) or dep_dtype.time_zone != "UTC":
        raise InvalidSnapshotError(
            f"{name}.dep_sched_utc must be Datetime(_, 'UTC'); got {dep_dtype!r}."
        )
    if df["dep_sched_utc"].null_count() > 0:
        raise SplitLeakageError(f"{name} contains null dep_sched_utc timestamps.")
    holdout_rows = df.filter(pl.col("dep_sched_utc") >= _utc_lit(HOLDOUT_START_UTC)).height
    if holdout_rows > 0:
        raise SplitLeakageError(
            f"Drift governance input {name!r} contains {holdout_rows} 2026+ holdout row(s); "
            "M1-15 drift governance is strictly confined to 2023-2025 development data."
        )
    pre_rows = df.filter(pl.col("dep_sched_utc") < _utc_lit(TRAIN_START_UTC)).height
    if pre_rows > 0:
        raise SplitLeakageError(
            f"Drift governance input {name!r} contains {pre_rows} pre-2023 out-of-scope row(s)."
        )


def analyze_sbpa_closure_2024(
    dev_joined_df: pl.DataFrame,
    scheduled_dev_df: pl.DataFrame,
    *,
    policy: DriftMonitoringPolicy,
) -> dict[str, Any]:
    """Analyze the Salgado Filho (`SBPA`) May-Oct/2024 flood closure (governance report only)."""
    _validate_zero_holdout_dataframe(dev_joined_df, name="sbpa_dev_joined")
    _validate_zero_holdout_dataframe(scheduled_dev_df, name="sbpa_scheduled_dev")

    clean_m = _add_brt_year_month(dev_joined_df)
    sched_m = _add_brt_year_month(scheduled_dev_df)

    has_metar_col = "metar_missing" in clean_m.columns
    sbpa_clean_mask = (pl.col("origin_icao") == SBPA_CLOSURE_ICAO) | (
        pl.col("dest_icao") == SBPA_CLOSURE_ICAO
    )
    sbpa_sched_mask = (pl.col("origin_icao") == SBPA_CLOSURE_ICAO) | (
        pl.col("dest_icao") == SBPA_CLOSURE_ICAO
    )

    # Pre-aggregate monthly national and SBPA statistics.
    nat_sched_by_ym = {
        str(r[0]): (int(r[1]), int(r[2]))
        for r in sched_m.group_by("_brt_ym")
        .agg(pl.len().alias("sched"), pl.col("is_cancelled").cast(pl.Int64).sum().alias("canc"))
        .iter_rows()
    }
    sbpa_sched_by_ym = {
        str(r[0]): (int(r[1]), int(r[2]))
        for r in sched_m.filter(sbpa_sched_mask)
        .group_by("_brt_ym")
        .agg(pl.len().alias("sched"), pl.col("is_cancelled").cast(pl.Int64).sum().alias("canc"))
        .iter_rows()
    }

    nat_clean_by_ym = {
        str(r[0]): int(r[1])
        for r in clean_m.group_by("_brt_ym").agg(pl.len().alias("n")).iter_rows()
    }
    clean_agg_exprs = [
        pl.len().alias("operated"),
        pl.col("y_sev60").cast(pl.Int64).sum().alias("sev60_pos"),
    ]
    if has_metar_col:
        clean_agg_exprs.append(pl.col("metar_missing").cast(pl.Float64).mean().alias("metar_miss"))

    sbpa_clean_by_ym: dict[str, tuple[int, int, float | None]] = {}
    for row in clean_m.filter(sbpa_clean_mask).group_by("_brt_ym").agg(clean_agg_exprs).iter_rows():
        ym = str(row[0])
        op = int(row[1])
        pos = int(row[2])
        mm = float(row[3]) if (has_metar_col and row[3] is not None) else None
        sbpa_clean_by_ym[ym] = (op, pos, mm)

    monthly_2024: list[dict[str, Any]] = []
    event_months = {f"2024-{m:02d}" for m in range(5, 11)}
    baseline_months = {f"2023-{m:02d}" for m in range(5, 11)}

    for month in range(1, 13):
        ym_2024 = _month_label(2024, month)
        ym_2023 = _month_label(2023, month)

        sched_24, canc_24 = sbpa_sched_by_ym.get(ym_2024, (0, 0))
        sched_23, canc_23 = sbpa_sched_by_ym.get(ym_2023, (0, 0))
        op_24, pos_24, mm_24 = sbpa_clean_by_ym.get(ym_2024, (0, 0, None))
        op_23, _pos_23, _mm_23 = sbpa_clean_by_ym.get(ym_2023, (0, 0, None))

        nat_sched_24 = nat_sched_by_ym.get(ym_2024, (0, 0))[0]
        nat_op_24 = nat_clean_by_ym.get(ym_2024, 0)

        cancel_rate_24 = float(canc_24) / float(sched_24) if sched_24 > 0 else None
        cancel_rate_23 = float(canc_23) / float(sched_23) if sched_23 > 0 else None
        cancel_delta = (
            (cancel_rate_24 - cancel_rate_23)
            if (cancel_rate_24 is not None and cancel_rate_23 is not None)
            else None
        )
        op_vol_chg = (float(op_24 - op_23) / float(op_23)) if op_23 > 0 else None
        sched_vol_chg = (float(sched_24 - sched_23) / float(sched_23)) if sched_23 > 0 else None
        shock_sev = policy.entity_shock.classify(
            volume_change_pct=op_vol_chg,
            cancel_rate_delta=cancel_delta,
        )

        monthly_2024.append(
            {
                "baseline_2023_cancellation_rate": cancel_rate_23,
                "baseline_2023_operated_flights": op_23,
                "baseline_2023_scheduled_flights": sched_23,
                "cancellation_rate": cancel_rate_24,
                "cancellation_rate_delta_vs_2023": cancel_delta,
                "cancelled_flights": canc_24,
                "in_closure_window": ym_2024 in event_months,
                "metar_missing_rate": mm_24,
                "month_label": ym_2024,
                "national_operated_share": (
                    float(op_24) / float(nat_op_24) if nat_op_24 > 0 else 0.0
                ),
                "national_scheduled_share": (
                    float(sched_24) / float(nat_sched_24) if nat_sched_24 > 0 else 0.0
                ),
                "operated_flights": op_24,
                "operated_volume_change_pct_vs_2023": op_vol_chg,
                "scheduled_flights": sched_24,
                "scheduled_volume_change_pct_vs_2023": sched_vol_chg,
                "shock_severity": shock_sev.value,
                "y_sev60_positives": pos_24,
                "y_sev60_rate": (float(pos_24) / float(op_24)) if op_24 > 0 else None,
            }
        )

    # Event window (May-Oct/2024) vs same-season baseline (May-Oct/2023) aggregates.
    ev_sched = sum(sbpa_sched_by_ym.get(ym, (0, 0))[0] for ym in event_months)
    ev_canc = sum(sbpa_sched_by_ym.get(ym, (0, 0))[1] for ym in event_months)
    ev_op = sum(sbpa_clean_by_ym.get(ym, (0, 0, None))[0] for ym in event_months)
    ev_pos = sum(sbpa_clean_by_ym.get(ym, (0, 0, None))[1] for ym in event_months)

    base_sched = sum(sbpa_sched_by_ym.get(ym, (0, 0))[0] for ym in baseline_months)
    base_canc = sum(sbpa_sched_by_ym.get(ym, (0, 0))[1] for ym in baseline_months)
    base_op = sum(sbpa_clean_by_ym.get(ym, (0, 0, None))[0] for ym in baseline_months)
    base_pos = sum(sbpa_clean_by_ym.get(ym, (0, 0, None))[1] for ym in baseline_months)

    ev_cancel_rate = float(ev_canc) / float(ev_sched) if ev_sched > 0 else None
    base_cancel_rate = float(base_canc) / float(base_sched) if base_sched > 0 else None
    ev_cancel_delta = (
        (ev_cancel_rate - base_cancel_rate)
        if (ev_cancel_rate is not None and base_cancel_rate is not None)
        else None
    )
    ev_op_chg = (float(ev_op - base_op) / float(base_op)) if base_op > 0 else None
    ev_sched_chg = (float(ev_sched - base_sched) / float(base_sched)) if base_sched > 0 else None

    # Regional diversion spillover: SBCO (Canoas), SBCX (Caxias do Sul), SBFL (Florianopolis).
    diversion_summary: dict[str, dict[str, Any]] = {}
    for airport in SBPA_DIVERSION_AIRPORTS:
        ap_mask = (pl.col("origin_icao") == airport) | (pl.col("dest_icao") == airport)
        ap_sched_ev = sched_m.filter(ap_mask & pl.col("_brt_ym").is_in(list(event_months)))
        ap_sched_base = sched_m.filter(ap_mask & pl.col("_brt_ym").is_in(list(baseline_months)))
        ap_clean_ev = clean_m.filter(ap_mask & pl.col("_brt_ym").is_in(list(event_months)))
        ap_clean_base = clean_m.filter(ap_mask & pl.col("_brt_ym").is_in(list(baseline_months)))

        s_ev = ap_sched_ev.height
        s_base = ap_sched_base.height
        c_ev = int(ap_sched_ev["is_cancelled"].cast(pl.Int64).sum()) if s_ev > 0 else 0
        o_ev = ap_clean_ev.height
        o_base = ap_clean_base.height
        diversion_summary[airport] = {
            "baseline_2023_may_oct_operated": o_base,
            "baseline_2023_may_oct_scheduled": s_base,
            "event_2024_may_oct_cancellation_rate": (float(c_ev) / float(s_ev))
            if s_ev > 0
            else None,
            "event_2024_may_oct_operated": o_ev,
            "event_2024_may_oct_scheduled": s_ev,
            "operated_volume_change_abs": o_ev - o_base,
            "operated_volume_change_pct": (
                float(o_ev - o_base) / float(o_base) if o_base > 0 else None
            ),
            "scheduled_volume_change_abs": s_ev - s_base,
            "scheduled_volume_change_pct": (
                float(s_ev - s_base) / float(s_base) if s_base > 0 else None
            ),
        }

    # Categorical origin/dest PSI specifically during May-Oct/2024 vs May-Oct/2023.
    clean_base_season = clean_m.filter(pl.col("_brt_ym").is_in(list(baseline_months)))
    clean_ev_season = clean_m.filter(pl.col("_brt_ym").is_in(list(event_months)))
    origin_psi = (
        compute_categorical_psi(
            clean_base_season["origin_icao"],
            clean_ev_season["origin_icao"],
            eps=policy.psi_epsilon,
        ).psi
        if (clean_base_season.height > 0 and clean_ev_season.height > 0)
        else None
    )
    dest_psi = (
        compute_categorical_psi(
            clean_base_season["dest_icao"],
            clean_ev_season["dest_icao"],
            eps=policy.psi_epsilon,
        ).psi
        if (clean_base_season.height > 0 and clean_ev_season.height > 0)
        else None
    )

    return {
        "airport_icao": SBPA_CLOSURE_ICAO,
        "airport_name": "Salgado Filho International Airport (Porto Alegre, RS)",
        "baseline_window": "2023-05..2023-10",
        "diversion_airports": diversion_summary,
        "event_id": "sbpa_closure_2024",
        "event_summary": {
            "baseline_cancellation_rate": base_cancel_rate,
            "baseline_cancelled_flights": base_canc,
            "baseline_operated_flights": base_op,
            "baseline_scheduled_flights": base_sched,
            "baseline_y_sev60_rate": (float(base_pos) / float(base_op)) if base_op > 0 else None,
            "cancellation_rate_delta": ev_cancel_delta,
            "dest_icao_season_psi": dest_psi,
            "event_cancellation_rate": ev_cancel_rate,
            "event_cancelled_flights": ev_canc,
            "event_operated_flights": ev_op,
            "event_scheduled_flights": ev_sched,
            "event_y_sev60_rate": (float(ev_pos) / float(ev_op)) if ev_op > 0 else None,
            "operated_volume_change_pct": ev_op_chg,
            "origin_icao_season_psi": origin_psi,
            "scheduled_volume_change_pct": ev_sched_chg,
            "shock_severity": policy.entity_shock.classify(
                volume_change_pct=ev_op_chg,
                cancel_rate_delta=ev_cancel_delta,
            ).value,
        },
        "event_window": f"{SBPA_CLOSURE_START_MONTH}..{SBPA_CLOSURE_END_MONTH}",
        "excluded_from_replay_simulator": True,
        "governance_report_only": True,
        "monthly_2024": monthly_2024,
    }


def analyze_ptb_suspension_2025(
    dev_joined_df: pl.DataFrame,
    scheduled_dev_df: pl.DataFrame,
    *,
    policy: DriftMonitoringPolicy,
) -> dict[str, Any]:
    """Analyze Voepass (`PTB`) Mar-Jun/2025 suspension & revocation (governance report only)."""
    _validate_zero_holdout_dataframe(dev_joined_df, name="ptb_dev_joined")
    _validate_zero_holdout_dataframe(scheduled_dev_df, name="ptb_scheduled_dev")

    clean_m = _add_brt_year_month(dev_joined_df)
    sched_m = _add_brt_year_month(scheduled_dev_df)

    ptb_mask = pl.col("airline_icao") == PTB_SUSPENSION_AIRLINE_ICAO

    nat_sched_by_ym = {
        str(r[0]): (int(r[1]), int(r[2]))
        for r in sched_m.group_by("_brt_ym")
        .agg(pl.len().alias("sched"), pl.col("is_cancelled").cast(pl.Int64).sum().alias("canc"))
        .iter_rows()
    }
    ptb_sched_by_ym = {
        str(r[0]): (int(r[1]), int(r[2]))
        for r in sched_m.filter(ptb_mask)
        .group_by("_brt_ym")
        .agg(pl.len().alias("sched"), pl.col("is_cancelled").cast(pl.Int64).sum().alias("canc"))
        .iter_rows()
    }
    nat_clean_by_ym = {
        str(r[0]): (int(r[1]), int(r[2]))
        for r in clean_m.group_by("_brt_ym")
        .agg(pl.len().alias("n"), pl.col("y_sev60").cast(pl.Int64).sum().alias("pos"))
        .iter_rows()
    }
    ptb_clean_by_ym = {
        str(r[0]): (int(r[1]), int(r[2]))
        for r in clean_m.filter(ptb_mask)
        .group_by("_brt_ym")
        .agg(pl.len().alias("n"), pl.col("y_sev60").cast(pl.Int64).sum().alias("pos"))
        .iter_rows()
    }

    event_months = {f"2025-{m:02d}" for m in range(3, 7)}
    baseline_months = {f"2024-{m:02d}" for m in range(3, 7)}
    post_revocation_months = {f"2025-{m:02d}" for m in range(7, 13)}

    monthly_2024_2025: list[dict[str, Any]] = []
    for year, month in MONITORING_MONTHS_2024_2025:
        ym = _month_label(year, month)
        prev_ym = _month_label(year - 1, month)
        sched_cur, canc_cur = ptb_sched_by_ym.get(ym, (0, 0))
        sched_prev, canc_prev = ptb_sched_by_ym.get(prev_ym, (0, 0))
        op_cur, pos_cur = ptb_clean_by_ym.get(ym, (0, 0))
        op_prev, _ = ptb_clean_by_ym.get(prev_ym, (0, 0))
        nat_sched = nat_sched_by_ym.get(ym, (0, 0))[0]
        nat_op = nat_clean_by_ym.get(ym, (0, 0))[0]

        cancel_cur = float(canc_cur) / float(sched_cur) if sched_cur > 0 else None
        cancel_prev = float(canc_prev) / float(sched_prev) if sched_prev > 0 else None
        cancel_delta = (
            (cancel_cur - cancel_prev)
            if (cancel_cur is not None and cancel_prev is not None)
            else None
        )
        op_vol_chg = (float(op_cur - op_prev) / float(op_prev)) if op_prev > 0 else None
        sched_vol_chg = (
            (float(sched_cur - sched_prev) / float(sched_prev)) if sched_prev > 0 else None
        )
        shock_sev = policy.entity_shock.classify(
            volume_change_pct=op_vol_chg,
            cancel_rate_delta=cancel_delta,
        )

        monthly_2024_2025.append(
            {
                "cancellation_rate": cancel_cur,
                "cancellation_rate_delta_yoy": cancel_delta,
                "cancelled_flights": canc_cur,
                "in_post_revocation_window": ym in post_revocation_months,
                "in_suspension_window": ym in event_months,
                "month_label": ym,
                "national_operated_share": float(op_cur) / float(nat_op) if nat_op > 0 else 0.0,
                "national_scheduled_share": (
                    float(sched_cur) / float(nat_sched) if nat_sched > 0 else 0.0
                ),
                "operated_flights": op_cur,
                "operated_volume_change_pct_yoy": op_vol_chg,
                "scheduled_flights": sched_cur,
                "scheduled_volume_change_pct_yoy": sched_vol_chg,
                "shock_severity": shock_sev.value,
                "y_sev60_positives": pos_cur,
                "y_sev60_rate": (float(pos_cur) / float(op_cur)) if op_cur > 0 else None,
            }
        )

    ev_sched = sum(ptb_sched_by_ym.get(ym, (0, 0))[0] for ym in event_months)
    ev_canc = sum(ptb_sched_by_ym.get(ym, (0, 0))[1] for ym in event_months)
    ev_op = sum(ptb_clean_by_ym.get(ym, (0, 0))[0] for ym in event_months)
    ev_pos = sum(ptb_clean_by_ym.get(ym, (0, 0))[1] for ym in event_months)

    base_sched = sum(ptb_sched_by_ym.get(ym, (0, 0))[0] for ym in baseline_months)
    base_canc = sum(ptb_sched_by_ym.get(ym, (0, 0))[1] for ym in baseline_months)
    base_op = sum(ptb_clean_by_ym.get(ym, (0, 0))[0] for ym in baseline_months)
    base_pos = sum(ptb_clean_by_ym.get(ym, (0, 0))[1] for ym in baseline_months)

    h2_sched = sum(ptb_sched_by_ym.get(ym, (0, 0))[0] for ym in post_revocation_months)
    h2_op = sum(ptb_clean_by_ym.get(ym, (0, 0))[0] for ym in post_revocation_months)

    ev_cancel_rate = float(ev_canc) / float(ev_sched) if ev_sched > 0 else None
    base_cancel_rate = float(base_canc) / float(base_sched) if base_sched > 0 else None
    ev_cancel_delta = (
        (ev_cancel_rate - base_cancel_rate)
        if (ev_cancel_rate is not None and base_cancel_rate is not None)
        else None
    )
    ev_op_chg = (float(ev_op - base_op) / float(base_op)) if base_op > 0 else None
    ev_sched_chg = (float(ev_sched - base_sched) / float(base_sched)) if base_sched > 0 else None

    # Prior-shift decomposition: 2023-2024 vs 2025 with vs without PTB.
    dev_2324 = clean_m.filter(pl.col("_brt_year").is_in([2023, 2024]))
    dev_2025 = clean_m.filter(pl.col("_brt_year") == 2025)

    def _rate_and_counts(df_slice: pl.DataFrame) -> dict[str, Any]:
        n = df_slice.height
        pos = int(df_slice["y_sev60"].cast(pl.Int64).sum()) if n > 0 else 0
        return {
            "operated_flights": n,
            "y_sev60_positives": pos,
            "y_sev60_rate": (float(pos) / float(n)) if n > 0 else None,
        }

    all_2324 = _rate_and_counts(dev_2324)
    ex_ptb_2324 = _rate_and_counts(dev_2324.filter(~ptb_mask))
    ptb_only_2324 = _rate_and_counts(dev_2324.filter(ptb_mask))
    all_2025 = _rate_and_counts(dev_2025)
    ex_ptb_2025 = _rate_and_counts(dev_2025.filter(~ptb_mask))
    ptb_only_2025 = _rate_and_counts(dev_2025.filter(ptb_mask))

    total_shift_pp = (
        (float(all_2025["y_sev60_rate"]) - float(all_2324["y_sev60_rate"])) * 100.0
        if (all_2025["y_sev60_rate"] is not None and all_2324["y_sev60_rate"] is not None)
        else None
    )
    ex_ptb_shift_pp = (
        (float(ex_ptb_2025["y_sev60_rate"]) - float(ex_ptb_2324["y_sev60_rate"])) * 100.0
        if (ex_ptb_2025["y_sev60_rate"] is not None and ex_ptb_2324["y_sev60_rate"] is not None)
        else None
    )
    ptb_composition_pp = (
        (total_shift_pp - ex_ptb_shift_pp)
        if (total_shift_pp is not None and ex_ptb_shift_pp is not None)
        else None
    )

    # Airline & equipment categorical PSI during Mar-Jun/2025 vs Mar-Jun/2024.
    clean_base_season = clean_m.filter(pl.col("_brt_ym").is_in(list(baseline_months)))
    clean_ev_season = clean_m.filter(pl.col("_brt_ym").is_in(list(event_months)))
    airline_psi = (
        compute_categorical_psi(
            clean_base_season["airline_icao"],
            clean_ev_season["airline_icao"],
            eps=policy.psi_epsilon,
        ).psi
        if (clean_base_season.height > 0 and clean_ev_season.height > 0)
        else None
    )
    equipment_psi = (
        compute_categorical_psi(
            clean_base_season["equipment_model"],
            clean_ev_season["equipment_model"],
            eps=policy.psi_epsilon,
        ).psi
        if (clean_base_season.height > 0 and clean_ev_season.height > 0)
        else None
    )

    # Top PTB equipment models in pre-suspension baseline (2024).
    ptb_2024 = clean_m.filter(ptb_mask & (pl.col("_brt_year") == 2024))
    ptb_equip_breakdown: list[dict[str, Any]] = []
    if ptb_2024.height > 0:
        eq_df = (
            ptb_2024.group_by("equipment_model")
            .len()
            .sort(["len", "equipment_model"], descending=[True, False])
            .head(5)
        )
        for eq_name, eq_cnt in eq_df.iter_rows():
            ptb_equip_breakdown.append(
                {
                    "equipment_model": str(eq_name),
                    "operated_flights_2024": int(eq_cnt),
                    "share_of_ptb_2024": float(eq_cnt) / float(ptb_2024.height),
                }
            )

    march_2025_avail = compute_monthly_reconciliation_available_utc(
        2025,
        3,
        label_lag=policy.label_lag,
    )

    return {
        "airline_icao": PTB_SUSPENSION_AIRLINE_ICAO,
        "airline_name": "Voepass Linhas Aereas (Passaredo)",
        "baseline_window": "2024-03..2024-06",
        "event_id": "ptb_suspension_2025",
        "event_summary": {
            "airline_icao_season_psi": airline_psi,
            "baseline_cancellation_rate": base_cancel_rate,
            "baseline_cancelled_flights": base_canc,
            "baseline_operated_flights": base_op,
            "baseline_scheduled_flights": base_sched,
            "baseline_y_sev60_rate": (float(base_pos) / float(base_op)) if base_op > 0 else None,
            "cancellation_rate_delta": ev_cancel_delta,
            "equipment_model_season_psi": equipment_psi,
            "event_cancellation_rate": ev_cancel_rate,
            "event_cancelled_flights": ev_canc,
            "event_operated_flights": ev_op,
            "event_scheduled_flights": ev_sched,
            "event_y_sev60_rate": (float(ev_pos) / float(ev_op)) if ev_op > 0 else None,
            "h2_2025_post_revocation_operated_flights": h2_op,
            "h2_2025_post_revocation_scheduled_flights": h2_sched,
            "operated_volume_change_pct": ev_op_chg,
            "scheduled_volume_change_pct": ev_sched_chg,
            "shock_severity": policy.entity_shock.classify(
                volume_change_pct=ev_op_chg,
                cancel_rate_delta=ev_cancel_delta,
            ).value,
        },
        "event_window": f"{PTB_SUSPENSION_START_MONTH}..{PTB_SUSPENSION_END_MONTH}",
        "excluded_from_replay_simulator": True,
        "governance_report_only": True,
        "label_lag_visibility_timeline": {
            "anac_label_lag_days": policy.anac_label_lag_days,
            "immediate_covariate_detection_brt": "2025-03-11..2025-04-01",
            "march_2025_authoritative_reconciliation_brt": _format_brt_date(march_2025_avail),
            "march_2025_authoritative_reconciliation_utc": march_2025_avail.isoformat(),
            "operational_note": (
                "Scheduled-volume drop and airline_icao/equipment_model PSI trigger immediately "
                "(0-day lag) upon suspension; authoritative ANAC cancellation rates and y_sev60 "
                "outcomes for 2025-03 reconcile 27 days after month close."
            ),
        },
        "monthly_2024_2025": monthly_2024_2025,
        "prior_shift_decomposition_2023_2024_vs_2025": {
            "all_2023_2024": all_2324,
            "all_2025": all_2025,
            "ex_ptb_2023_2024": ex_ptb_2324,
            "ex_ptb_2025": ex_ptb_2025,
            "ex_ptb_shift_pp": ex_ptb_shift_pp,
            "ptb_composition_contribution_pp": ptb_composition_pp,
            "ptb_only_2023_2024": ptb_only_2324,
            "ptb_only_2025": ptb_only_2025,
            "total_national_shift_pp": total_shift_pp,
        },
        "ptb_2024_equipment_footprint": ptb_equip_breakdown,
    }


def _evaluate_score_drift_pair(
    ref_probs: npt.NDArray[np.float64],
    cur_probs: npt.NDArray[np.float64],
    *,
    policy: DriftMonitoringPolicy,
) -> dict[str, Any]:
    psi_res = compute_numeric_psi(
        ref_probs,
        cur_probs,
        n_bins=policy.psi_n_bins,
        eps=policy.psi_epsilon,
    )
    ks_res = compute_ks_two_sample(ref_probs, cur_probs)
    psi_sev = policy.score_psi.classify(psi_res.psi)
    ks_sev = (
        policy.score_ks.classify(ks_res.ks_statistic)
        if ks_res.ks_statistic is not None
        else DriftSeverity.OK
    )
    overall = max_drift_severity(psi_sev, ks_sev)
    return {
        "cur_mean_prob": float(np.mean(cur_probs)),
        "cur_p95_prob": float(np.quantile(cur_probs, 0.95)),
        "cur_rows": int(cur_probs.size),
        "ks_pvalue_asymptotic": ks_res.pvalue_asymptotic,
        "ks_severity": ks_sev.value,
        "ks_statistic": ks_res.ks_statistic,
        "mean_prob_delta": float(np.mean(cur_probs) - np.mean(ref_probs)),
        "overall_severity": overall.value,
        "psi": psi_res.psi,
        "psi_severity": psi_sev.value,
        "ref_mean_prob": float(np.mean(ref_probs)),
        "ref_p95_prob": float(np.quantile(ref_probs, 0.95)),
        "ref_rows": int(ref_probs.size),
    }


def _extract_scheduled_counts_by_ym(
    scheduled_dev_df: pl.DataFrame,
) -> dict[str, tuple[int, int]]:
    sched_m = _add_brt_year_month(scheduled_dev_df)
    return {
        str(r[0]): (int(r[1]), int(r[2]))
        for r in sched_m.group_by("_brt_ym")
        .agg(pl.len().alias("sched"), pl.col("is_cancelled").cast(pl.Int64).sum().alias("canc"))
        .iter_rows()
    }


def _build_monitoring_playbook(policy: DriftMonitoringPolicy) -> dict[str, Any]:
    return {
        "delayed_label_reconciliation_lag_days": policy.anac_label_lag_days,
        "escalation_rules": [
            {
                "action": "Investigate live feed / METAR ingestion health immediately (0-day lag)",
                "condition": (
                    f"Any feature |delta_missing_rate| >= {policy.missing_rate_delta.critical:.2f} "
                    "or metar_missing spikes >= 5 pp"
                ),
                "severity": "critical",
            },
            {
                "action": (
                    "Flag regime-shift watch & inspect top shifted features / categories "
                    "(0-day lag; do not retrain prematurely on transient weather bursts)"
                ),
                "condition": (
                    f"Feature PSI >= {policy.feature_psi.critical:.2f}, "
                    f"feature KS >= {policy.feature_ks.critical:.2f}, or "
                    f"OOS score KS >= {policy.score_ks.critical:.2f}"
                ),
                "severity": "critical",
            },
            {
                "action": (
                    "Trigger post-hoc Platt recalibration review (FrozenEstimator) after "
                    "authoritative ANAC labels mature (+27-day lag)"
                ),
                "condition": (
                    f"Reconciled |calibration_bias| >= {policy.calibration_bias.critical:.3f}, "
                    f"ECE(Q10) >= {policy.calibration_ece_q10.critical:.3f}, or "
                    "sustained prior shift (>= 2 consecutive months) without covariate breakdown"
                ),
                "severity": "critical",
            },
            {
                "action": (
                    "Trigger full challenger booster retraining + promotion gates (`M1-12`)"
                ),
                "condition": (
                    "Persistent covariate PSI >= 0.25 across >= 2 consecutive months paired with "
                    "structural carrier/airport regime shift or reconciled BSS degradation"
                ),
                "severity": "critical",
            },
        ],
        "phase3_production_note": (
            "In Phase 3 production (ADR-02), PostgreSQL stores per-flight predictions at T-2 h "
            "and reconciles authoritative ANAC VRA monthly files ~27 days after month close "
            "while immediate PSI/KS/missingness alerts run continuously over live feeds."
        ),
    }


@dataclass(frozen=True)
class DriftGovernanceReport:
    """Complete deterministic 2024-2025 drift and regime-shift governance report (`M1-15`)."""

    schema_version: int
    policy_version: str
    policy_sha256: str
    policy_dict: dict[str, Any]
    governance: dict[str, Any]
    period_comparisons: dict[str, Any]
    monthly_population_drift_vs_2023: tuple[dict[str, Any], ...]
    champion_2025_monitoring: dict[str, Any]
    regime_shifts: dict[str, Any]
    monitoring_playbook: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to deterministic, zero-row-level-data governance JSON."""
        return {
            "champion_2025_monitoring": self.champion_2025_monitoring,
            "governance": self.governance,
            "monitoring_playbook": self.monitoring_playbook,
            "monthly_population_drift_vs_2023": list(self.monthly_population_drift_vs_2023),
            "period_comparisons": self.period_comparisons,
            "policy": self.policy_dict,
            "policy_sha256": self.policy_sha256,
            "policy_version": self.policy_version,
            "regime_shifts": self.regime_shifts,
            "schema_version": self.schema_version,
        }

    def format_text(self) -> str:
        """Format a concise terminal summary of drift, lag reconciliation, and regime shifts."""
        p_24 = self.period_comparisons["year_2024_vs_2023"]
        p_25 = self.period_comparisons["year_2025_vs_champion_train_2023_2024"]
        sbpa = self.regime_shifts["sbpa_closure_2024"]["event_summary"]
        ptb = self.regime_shifts["ptb_suspension_2025"]["event_summary"]
        year_end_snap = self.champion_2025_monitoring["as_of_reconciliation_snapshots"][
            "year_end_2025_brt"
        ]

        lines = [
            f"=== M1-15 Drift & Regime-Shift Governance ({self.policy_version}) ===",
            (
                f"Policy SHA-256: {self.policy_sha256[:16]}... | "
                f"ANAC label lag: {self.governance['anac_label_lag_days']}d | "
                f"holdout_rows_accessed={self.governance['holdout_rows_accessed']}"
            ),
            "",
            "--- Period-Level Drift Summary (All 77 Registry Features) ---",
            (
                f"  2024 vs 2023:                    "
                f"PSI max={p_24['feature_drift']['max_psi']:.4f} "
                f"({p_24['feature_drift']['max_psi_feature']}) | "
                f"KS max={p_24['feature_drift']['max_ks']:.4f} "
                f"({p_24['feature_drift']['max_ks_feature']}) | "
                f"y_sev60={p_24['prior_shift_y_sev60']['ref_prevalence']:.2%} -> "
                f"{p_24['prior_shift_y_sev60']['cur_prevalence']:.2%} "
                f"({p_24['prior_shift_y_sev60']['abs_delta_pp']:+.2f} pp, "
                f"{p_24['prior_shift_y_sev60']['severity']})"
            ),
            (
                f"  2025 vs 2023-2024 Champion Train:"
                f" PSI max={p_25['feature_drift']['max_psi']:.4f} "
                f"({p_25['feature_drift']['max_psi_feature']}) | "
                f"KS max={p_25['feature_drift']['max_ks']:.4f} "
                f"({p_25['feature_drift']['max_ks_feature']}) | "
                f"y_sev60={p_25['prior_shift_y_sev60']['ref_prevalence']:.2%} -> "
                f"{p_25['prior_shift_y_sev60']['cur_prevalence']:.2%} "
                f"({p_25['prior_shift_y_sev60']['abs_delta_pp']:+.2f} pp, "
                f"{p_25['prior_shift_y_sev60']['severity']})"
            ),
            "",
            "--- 27-Day ANAC Label-Lag Reconciliation Proof (2025-12-31 23:59 BRT) ---",
            (
                f"  Reconciled months: {year_end_snap['reconciled_months_count']}/12 | "
                f"Pending months: {year_end_snap['pending_month_labels']} "
                "(rolling flight pending: "
                f"{year_end_snap['rolling_flight_summary']['pending_label_lag_count']:,} "
                f"flights = {year_end_snap['rolling_flight_summary']['pending_share']:.2%})"
            ),
            "",
            "--- Governance-Only Regime-Shift Case Studies (Outside Replay Simulator) ---",
            (
                f"  SBPA (May-Oct/2024 vs May-Oct/2023): "
                f"operated {sbpa['baseline_operated_flights']:,} -> "
                f"{sbpa['event_operated_flights']:,} "
                f"({(sbpa['operated_volume_change_pct'] or 0.0) * 100:+.1f}%), "
                f"cancel rate {(sbpa['baseline_cancellation_rate'] or 0.0) * 100:.2f}% -> "
                f"{(sbpa['event_cancellation_rate'] or 0.0) * 100:.2f}% "
                f"[{sbpa['shock_severity']}]"
            ),
            (
                f"  PTB  (Mar-Jun/2025 vs Mar-Jun/2024): "
                f"operated {ptb['baseline_operated_flights']:,} -> "
                f"{ptb['event_operated_flights']:,} "
                f"({(ptb['operated_volume_change_pct'] or 0.0) * 100:+.1f}%), "
                f"cancel rate {(ptb['baseline_cancellation_rate'] or 0.0) * 100:.2f}% -> "
                f"{(ptb['event_cancellation_rate'] or 0.0) * 100:.2f}% "
                f"[{ptb['shock_severity']}]"
            ),
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class DriftGovernanceRunResult:
    """Result bundle returned by :func:`run_drift_governance_analysis_from_processed`."""

    report: DriftGovernanceReport
    policy: DriftMonitoringPolicy
    mlflow_run_id: str | None
    mlflow_experiment_id: str | None
    elapsed_seconds: float
    report_path: Path | None
    last_run_path: Path | None

    def to_local_audit_dict(self) -> dict[str, Any]:
        return {
            "anac_label_lag_days": self.policy.anac_label_lag_days,
            "completed_at_utc": datetime.now(tz=UTC).isoformat(),
            "elapsed_seconds": self.elapsed_seconds,
            "holdout_rows_accessed": self.report.governance["holdout_rows_accessed"],
            "mlflow_experiment_id": self.mlflow_experiment_id,
            "mlflow_run_id": self.mlflow_run_id,
            "policy_sha256": self.report.policy_sha256,
            "policy_version": self.report.policy_version,
            "report_path": str(self.report_path) if self.report_path is not None else None,
        }


def evaluate_drift_governance_frames(
    *,
    train_features_df: pl.DataFrame,
    bridge_features_df: pl.DataFrame,
    val_2025_features_df: pl.DataFrame,
    targets_dev_df: pl.DataFrame,
    scheduled_dev_df: pl.DataFrame,
    policy: DriftMonitoringPolicy,
    oof_raw_2025_df: pl.DataFrame | None = None,
    oof_cal_2025_df: pl.DataFrame | None = None,
    threshold_policy: VersionedThresholdPolicy | None = None,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
    data_manifest_sha256: str | None = None,
    feature_matrix_manifest_sha256: str | None = None,
) -> DriftGovernanceReport:
    """Compute the full 2024-2025 drift, reconciliation, and regime-shift governance report.

    Strictly fail-closed on any 2026+ holdout row in any input DataFrame.
    """
    missing_targets = [c for c in _REQUIRED_TARGET_COLUMNS if c not in targets_dev_df.columns]
    if missing_targets:
        raise InvalidSnapshotError(
            "targets_dev_df missing required column(s): " + ", ".join(missing_targets)
        )
    missing_sched = [c for c in _REQUIRED_SCHEDULED_COLUMNS if c not in scheduled_dev_df.columns]
    if missing_sched:
        raise InvalidSnapshotError(
            "scheduled_dev_df missing required column(s): " + ", ".join(missing_sched)
        )

    _validate_zero_holdout_dataframe(targets_dev_df, name="targets_dev_df")
    _validate_zero_holdout_dataframe(scheduled_dev_df, name="scheduled_dev_df")
    if oof_raw_2025_df is not None:
        _validate_zero_holdout_dataframe(oof_raw_2025_df, name="oof_raw_2025_df")
    if oof_cal_2025_df is not None:
        _validate_zero_holdout_dataframe(oof_cal_2025_df, name="oof_cal_2025_df")

    feature_cols = list(registry.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR))
    select_feat_cols = [FLIGHT_KEY_COLUMN, *feature_cols]
    all_features_df = pl.concat(
        [
            train_features_df.select(select_feat_cols),
            bridge_features_df.select(select_feat_cols),
            val_2025_features_df.select(select_feat_cols),
        ],
        how="vertical",
    )

    joined_all = all_features_df.join(
        targets_dev_df.select(list(_REQUIRED_TARGET_COLUMNS)),
        on=FLIGHT_KEY_COLUMN,
        how="inner",
        validate="1:1",
    )
    if joined_all.height != all_features_df.height:
        raise InvalidSnapshotError(
            f"Feature/target join row mismatch: features={all_features_df.height}, "
            f"joined={joined_all.height}."
        )
    _validate_zero_holdout_dataframe(joined_all, name="joined_dev_features_targets")

    joined_m = _add_brt_year_month(joined_all)
    # Champion dual-purged training set is strictly train_features_df joined to targets.
    champion_train_df = train_features_df.select(select_feat_cols).join(
        targets_dev_df.select(list(_REQUIRED_TARGET_COLUMNS)),
        on=FLIGHT_KEY_COLUMN,
        how="inner",
        validate="1:1",
    )
    _validate_zero_holdout_dataframe(champion_train_df, name="champion_train_2023_2024")

    df_2023 = joined_m.filter(pl.col("_brt_year") == 2023)
    df_2024 = joined_m.filter(pl.col("_brt_year") == 2024)
    df_2025 = joined_m.filter(pl.col("_brt_year") == 2025)
    if df_2023.height == 0 or df_2024.height == 0 or df_2025.height == 0:
        raise InvalidSnapshotError(
            "2023, 2024, and 2025 development slices must all be non-empty "
            f"(got 2023={df_2023.height}, 2024={df_2024.height}, 2025={df_2025.height})."
        )

    sched_by_ym = _extract_scheduled_counts_by_ym(scheduled_dev_df)
    sched_m = _add_brt_year_month(scheduled_dev_df)

    def _sched_period_stats(years: Sequence[int]) -> tuple[int, int, float | None]:
        sub = sched_m.filter(pl.col("_brt_year").is_in(list(years)))
        n_s = sub.height
        n_c = int(sub["is_cancelled"].cast(pl.Int64).sum()) if n_s > 0 else 0
        rate = float(n_c) / float(n_s) if n_s > 0 else None
        return n_s, n_c, rate

    sched_2023_n, _canc_2023_n, cancel_rate_2023 = _sched_period_stats([2023])
    sched_2024_n, _canc_2024_n, cancel_rate_2024 = _sched_period_stats([2024])
    sched_2324_n, _canc_2324_n, cancel_rate_2324 = _sched_period_stats([2023, 2024])
    sched_2025_n, _canc_2025_n, cancel_rate_2025 = _sched_period_stats([2025])

    # Precompute reference profiles ONCE for fast O(m log n) monthly evaluations.
    prof_2023 = ReferenceFeatureProfiles(df_2023, policy=policy, registry=registry)
    prof_champ_train = ReferenceFeatureProfiles(
        champion_train_df,
        policy=policy,
        registry=registry,
    )

    y_2023 = _to_binary_int_array(df_2023["y_sev60"])
    y_2024 = _to_binary_int_array(df_2024["y_sev60"])
    y_2025 = _to_binary_int_array(df_2025["y_sev60"])
    y_champ = _to_binary_int_array(champion_train_df["y_sev60"])

    def _build_period_comparison(
        *,
        label: str,
        ref_label: str,
        cur_label: str,
        ref_profile: ReferenceFeatureProfiles,
        cur_df: pl.DataFrame,
        y_ref: npt.NDArray[np.int8],
        y_cur: npt.NDArray[np.int8],
        ref_cancel_rate: float | None,
        cur_cancel_rate: float | None,
        ref_sched_count: int,
        cur_sched_count: int,
    ) -> dict[str, Any]:
        feat_suite = ref_profile.evaluate(cur_df)
        prior_res = compute_prior_shift(y_ref, y_cur, threshold_config=policy.prior_shift)
        cancel_delta = (
            (cur_cancel_rate - ref_cancel_rate)
            if (cur_cancel_rate is not None and ref_cancel_rate is not None)
            else None
        )
        cancel_sev = (
            policy.cancellation_rate_delta.classify(cancel_delta, use_abs=True)
            if cancel_delta is not None
            else DriftSeverity.OK
        )
        return {
            "cancellation_censoring": {
                "cur_cancellation_rate": cur_cancel_rate,
                "cur_scheduled_count": cur_sched_count,
                "rate_delta": cancel_delta,
                "ref_cancellation_rate": ref_cancel_rate,
                "ref_scheduled_count": ref_sched_count,
                "severity": cancel_sev.value,
            },
            "cur_label": cur_label,
            "cur_operated_rows": cur_df.height,
            "feature_drift": feat_suite.to_dict(include_all_features=True),
            "label": label,
            "overall_severity": max_drift_severity(
                feat_suite.overall_severity,
                prior_res.severity,
                cancel_sev,
            ).value,
            "prior_shift_y_sev60": prior_res.to_dict(),
            "ref_label": ref_label,
            "ref_operated_rows": ref_profile.ref_rows,
            "y_del15_cur_prevalence": float(np.mean(_to_binary_int_array(cur_df["y_del15"]))),
            "y_sev45_cur_prevalence": float(np.mean(_to_binary_int_array(cur_df["y_sev45"]))),
        }

    period_comparisons = {
        "year_2024_vs_2023": _build_period_comparison(
            label="2024 vs. 2023 Pre-Event Baseline",
            ref_label="2023 (2023-01..2023-12 BRT)",
            cur_label="2024 (2024-01..2024-12 BRT)",
            ref_profile=prof_2023,
            cur_df=df_2024,
            y_ref=y_2023,
            y_cur=y_2024,
            ref_cancel_rate=cancel_rate_2023,
            cur_cancel_rate=cancel_rate_2024,
            ref_sched_count=sched_2023_n,
            cur_sched_count=sched_2024_n,
        ),
        "year_2025_vs_2023": _build_period_comparison(
            label="2025 vs. 2023 Pre-Event Baseline",
            ref_label="2023 (2023-01..2023-12 BRT)",
            cur_label="2025 (2025-01..2025-12 BRT)",
            ref_profile=prof_2023,
            cur_df=df_2025,
            y_ref=y_2023,
            y_cur=y_2025,
            ref_cancel_rate=cancel_rate_2023,
            cur_cancel_rate=cancel_rate_2025,
            ref_sched_count=sched_2023_n,
            cur_sched_count=sched_2025_n,
        ),
        "year_2025_vs_champion_train_2023_2024": _build_period_comparison(
            label="2025 Validation vs. Champion Dual-Purged Training Window (2023-2024)",
            ref_label="2023-2024 Champion Train (2023-01-01..2024-12-29 BRT)",
            cur_label="2025 Validation (2025-01..2025-12 BRT)",
            ref_profile=prof_champ_train,
            cur_df=df_2025,
            y_ref=y_champ,
            y_cur=y_2025,
            ref_cancel_rate=cancel_rate_2324,
            cur_cancel_rate=cancel_rate_2025,
            ref_sched_count=sched_2324_n,
            cur_sched_count=sched_2025_n,
        ),
    }

    # 24-month population shift trajectory (2024-01..2025-12 vs disjoint pre-shock 2023).
    ref_2023_pos = int(np.sum(y_2023 == 1))
    ref_2023_tot = int(y_2023.size)
    monthly_vs_2023: list[dict[str, Any]] = []
    for year, month in MONITORING_MONTHS_2024_2025:
        ym = _month_label(year, month)
        month_df = joined_m.filter(pl.col("_brt_ym") == ym)
        if month_df.height == 0:
            continue
        feat_suite = prof_2023.evaluate(month_df)
        s_cnt, c_cnt = sched_by_ym.get(ym, (0, 0))
        y60_m = _to_binary_int_array(month_df["y_sev60"])
        y45_m = _to_binary_int_array(month_df["y_sev45"])
        y15_m = _to_binary_int_array(month_df["y_del15"])

        rec_full = reconcile_monthly_cohort_as_of(
            year=year,
            month=month,
            as_of_utc=SNAPSHOT_RETROSPECTIVE_AUDIT_BRT,
            policy=policy,
            ref_positives=ref_2023_pos,
            ref_total=ref_2023_tot,
            ref_cancellation_rate=cancel_rate_2023,
            scheduled_count=s_cnt,
            cancelled_count=c_cnt,
            y_sev60=y60_m,
            y_sev45=y45_m,
            y_del15=y15_m,
        )
        monthly_vs_2023.append(
            {
                "feature_drift": feat_suite.to_dict(include_all_features=False),
                "month": month,
                "month_label": ym,
                "operated_rows": month_df.height,
                "reconciliation_retrospective": rec_full.to_dict(),
                "year": year,
            }
        )

    # Champion 2025 monitoring: feature drift vs 2023-2024 train + OOS score drift + 27d lag.
    ref_champ_pos = int(np.sum(y_champ == 1))
    ref_champ_tot = int(y_champ.size)

    raw_by_ym: dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.int8], float | None]] = {}
    if oof_raw_2025_df is not None and oof_raw_2025_df.height > 0:
        oof_raw_m = _add_brt_year_month(oof_raw_2025_df)
        for ym in [_month_label(2025, m) for m in range(1, 13)]:
            sub = oof_raw_m.filter(pl.col("_brt_ym") == ym)
            if sub.height > 0:
                probs = np.asarray(
                    sub["raw_prob"].cast(pl.Float64).to_numpy(),
                    dtype=np.float64,
                )
                y_sub = _to_binary_int_array(sub["y_true"])
                prior_p = (
                    float(sub["prior_train_prevalence"][0])
                    if "prior_train_prevalence" in sub.columns
                    else None
                )
                raw_by_ym[ym] = (probs, y_sub, prior_p)

    cal_by_ym: dict[str, tuple[npt.NDArray[np.float64], npt.NDArray[np.int8], float | None]] = {}
    if oof_cal_2025_df is not None and oof_cal_2025_df.height > 0:
        oof_cal_m = _add_brt_year_month(oof_cal_2025_df)
        for ym in [_month_label(2025, m) for m in range(1, 13)]:
            sub = oof_cal_m.filter(pl.col("_brt_ym") == ym)
            if sub.height > 0:
                probs = np.asarray(
                    sub["calibrated_prob"].cast(pl.Float64).to_numpy(),
                    dtype=np.float64,
                )
                y_sub = _to_binary_int_array(sub["y_true"])
                prior_p = (
                    float(sub["prior_train_prevalence"][0])
                    if "prior_train_prevalence" in sub.columns
                    else None
                )
                cal_by_ym[ym] = (probs, y_sub, prior_p)

    q1_raw_chunks = [
        raw_by_ym[ym][0] for ym in ("2025-01", "2025-02", "2025-03") if ym in raw_by_ym
    ]
    q1_raw_ref = np.concatenate(q1_raw_chunks) if q1_raw_chunks else None
    q1_cal_chunks = [cal_by_ym[ym][0] for ym in ("2025-02", "2025-03") if ym in cal_by_ym]
    q1_cal_ref = np.concatenate(q1_cal_chunks) if q1_cal_chunks else None

    monthly_2025_champion: list[dict[str, Any]] = []
    prior_raw_accum: list[npt.NDArray[np.float64]] = []
    prior_cal_accum: list[npt.NDArray[np.float64]] = []

    # Cache per-month inputs to evaluate multiple as_of reconciliation snapshots cleanly.
    monthly_2025_inputs: list[dict[str, Any]] = []

    for year, month in MONITORING_MONTHS_2025:
        ym = _month_label(year, month)
        month_df = df_2025.filter(pl.col("_brt_ym") == ym)
        if month_df.height == 0:
            continue
        feat_suite = prof_champ_train.evaluate(month_df)
        s_cnt, c_cnt = sched_by_ym.get(ym, (0, 0))
        y60_m = _to_binary_int_array(month_df["y_sev60"])
        y45_m = _to_binary_int_array(month_df["y_sev45"])
        y15_m = _to_binary_int_array(month_df["y_del15"])

        # Score drift (strictly OOS against causal prior expanding OOS & Q1 OOS reference).
        raw_drift_expanding: dict[str, Any] | None = None
        raw_drift_q1: dict[str, Any] | None = None
        if ym in raw_by_ym:
            cur_raw = raw_by_ym[ym][0]
            if prior_raw_accum:
                raw_drift_expanding = _evaluate_score_drift_pair(
                    np.concatenate(prior_raw_accum),
                    cur_raw,
                    policy=policy,
                )
            if q1_raw_ref is not None and month >= 4:
                raw_drift_q1 = _evaluate_score_drift_pair(q1_raw_ref, cur_raw, policy=policy)
            prior_raw_accum.append(cur_raw)

        cal_drift_expanding: dict[str, Any] | None = None
        cal_drift_q1: dict[str, Any] | None = None
        pred_for_reconcile: npt.NDArray[np.float64] | None = None
        y_for_reconcile = y60_m
        causal_prior_m: float | None = None
        if ym in cal_by_ym:
            cur_cal, y_cal, prior_cal_prev = cal_by_ym[ym]
            pred_for_reconcile = cur_cal
            y_for_reconcile = y_cal
            causal_prior_m = prior_cal_prev
            if prior_cal_accum:
                cal_drift_expanding = _evaluate_score_drift_pair(
                    np.concatenate(prior_cal_accum),
                    cur_cal,
                    policy=policy,
                )
            if q1_cal_ref is not None and month >= 4:
                cal_drift_q1 = _evaluate_score_drift_pair(q1_cal_ref, cur_cal, policy=policy)
            prior_cal_accum.append(cur_cal)
        elif ym in raw_by_ym:
            cur_raw, y_raw, prior_raw_prev = raw_by_ym[ym]
            pred_for_reconcile = cur_raw
            y_for_reconcile = y_raw
            causal_prior_m = prior_raw_prev

        monthly_2025_inputs.append(
            {
                "cancelled_count": c_cnt,
                "causal_prior": causal_prior_m,
                "month": month,
                "pred_probs": pred_for_reconcile,
                "scheduled_count": s_cnt,
                "y_del15": y15_m,
                "y_sev45": y45_m,
                "y_sev60": y_for_reconcile,
                "year": year,
            }
        )

        rec_retro = reconcile_monthly_cohort_as_of(
            year=year,
            month=month,
            as_of_utc=SNAPSHOT_RETROSPECTIVE_AUDIT_BRT,
            policy=policy,
            ref_positives=ref_champ_pos,
            ref_total=ref_champ_tot,
            ref_cancellation_rate=cancel_rate_2324,
            scheduled_count=s_cnt,
            cancelled_count=c_cnt,
            y_sev60=y_for_reconcile,
            y_sev45=y45_m,
            y_del15=y15_m,
            pred_probs=pred_for_reconcile,
            causal_prior_prevalence=causal_prior_m,
            threshold_policy=threshold_policy,
        )

        monthly_2025_champion.append(
            {
                "feature_drift": feat_suite.to_dict(include_all_features=False),
                "month": month,
                "month_label": ym,
                "operated_rows": month_df.height,
                "reconciliation_retrospective": rec_retro.to_dict(),
                "score_drift": {
                    "calibrated_prob_vs_expanding_prior_oos": cal_drift_expanding,
                    "calibrated_prob_vs_q1_oos": cal_drift_q1,
                    "raw_prob_vs_expanding_prior_oos": raw_drift_expanding,
                    "raw_prob_vs_q1_oos": raw_drift_q1,
                },
                "year": year,
            }
        )

    def _build_as_of_snapshot(
        snapshot_id: str,
        as_of_utc: datetime,
        description: str,
    ) -> dict[str, Any]:
        month_records: list[dict[str, Any]] = []
        reconciled_labels: list[str] = []
        pending_labels: list[str] = []
        for entry in monthly_2025_inputs:
            m_start_utc, _ = compute_brt_month_bounds_utc(entry["year"], entry["month"])
            if m_start_utc >= as_of_utc:
                continue
            rec = reconcile_monthly_cohort_as_of(
                year=entry["year"],
                month=entry["month"],
                as_of_utc=as_of_utc,
                policy=policy,
                ref_positives=ref_champ_pos,
                ref_total=ref_champ_tot,
                ref_cancellation_rate=cancel_rate_2324,
                scheduled_count=entry["scheduled_count"],
                cancelled_count=entry["cancelled_count"],
                y_sev60=entry["y_sev60"],
                y_sev45=entry["y_sev45"],
                y_del15=entry["y_del15"],
                pred_probs=entry["pred_probs"],
                causal_prior_prevalence=entry["causal_prior"],
                threshold_policy=threshold_policy,
            )
            month_records.append(
                {
                    "calibration_bias": rec.calibration_bias,
                    "cancellation_rate": rec.cancellation_rate,
                    "days_until_reconciliation": rec.days_until_reconciliation,
                    "ece_quantile_10": rec.ece_quantile_10,
                    "mean_predicted_prob": rec.mean_predicted_prob,
                    "month_label": rec.month_label,
                    "realized_y_sev60_prevalence": (
                        rec.prior_shift_y_sev60.cur_prevalence
                        if rec.prior_shift_y_sev60 is not None
                        else None
                    ),
                    "reconciled_severity": (
                        rec.reconciled_severity.value
                        if rec.reconciled_severity is not None
                        else None
                    ),
                    "reconciliation_available_brt": rec.reconciliation_available_brt,
                    "scheduled_count": rec.scheduled_count,
                    "status": rec.status.value,
                }
            )
            if rec.status is ReconciliationStatus.RECONCILED:
                reconciled_labels.append(rec.month_label)
            else:
                pending_labels.append(rec.month_label)

        rolling_src = (
            oof_cal_2025_df.rename({"y_true": "y_sev60"})
            if (oof_cal_2025_df is not None and oof_cal_2025_df.height > 0)
            else df_2025.select(["dep_sched_utc", "arr_act_utc", "y_sev60"])
        )
        rolling_pred_col = (
            "calibrated_prob"
            if (oof_cal_2025_df is not None and oof_cal_2025_df.height > 0)
            else None
        )
        rolling_summary = reconcile_flights_as_of(
            rolling_src,
            as_of_utc=as_of_utc,
            policy=policy,
            ref_positives=ref_champ_pos,
            ref_total=ref_champ_tot,
            label_col="y_sev60",
            pred_col=rolling_pred_col,
        )
        return {
            "as_of_brt": _format_brt_iso(as_of_utc),
            "as_of_utc": as_of_utc.isoformat(),
            "description": description,
            "monthly_batch_records": month_records,
            "pending_month_labels": pending_labels,
            "pending_months_count": len(pending_labels),
            "reconciled_month_labels": reconciled_labels,
            "reconciled_months_count": len(reconciled_labels),
            "rolling_flight_summary": rolling_summary.to_dict(),
            "snapshot_id": snapshot_id,
        }

    as_of_snapshots = {
        "mid_ptb_suspension_2025_03_31_brt": _build_as_of_snapshot(
            "mid_ptb_suspension_2025_03_31_brt",
            SNAPSHOT_PTB_MID_EVENT_BRT,
            (
                "Operational snapshot at close of March 2025 after PTB suspension "
                "(2025-03-31 23:59:59 BRT): 2025-01..02 reconciled; 2025-03 covariate drift "
                "is live (0d) while authoritative ANAC labels remain pending until 2025-04-28 BRT."
            ),
        ),
        "retrospective_full_2024_2025_audit_brt": _build_as_of_snapshot(
            "retrospective_full_2024_2025_audit_brt",
            SNAPSHOT_RETROSPECTIVE_AUDIT_BRT,
            (
                "Retrospective audit once 2025-12 ANAC VRA labels mature on 2026-01-28 BRT "
                "(strictly 2023-2025 flights only; 0 2026 holdout flights accessed)."
            ),
        ),
        "year_end_2025_brt": _build_as_of_snapshot(
            "year_end_2025_brt",
            SNAPSHOT_YEAR_END_2025_BRT,
            (
                "Year-end operational snapshot (2025-12-31 23:59:59 BRT): 2025-01..11 "
                "reconciled (2025-11 matured 2025-12-28 BRT), while 2025-12 remains "
                "strictly pending_label_lag until 2026-01-28 BRT."
            ),
        ),
    }

    sbpa_report = analyze_sbpa_closure_2024(joined_all, scheduled_dev_df, policy=policy)
    ptb_report = analyze_ptb_suspension_2025(joined_all, scheduled_dev_df, policy=policy)

    governance_block = {
        "anac_label_lag_days": policy.anac_label_lag_days,
        "data_manifest_sha256": data_manifest_sha256,
        "excluded_from_replay_simulator": True,
        "feature_count": len(feature_cols),
        "feature_matrix_manifest_sha256": feature_matrix_manifest_sha256,
        "feature_registry_schema_hash": registry.schema_hash,
        "feature_registry_version": registry.version,
        "governance_reports_only": True,
        "holdout_rows_accessed": 0,
        "population_counts": {
            "champion_train_2023_2024_operated": champion_train_df.height,
            "dev_2023_2025_operated_total": joined_all.height,
            "dev_2023_2025_scheduled_total": scheduled_dev_df.height,
            "year_2023_operated": df_2023.height,
            "year_2023_scheduled": sched_2023_n,
            "year_2024_operated": df_2024.height,
            "year_2024_scheduled": sched_2024_n,
            "year_2025_operated": df_2025.height,
            "year_2025_scheduled": sched_2025_n,
        },
        "reconciliation_mode": policy.reconciliation_mode.value,
        "row_level_data_included": False,
        "scope_years": "2024-2025 (baselines: 2023 pre-event & 2023-2024 champion train)",
        "target_column": TargetName.Y_SEV60.value,
    }

    champion_2025_monitoring = {
        "as_of_reconciliation_snapshots": as_of_snapshots,
        "monthly_2025": monthly_2025_champion,
        "reference_baseline": "champion_train_2023_2024 (2023-01-01..2024-12-29 BRT)",
        "score_drift_baseline_policy": (
            "Strictly out-of-sample 2025 predictions compared against causal expanding prior "
            "OOS months (folds < m) and Q1 2025 OOS baseline to eliminate in-sample overfitting."
        ),
    }

    return DriftGovernanceReport(
        schema_version=DRIFT_REPORT_SCHEMA_VERSION,
        policy_version=policy.policy_version,
        policy_sha256=policy.canonical_sha256(),
        policy_dict=policy.to_dict(),
        governance=governance_block,
        period_comparisons=period_comparisons,
        monthly_population_drift_vs_2023=tuple(monthly_vs_2023),
        champion_2025_monitoring=champion_2025_monitoring,
        regime_shifts={
            "ptb_suspension_2025": ptb_report,
            "sbpa_closure_2024": sbpa_report,
        },
        monitoring_playbook=_build_monitoring_playbook(policy),
    )


def _log_drift_governance_to_mlflow(
    *,
    tracker: Mlflow3SqliteTracker,
    experiment_name: str,
    report: DriftGovernanceReport,
    policy: DriftMonitoringPolicy,
    data_manifest_lineage: DataManifestLineage | None,
    feature_matrix_lineage: FeatureMatrixManifestLineage | None,
    git_lineage: GitLineage,
) -> tuple[str, str]:
    p_24 = report.period_comparisons["year_2024_vs_2023"]
    p_25 = report.period_comparisons["year_2025_vs_champion_train_2023_2024"]
    sbpa_ev = report.regime_shifts["sbpa_closure_2024"]["event_summary"]
    ptb_ev = report.regime_shifts["ptb_suspension_2025"]["event_summary"]

    params: dict[str, Any] = {
        "anac_label_lag_days": policy.anac_label_lag_days,
        "feature_count": report.governance["feature_count"],
        "feature_ks_critical": policy.feature_ks.critical,
        "feature_ks_warning": policy.feature_ks.warning,
        "feature_psi_critical": policy.feature_psi.critical,
        "feature_psi_warning": policy.feature_psi.warning,
        "holdout_rows_accessed": 0,
        "policy_sha256": report.policy_sha256,
        "policy_version": policy.policy_version,
        "prior_shift_critical_abs": policy.prior_shift.critical_abs,
        "prior_shift_warning_abs": policy.prior_shift.warning_abs,
        "psi_epsilon": policy.psi_epsilon,
        "psi_n_bins": policy.psi_n_bins,
        "reconciliation_mode": policy.reconciliation_mode.value,
        "score_ks_critical": policy.score_ks.critical,
        "score_ks_warning": policy.score_ks.warning,
        "score_psi_critical": policy.score_psi.critical,
        "score_psi_warning": policy.score_psi.warning,
    }

    metrics: dict[str, float] = {
        "drift_2024_vs_2023/feature_critical_count": float(p_24["feature_drift"]["critical_count"]),
        "drift_2024_vs_2023/feature_warning_count": float(p_24["feature_drift"]["warning_count"]),
        "drift_2024_vs_2023/max_psi": float(p_24["feature_drift"]["max_psi"]),
        "drift_2024_vs_2023/prior_shift_abs_delta": float(p_24["prior_shift_y_sev60"]["abs_delta"]),
        "drift_2025_vs_train/feature_critical_count": float(
            p_25["feature_drift"]["critical_count"]
        ),
        "drift_2025_vs_train/feature_warning_count": float(p_25["feature_drift"]["warning_count"]),
        "drift_2025_vs_train/max_psi": float(p_25["feature_drift"]["max_psi"]),
        "drift_2025_vs_train/prior_shift_abs_delta": float(
            p_25["prior_shift_y_sev60"]["abs_delta"]
        ),
        "governance/anac_label_lag_days": float(policy.anac_label_lag_days),
        "governance/holdout_rows_accessed": 0.0,
    }
    if p_24["feature_drift"]["max_ks"] is not None:
        metrics["drift_2024_vs_2023/max_ks"] = float(p_24["feature_drift"]["max_ks"])
    if p_25["feature_drift"]["max_ks"] is not None:
        metrics["drift_2025_vs_train/max_ks"] = float(p_25["feature_drift"]["max_ks"])
    if sbpa_ev["operated_volume_change_pct"] is not None:
        metrics["regime_shift/sbpa_operated_vol_change_pct"] = float(
            sbpa_ev["operated_volume_change_pct"]
        )
    if ptb_ev["operated_volume_change_pct"] is not None:
        metrics["regime_shift/ptb_operated_vol_change_pct"] = float(
            ptb_ev["operated_volume_change_pct"]
        )

    tags: dict[str, str] = {
        "governance.anac_label_lag_days": str(policy.anac_label_lag_days),
        "governance.excluded_from_replay_simulator": "true",
        "governance.holdout_rows_accessed": "0",
        "issue": "M1-15",
        "lineage.policy_sha256": report.policy_sha256,
        "lineage.policy_version": policy.policy_version,
        "purpose": "drift_and_regime_shift_governance",
    }
    tags.update(git_lineage.to_tags())
    if data_manifest_lineage is not None:
        tags.update(data_manifest_lineage.to_tags())
    if feature_matrix_lineage is not None:
        tags.update(feature_matrix_lineage.to_tags())

    run_name = f"m1_15_drift_governance_{policy.policy_version}"
    with tracker.start_run(
        experiment_name=experiment_name,
        run_name=run_name,
        tags=tags,
    ) as (experiment_id, run_id):
        tracker.log_params(run_id, params)
        tracker.log_metrics(run_id, metrics, step=0)
        tracker.log_json_artifact(run_id, policy.to_dict(), "drift/drift_thresholds.json")
        tracker.log_json_artifact(
            run_id,
            report.to_dict(),
            "drift/drift_governance_2024_2025.json",
        )
        if data_manifest_lineage is not None:
            tracker.log_json_artifact(
                run_id,
                data_manifest_lineage.to_artifact_dict(),
                "lineage/data_manifest_hashes.json",
            )
    return experiment_id, run_id


def run_drift_governance_analysis_from_processed(
    *,
    repo_root: Path,
    policy_path: Path | None = None,
    processed_dir: Path | None = None,
    interim_dir: Path | None = None,
    manifest_path: Path | None = None,
    threshold_policy_path: Path | None = None,
    output_report_path: Path | None = None,
    write_report: bool = True,
    write_last_run: bool = True,
    tracking_uri: str | None = None,
    artifact_root: Path | None = None,
    experiment_name: str = DEFAULT_DRIFT_EXPERIMENT_NAME,
    registry: FeatureRegistry = FEATURE_REGISTRY_V1,
) -> DriftGovernanceRunResult:
    """Load holdout-isolated 2023-2025 artifacts and execute full M1-15 drift governance."""
    t0 = time.perf_counter()
    resolved_root = repo_root.resolve()
    resolved_processed = (
        processed_dir.resolve()
        if processed_dir is not None
        else resolved_root / "data" / "processed"
    )
    resolved_interim = (
        interim_dir.resolve() if interim_dir is not None else resolved_root / "data" / "interim"
    )
    resolved_policy_path = (
        policy_path.resolve()
        if policy_path is not None
        else resolved_root / DEFAULT_DRIFT_THRESHOLDS_REL_PATH
    )
    resolved_manifest_path = (
        manifest_path.resolve()
        if manifest_path is not None
        else resolved_root / DEFAULT_MANIFEST_REL_PATH
    )
    resolved_thr_policy_path = (
        threshold_policy_path.resolve()
        if threshold_policy_path is not None
        else resolved_root / DEFAULT_DECISION_THRESHOLDS_REL_PATH
    )

    # 1. Load pre-registered drift thresholds strictly BEFORE computing any metrics.
    policy = load_drift_monitoring_policy(resolved_policy_path)
    threshold_policy = (
        load_versioned_threshold_policy(resolved_thr_policy_path)
        if resolved_thr_policy_path.is_file()
        else None
    )

    data_manifest_lineage: DataManifestLineage | None = None
    if resolved_manifest_path.is_file():
        data_manifest_lineage = load_data_manifest_lineage(resolved_manifest_path)

    matrix_manifest_path = resolved_processed / FEATURE_MATRIX_MANIFEST_FILENAME
    feature_matrix_lineage: FeatureMatrixManifestLineage | None = None
    if matrix_manifest_path.is_file():
        feature_matrix_lineage = verify_feature_matrix_manifest(
            matrix_manifest_path,
            expected_data_manifest_sha256=(
                data_manifest_lineage.manifest_sha256 if data_manifest_lineage is not None else None
            ),
            expected_registry_version=registry.version,
            expected_registry_schema_hash=registry.schema_hash,
        )

    train_path = resolved_processed / FEATURES_TRAIN_FILENAME
    bridge_path = resolved_processed / FEATURES_BRIDGE_FILENAME
    val_path = resolved_processed / FEATURES_VAL_2025_FILENAME
    targets_path = resolved_processed / TARGETS_DEV_FILENAME
    scheduled_path = resolved_interim / VRA_SCHEDULED_FILENAME
    for required_path in (train_path, bridge_path, val_path, targets_path, scheduled_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"Required input Parquet not found: {required_path}")

    train_df = pl.read_parquet(train_path)
    bridge_df = pl.read_parquet(bridge_path)
    val_df = pl.read_parquet(val_path)
    targets_df = pl.read_parquet(targets_path)

    # Physically exclude 2026+ holdout rows via lazy scan before collecting scheduled data.
    scheduled_dev_df = (
        pl.scan_parquet(scheduled_path)
        .select(list(_REQUIRED_SCHEDULED_COLUMNS))
        .filter(
            (pl.col("dep_sched_utc") >= _utc_lit(TRAIN_START_UTC))
            & (pl.col("dep_sched_utc") < _utc_lit(HOLDOUT_START_UTC))
        )
        .collect()
    )

    oof_raw_path = resolved_processed / DEFAULT_STEP3_OOF_FILENAME
    oof_cal_path = resolved_processed / DEFAULT_CALIBRATED_OOF_FILENAME
    oof_raw_df = pl.read_parquet(oof_raw_path) if oof_raw_path.is_file() else None
    oof_cal_df = pl.read_parquet(oof_cal_path) if oof_cal_path.is_file() else None

    report = evaluate_drift_governance_frames(
        train_features_df=train_df,
        bridge_features_df=bridge_df,
        val_2025_features_df=val_df,
        targets_dev_df=targets_df,
        scheduled_dev_df=scheduled_dev_df,
        policy=policy,
        oof_raw_2025_df=oof_raw_df,
        oof_cal_2025_df=oof_cal_df,
        threshold_policy=threshold_policy,
        registry=registry,
        data_manifest_sha256=(
            data_manifest_lineage.manifest_sha256 if data_manifest_lineage is not None else None
        ),
        feature_matrix_manifest_sha256=(
            feature_matrix_lineage.manifest_sha256 if feature_matrix_lineage is not None else None
        ),
    )

    resolved_report_path: Path | None = None
    if write_report:
        resolved_report_path = (
            output_report_path.resolve()
            if output_report_path is not None
            else resolved_root / DEFAULT_DRIFT_REPORT_REL_PATH
        )
        _write_json_atomic(report.to_dict(), resolved_report_path)

    mlflow_experiment_id: str | None = None
    mlflow_run_id: str | None = None
    if tracking_uri is not None:
        tracker = Mlflow3SqliteTracker(
            tracking_uri,
            base_dir=resolved_root,
            artifact_root=artifact_root,
        )
        git_lineage = resolve_git_lineage(resolved_root)
        mlflow_experiment_id, mlflow_run_id = _log_drift_governance_to_mlflow(
            tracker=tracker,
            experiment_name=experiment_name,
            report=report,
            policy=policy,
            data_manifest_lineage=data_manifest_lineage,
            feature_matrix_lineage=feature_matrix_lineage,
            git_lineage=git_lineage,
        )

    elapsed = time.perf_counter() - t0
    last_run_path: Path | None = None
    result = DriftGovernanceRunResult(
        report=report,
        policy=policy,
        mlflow_run_id=mlflow_run_id,
        mlflow_experiment_id=mlflow_experiment_id,
        elapsed_seconds=elapsed,
        report_path=resolved_report_path,
        last_run_path=None,
    )
    if write_last_run:
        last_run_path = resolved_processed / DEFAULT_LAST_DRIFT_RUN_FILENAME
        result = DriftGovernanceRunResult(
            report=report,
            policy=policy,
            mlflow_run_id=mlflow_run_id,
            mlflow_experiment_id=mlflow_experiment_id,
            elapsed_seconds=elapsed,
            report_path=resolved_report_path,
            last_run_path=last_run_path,
        )
        _write_json_atomic(result.to_local_audit_dict(), last_run_path)

    return result
