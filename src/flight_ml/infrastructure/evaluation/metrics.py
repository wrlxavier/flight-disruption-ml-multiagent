"""Pure-NumPy binary classification, ranking, and probability calibration metrics.

All metric implementations are deterministic, free of ``scikit-learn`` and
``pandas`` dependencies, and explicitly handle tied predicted scores and
boundary probabilities:

- :func:`roc_auc_score_binary`: exact Wilcoxon-Mann-Whitney rank-sum statistic
  assigning average mid-ranks to tied scores.
- :func:`pr_auc_average_precision` and :func:`pr_auc_lift`: exact step-function
  Average Precision ``sum_k (R_k - R_{k-1}) * P_k`` collapsing tied score levels
  first so constant or cold-start tied predictions are order-invariant and free
  of optimistic trapezoidal interpolation artifacts.
- :func:`log_loss_binary`: binary cross-entropy with explicit probability
  clipping ``[eps, 1 - eps]`` (default ``eps = 1e-15``) guarding ``0.0`` and
  ``1.0`` predictions.
- :func:`brier_score` and :func:`brier_skill_score`: quadratic proper scoring
  rule supporting both strictly causal prior training prevalence (primary BSS
  reference) and realized evaluation climatology (companion BSS reference).
- :func:`compute_calibration_curve` and :func:`expected_calibration_error`:
  single shared binning engine supporting ``strategy="quantile"`` (primary
  diagnostic for low-prevalence ``y_sev60``) and ``strategy="uniform"``
  (companion counterpart to ``SCOPE.md`` / ``MILESTONES.md``), both using
  ``n_bins = 10`` by default and reporting bin-level reliability curves, ECE,
  and MCE.
- :func:`precision_at_k_fraction`, :func:`recall_at_k_fraction`,
  :func:`daily_precision_at_k_summary`, and
  :func:`mean_daily_precision_at_k_fraction`: selects
  ``K = max(1, floor(top_fraction * N))`` (default ``top_fraction = 0.05``)
  with deterministic ascending tie-breaking on ``tie_breaker_keys`` (e.g.
  ``flight_key``), grouping per-day queue views strictly by BRT calendar dates.
- :func:`evaluate_binary_predictions`: canonical single-call evaluator returning
  an :class:`EvaluationMetricBundle` shared across rolling-origin folds,
  pooled 2025 evaluation, Step 0 baselines, and MLflow logging.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from flight_ml.domain import CostParameters

type EceStrategy = Literal["uniform", "quantile"]

DEFAULT_PRECISION_AT_K_FRACTION: float = 0.05
DEFAULT_ECE_N_BINS: int = 10
PRIMARY_ECE_STRATEGY: EceStrategy = "quantile"
COMPANION_ECE_STRATEGY: EceStrategy = "uniform"
PRIMARY_BSS_REFERENCE: str = "causal_prior_train_prevalence"
COMPANION_BSS_REFERENCE: str = "realized_evaluation_prevalence"
DEFAULT_LOG_LOSS_EPS: float = 1e-15


def _to_binary_labels(y_true: Sequence[int | bool] | npt.NDArray[Any]) -> npt.NDArray[np.int8]:
    arr = np.asarray(y_true)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("y_true must be a non-empty 1-D array.")
    if arr.dtype == np.bool_:
        return arr.astype(np.int8)
    if not np.all(np.isfinite(arr)):
        raise ValueError("y_true must contain only finite binary values {0, 1}.")
    unique_vals = np.unique(arr)
    if not np.all(np.isin(unique_vals, [0, 1])):
        raise ValueError(f"y_true must be binary in {{0, 1}}; found values {unique_vals.tolist()}.")
    return arr.astype(np.int8)


def _to_finite_scores(
    y_score: Sequence[float] | npt.NDArray[Any],
    *,
    expected_len: int,
    require_probability_bounds: bool = False,
    field_name: str = "y_score",
) -> npt.NDArray[np.float64]:
    arr = np.asarray(y_score, dtype=np.float64)
    if arr.ndim != 1 or arr.size != expected_len:
        raise ValueError(
            f"{field_name} must be a 1-D array of length {expected_len}; got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{field_name} must contain only finite floating-point numbers.")
    if require_probability_bounds and (np.any(arr < 0.0) or np.any(arr > 1.0)):
        raise ValueError(
            f"{field_name} must lie within [0.0, 1.0]; "
            f"got min={float(arr.min()):.6g}, max={float(arr.max()):.6g}."
        )
    return arr


def _validate_top_fraction(top_fraction: float) -> float:
    if (
        isinstance(top_fraction, bool)
        or not isinstance(top_fraction, (int, float))
        or not np.isfinite(top_fraction)
        or top_fraction <= 0.0
        or top_fraction > 1.0
    ):
        raise ValueError(f"top_fraction must lie in (0.0, 1.0]; got {top_fraction!r}.")
    return float(top_fraction)


def _select_top_k_indices(
    scores: npt.NDArray[np.float64],
    *,
    top_fraction: float,
    tie_breaker_keys: Sequence[str] | npt.NDArray[np.str_] | None = None,
) -> npt.NDArray[np.intp]:
    """Return the exact top-``K`` indices with deterministic ascending tie-breaking."""
    frac = _validate_top_fraction(top_fraction)
    k = max(1, int(np.floor(frac * float(scores.size))))

    if tie_breaker_keys is not None:
        keys_arr = np.asarray(tie_breaker_keys, dtype=np.str_)
        if keys_arr.ndim != 1 or keys_arr.size != scores.size:
            raise ValueError(
                f"tie_breaker_keys must be a 1-D sequence of length {scores.size}; "
                f"got shape {keys_arr.shape}."
            )
        # np.lexsort uses last key as primary (-scores asc) and first key as secondary (keys asc).
        order = np.lexsort((keys_arr, -scores))
    else:
        order = np.argsort(-scores, kind="mergesort")

    return order[:k]


def roc_auc_score_binary(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_score: Sequence[float] | npt.NDArray[Any],
) -> float:
    """Compute exact binary ROC-AUC using average mid-ranks on tied scores."""
    y = _to_binary_labels(y_true)
    scores = _to_finite_scores(y_score, expected_len=y.size)

    n_pos = int(np.sum(y == 1))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"ROC-AUC is undefined when only one class is present (n_pos={n_pos}, n_neg={n_neg})."
        )

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y[order]

    # Identify tie-group boundaries [bounds[i], bounds[i+1]).
    diffs = np.concatenate(([True], sorted_scores[1:] != sorted_scores[:-1], [True]))
    bounds = np.flatnonzero(diffs)

    ranks = np.empty(y.size, dtype=np.float64)
    for idx in range(bounds.size - 1):
        start = int(bounds[idx])
        end = int(bounds[idx + 1])
        # 1-based inclusive range [start + 1, end] has average (start + 1 + end) / 2.
        ranks[start:end] = 0.5 * float(start + 1 + end)

    pos_rank_sum = float(np.sum(ranks[sorted_y == 1]))
    auc = (pos_rank_sum - (float(n_pos) * float(n_pos + 1) * 0.5)) / (float(n_pos) * float(n_neg))
    return float(auc)


def pr_auc_average_precision(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_score: Sequence[float] | npt.NDArray[Any],
) -> float:
    """Compute exact step-function Average Precision collapsing tied score levels.

    Formula:
        ``AP = sum_{k=1..M} (R_k - R_{k-1}) * P_k``
    where ``k`` indexes strictly decreasing distinct score thresholds, ``R_0 = 0``,
    and all observations sharing an identical predicted score enter the threshold
    step simultaneously (preventing arbitrary tie-order variance or trapezoidal
    over-estimation on cold-start constant rates).
    """
    y = _to_binary_labels(y_true)
    scores = _to_finite_scores(y_score, expected_len=y.size)

    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        raise ValueError("PR-AUC (Average Precision) is undefined when n_pos == 0.")

    # Sort descending by score.
    desc_order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[desc_order]
    sorted_y = y[desc_order].astype(np.int64)

    # Indices of the last element of each distinct score group.
    group_ends = np.flatnonzero(np.concatenate((sorted_scores[:-1] != sorted_scores[1:], [True])))

    cum_tp_all = np.cumsum(sorted_y, dtype=np.float64)
    tp_at_threshold = cum_tp_all[group_ends]
    count_at_threshold = (group_ends + 1).astype(np.float64)

    precision_at_threshold = tp_at_threshold / count_at_threshold
    recall_at_threshold = tp_at_threshold / float(n_pos)
    prev_recall = np.concatenate(([0.0], recall_at_threshold[:-1]))

    return float(np.sum((recall_at_threshold - prev_recall) * precision_at_threshold))


def pr_auc_lift(pr_auc: float, prevalence: float) -> float:
    """Compute PR-AUC enrichment lift ``pr_auc / prevalence`` over random baseline."""
    if (
        isinstance(pr_auc, bool)
        or not isinstance(pr_auc, (int, float))
        or not np.isfinite(pr_auc)
        or pr_auc < 0.0
        or pr_auc > 1.0
    ):
        raise ValueError(f"pr_auc must lie in [0.0, 1.0]; got {pr_auc!r}.")
    if (
        isinstance(prevalence, bool)
        or not isinstance(prevalence, (int, float))
        or not np.isfinite(prevalence)
        or prevalence <= 0.0
        or prevalence > 1.0
    ):
        raise ValueError(f"prevalence must lie in (0.0, 1.0]; got {prevalence!r}.")
    return float(float(pr_auc) / float(prevalence))


def log_loss_binary(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_prob: Sequence[float] | npt.NDArray[Any],
    *,
    eps: float = DEFAULT_LOG_LOSS_EPS,
) -> float:
    """Compute binary cross-entropy with explicit clipping ``[eps, 1 - eps]``."""
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not np.isfinite(eps)
        or eps <= 0.0
        or eps >= 0.5
    ):
        raise ValueError(f"eps must lie strictly in (0.0, 0.5); got {eps!r}.")

    y = _to_binary_labels(y_true).astype(np.float64)
    probs = _to_finite_scores(
        y_prob,
        expected_len=y.size,
        require_probability_bounds=True,
        field_name="y_prob",
    )
    eps_f = float(eps)
    p_pos = np.clip(probs, eps_f, 1.0 - eps_f)
    p_neg = np.clip(1.0 - probs, eps_f, 1.0 - eps_f)
    loss = -(y * np.log(p_pos) + (1.0 - y) * np.log(p_neg))
    return float(np.mean(loss))


def brier_score(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_prob: Sequence[float] | npt.NDArray[Any],
) -> float:
    """Compute mean squared probability error ``mean((y_prob - y_true) ** 2)``."""
    y = _to_binary_labels(y_true).astype(np.float64)
    probs = _to_finite_scores(
        y_prob,
        expected_len=y.size,
        require_probability_bounds=True,
        field_name="y_prob",
    )
    return float(np.mean((probs - y) ** 2))


def brier_skill_score(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_prob: Sequence[float] | npt.NDArray[Any],
    *,
    reference_prevalence: float | Sequence[float] | npt.NDArray[Any],
) -> float:
    """Compute ``1 - Brier(y_prob) / Brier(reference_prevalence)``.

    Args:
        y_true: Realized binary labels ``{0, 1}``.
        y_prob: Predicted probabilities in ``[0.0, 1.0]``.
        reference_prevalence: Scalar baseline prevalence (e.g. a fold's causal
            training prevalence or realized evaluation mean) or a 1-D per-row
            baseline probability array (e.g. each fold's strictly causal prior
            training prevalence across pooled 2025 folds).
    """
    y = _to_binary_labels(y_true).astype(np.float64)
    probs = _to_finite_scores(
        y_prob,
        expected_len=y.size,
        require_probability_bounds=True,
        field_name="y_prob",
    )

    if isinstance(reference_prevalence, (int, float)) and not isinstance(
        reference_prevalence, bool
    ):
        ref_scalar = float(reference_prevalence)
        if not np.isfinite(ref_scalar) or ref_scalar < 0.0 or ref_scalar > 1.0:
            raise ValueError(
                f"reference_prevalence scalar must lie in [0.0, 1.0]; got {reference_prevalence!r}."
            )
        ref_brier = float(np.mean((ref_scalar - y) ** 2))
    else:
        ref_arr = _to_finite_scores(
            reference_prevalence,  # type: ignore[arg-type]
            expected_len=y.size,
            require_probability_bounds=True,
            field_name="reference_prevalence",
        )
        ref_brier = float(np.mean((ref_arr - y) ** 2))

    if ref_brier <= 0.0:
        raise ValueError(
            f"Reference Brier score must be > 0 to compute BSS; got ref_brier={ref_brier!r}."
        )
    model_brier = float(np.mean((probs - y) ** 2))
    return float(1.0 - (model_brier / ref_brier))


@dataclass(frozen=True)
class CalibrationBin:
    """Single bin of a reliability diagram / calibration curve."""

    bin_index: int
    lower_edge: float
    upper_edge: float
    count: int
    fraction: float
    mean_predicted_prob: float | None
    empirical_positive_rate: float | None
    abs_calibration_gap: float | None
    signed_calibration_gap: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "abs_calibration_gap": self.abs_calibration_gap,
            "bin_index": self.bin_index,
            "count": self.count,
            "empirical_positive_rate": self.empirical_positive_rate,
            "fraction": self.fraction,
            "lower_edge": self.lower_edge,
            "mean_predicted_prob": self.mean_predicted_prob,
            "signed_calibration_gap": self.signed_calibration_gap,
            "upper_edge": self.upper_edge,
        }


@dataclass(frozen=True)
class CalibrationCurve:
    """Structured reliability curve carrying bin statistics, scalar ECE, and MCE."""

    strategy: EceStrategy
    requested_n_bins: int
    actual_n_bins: int
    non_empty_bins: int
    total_count: int
    ece: float
    mce: float
    bins: tuple[CalibrationBin, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "actual_n_bins": self.actual_n_bins,
            "bins": [b.to_dict() for b in self.bins],
            "ece": self.ece,
            "mce": self.mce,
            "non_empty_bins": self.non_empty_bins,
            "requested_n_bins": self.requested_n_bins,
            "strategy": self.strategy,
            "total_count": self.total_count,
        }


def compute_calibration_curve(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_prob: Sequence[float] | npt.NDArray[Any],
    *,
    n_bins: int = DEFAULT_ECE_N_BINS,
    strategy: EceStrategy = PRIMARY_ECE_STRATEGY,
) -> CalibrationCurve:
    """Compute a bin-by-bin reliability curve, sample-weighted ECE, and MCE.

    Bin partition semantics (bin 0 closed on both ends; bins ``b > 0`` left-open):
    - ``strategy="uniform"``: equal-width edges ``np.linspace(0.0, 1.0, n_bins + 1)``,
      giving ``[0, 1/B], (1/B, 2/B], ..., ((B-1)/B, 1]``. Empty bins are preserved
      with ``count=0`` and ``None`` summary rates.
    - ``strategy="quantile"``: empirical equal-frequency edges
      ``np.unique(np.quantile(probs, np.linspace(0.0, 1.0, n_bins + 1)))``,
      collapsing duplicate quantile edges cleanly.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be an integer >= 1; got {n_bins!r}.")
    if strategy not in ("uniform", "quantile"):
        raise ValueError(f"strategy must be 'uniform' or 'quantile'; got {strategy!r}.")

    y = _to_binary_labels(y_true).astype(np.float64)
    probs = _to_finite_scores(
        y_prob,
        expected_len=y.size,
        require_probability_bounds=True,
        field_name="y_prob",
    )
    total_n = int(y.size)

    if n_bins == 1:
        edges = (
            np.array([0.0, 1.0], dtype=np.float64)
            if strategy == "uniform"
            else np.array([float(np.min(probs)), float(np.max(probs))], dtype=np.float64)
        )
        bin_ids = np.zeros(total_n, dtype=np.intp)
        num_actual_bins = 1
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
        interior = edges[1:-1]
        # side="left" places x <= interior[0] in bin 0, interior[0] < x <= interior[1] in bin 1...
        bin_ids = np.searchsorted(interior, probs, side="left")
        num_actual_bins = n_bins
    else:
        raw_edges = np.quantile(probs, np.linspace(0.0, 1.0, n_bins + 1))
        unique_edges = np.unique(raw_edges).astype(np.float64)
        if unique_edges.size <= 2:
            edges = np.array([float(unique_edges[0]), float(unique_edges[-1])], dtype=np.float64)
            bin_ids = np.zeros(total_n, dtype=np.intp)
            num_actual_bins = 1
        else:
            edges = unique_edges
            interior = unique_edges[1:-1]
            bin_ids = np.searchsorted(interior, probs, side="left")
            num_actual_bins = int(interior.size + 1)

    counts = np.bincount(bin_ids, minlength=num_actual_bins)
    prob_sums = np.bincount(bin_ids, weights=probs, minlength=num_actual_bins)
    label_sums = np.bincount(bin_ids, weights=y, minlength=num_actual_bins)

    curve_bins: list[CalibrationBin] = []
    ece_acc = 0.0
    mce_val = 0.0
    non_empty_count = 0

    for idx in range(num_actual_bins):
        cnt = int(counts[idx])
        frac = float(cnt) / float(total_n)
        lower = float(edges[idx])
        upper = float(edges[idx + 1])

        if cnt > 0:
            non_empty_count += 1
            mean_p = float(prob_sums[idx]) / float(cnt)
            mean_y = float(label_sums[idx]) / float(cnt)
            signed_gap = mean_p - mean_y
            abs_gap = abs(signed_gap)
            ece_acc += frac * abs_gap
            if abs_gap > mce_val:
                mce_val = abs_gap
            curve_bins.append(
                CalibrationBin(
                    bin_index=idx,
                    lower_edge=lower,
                    upper_edge=upper,
                    count=cnt,
                    fraction=frac,
                    mean_predicted_prob=mean_p,
                    empirical_positive_rate=mean_y,
                    abs_calibration_gap=abs_gap,
                    signed_calibration_gap=signed_gap,
                )
            )
        else:
            curve_bins.append(
                CalibrationBin(
                    bin_index=idx,
                    lower_edge=lower,
                    upper_edge=upper,
                    count=0,
                    fraction=0.0,
                    mean_predicted_prob=None,
                    empirical_positive_rate=None,
                    abs_calibration_gap=None,
                    signed_calibration_gap=None,
                )
            )

    return CalibrationCurve(
        strategy=strategy,
        requested_n_bins=n_bins,
        actual_n_bins=num_actual_bins,
        non_empty_bins=non_empty_count,
        total_count=total_n,
        ece=float(ece_acc),
        mce=float(mce_val),
        bins=tuple(curve_bins),
    )


def expected_calibration_error(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_prob: Sequence[float] | npt.NDArray[Any],
    *,
    n_bins: int = DEFAULT_ECE_N_BINS,
    strategy: EceStrategy = PRIMARY_ECE_STRATEGY,
) -> float:
    """Compute sample-weighted Expected Calibration Error ``sum_b (n_b / N) |p_b - y_b|``.

    Delegates directly to :func:`compute_calibration_curve` so scalar ECE and
    logged reliability curves are mathematically guaranteed to agree.
    """
    return compute_calibration_curve(y_true, y_prob, n_bins=n_bins, strategy=strategy).ece


def precision_at_k_fraction(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_score: Sequence[float] | npt.NDArray[Any],
    *,
    top_fraction: float = DEFAULT_PRECISION_AT_K_FRACTION,
    tie_breaker_keys: Sequence[str] | npt.NDArray[np.str_] | None = None,
) -> float:
    """Compute Precision@K for ``K = max(1, floor(top_fraction * N))``.

    Ties at the score cutoff are broken deterministically in ascending lexical
    order of ``tie_breaker_keys`` (e.g. ``flight_key``), or by ascending input
    position when ``tie_breaker_keys`` is ``None``.
    """
    y = _to_binary_labels(y_true).astype(np.float64)
    scores = _to_finite_scores(y_score, expected_len=y.size)
    top_idx = _select_top_k_indices(
        scores,
        top_fraction=top_fraction,
        tie_breaker_keys=tie_breaker_keys,
    )
    return float(np.mean(y[top_idx]))


def recall_at_k_fraction(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_score: Sequence[float] | npt.NDArray[Any],
    *,
    top_fraction: float = DEFAULT_PRECISION_AT_K_FRACTION,
    tie_breaker_keys: Sequence[str] | npt.NDArray[np.str_] | None = None,
) -> float:
    """Compute Recall@K for ``K = max(1, floor(top_fraction * N))``.

    Raises :class:`ValueError` when ``y_true`` contains zero positive labels.
    """
    y = _to_binary_labels(y_true)
    scores = _to_finite_scores(y_score, expected_len=y.size)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        raise ValueError("Recall@K is undefined when n_pos == 0.")

    top_idx = _select_top_k_indices(
        scores,
        top_fraction=top_fraction,
        tie_breaker_keys=tie_breaker_keys,
    )
    hits = int(np.sum(y[top_idx] == 1))
    return float(hits) / float(n_pos)


@dataclass(frozen=True)
class DailyPrecisionSummary:
    """Per-day Precision@K queue-capacity statistics grouped by BRT calendar date."""

    top_fraction: float
    day_count: int
    total_rows: int
    total_alerts: int
    total_hits: int
    mean_daily_queue_size: float
    unweighted_mean: float
    queue_weighted_mean: float
    median: float
    std: float
    p10: float
    p90: float
    min_precision: float
    max_precision: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        return {
            "day_count": self.day_count,
            "max_precision": self.max_precision,
            "mean_daily_queue_size": self.mean_daily_queue_size,
            "median": self.median,
            "min_precision": self.min_precision,
            "p10": self.p10,
            "p90": self.p90,
            "queue_weighted_mean": self.queue_weighted_mean,
            "std": self.std,
            "top_fraction": self.top_fraction,
            "total_alerts": self.total_alerts,
            "total_hits": self.total_hits,
            "total_rows": self.total_rows,
            "unweighted_mean": self.unweighted_mean,
        }


def daily_precision_at_k_summary(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_score: Sequence[float] | npt.NDArray[Any],
    brt_dates: Sequence[date | str] | npt.NDArray[Any],
    *,
    top_fraction: float = DEFAULT_PRECISION_AT_K_FRACTION,
    tie_breaker_keys: Sequence[str] | npt.NDArray[np.str_] | None = None,
) -> DailyPrecisionSummary:
    """Compute per-day Precision@K summary across unique BRT calendar dates.

    For each active BRT calendar day ``d`` with ``N_d >= 1`` flights, selects
    ``K_d = max(1, floor(top_fraction * N_d))`` flights using deterministic
    ascending tie-breaking on ``tie_breaker_keys``.
    """
    frac = _validate_top_fraction(top_fraction)
    y = _to_binary_labels(y_true)
    scores = _to_finite_scores(y_score, expected_len=y.size)

    day_tokens = np.array(
        [d.isoformat() if isinstance(d, date) else str(d) for d in brt_dates],
        dtype=np.str_,
    )
    if day_tokens.ndim != 1 or day_tokens.size != y.size:
        raise ValueError(f"brt_dates must have length {y.size}; got shape {day_tokens.shape}.")

    keys_arr: npt.NDArray[np.str_] | None = None
    if tie_breaker_keys is not None:
        keys_arr = np.asarray(tie_breaker_keys, dtype=np.str_)
        if keys_arr.ndim != 1 or keys_arr.size != y.size:
            raise ValueError(
                f"tie_breaker_keys must have length {y.size}; got shape {keys_arr.shape}."
            )

    # Sort by day_token once so per-day slices run in O(N log N) total time.
    day_order = np.argsort(day_tokens, kind="mergesort")
    sorted_days = day_tokens[day_order]
    sorted_y = y[day_order]
    sorted_scores = scores[day_order]
    sorted_keys = keys_arr[day_order] if keys_arr is not None else None

    bounds = np.flatnonzero(np.concatenate(([True], sorted_days[1:] != sorted_days[:-1], [True])))
    n_days = int(bounds.size - 1)

    daily_precisions = np.empty(n_days, dtype=np.float64)
    daily_queue_sizes = np.empty(n_days, dtype=np.int64)
    daily_hits = np.empty(n_days, dtype=np.int64)

    for idx in range(n_days):
        start = int(bounds[idx])
        end = int(bounds[idx + 1])
        day_y = sorted_y[start:end]
        day_scores = sorted_scores[start:end]
        day_keys = sorted_keys[start:end] if sorted_keys is not None else None

        top_idx = _select_top_k_indices(
            day_scores,
            top_fraction=frac,
            tie_breaker_keys=day_keys,
        )
        k_d = int(top_idx.size)
        hits_d = int(np.sum(day_y[top_idx] == 1))
        daily_queue_sizes[idx] = k_d
        daily_hits[idx] = hits_d
        daily_precisions[idx] = float(hits_d) / float(k_d)

    total_alerts = int(np.sum(daily_queue_sizes))
    total_hits = int(np.sum(daily_hits))

    return DailyPrecisionSummary(
        top_fraction=frac,
        day_count=n_days,
        total_rows=int(y.size),
        total_alerts=total_alerts,
        total_hits=total_hits,
        mean_daily_queue_size=float(np.mean(daily_queue_sizes)),
        unweighted_mean=float(np.mean(daily_precisions)),
        queue_weighted_mean=float(total_hits) / float(total_alerts),
        median=float(np.median(daily_precisions)),
        std=float(np.std(daily_precisions, ddof=0)),
        p10=float(np.quantile(daily_precisions, 0.10)),
        p90=float(np.quantile(daily_precisions, 0.90)),
        min_precision=float(np.min(daily_precisions)),
        max_precision=float(np.max(daily_precisions)),
    )


def mean_daily_precision_at_k_fraction(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_score: Sequence[float] | npt.NDArray[Any],
    brt_dates: Sequence[date | str] | npt.NDArray[Any],
    *,
    top_fraction: float = DEFAULT_PRECISION_AT_K_FRACTION,
    tie_breaker_keys: Sequence[str] | npt.NDArray[np.str_] | None = None,
) -> float:
    """Compute unweighted mean daily Precision@K across unique BRT calendar dates."""
    return daily_precision_at_k_summary(
        y_true,
        y_score,
        brt_dates,
        top_fraction=top_fraction,
        tie_breaker_keys=tie_breaker_keys,
    ).unweighted_mean


@dataclass(frozen=True)
class EvaluationMetricBundle:
    """Complete canonical evaluation summary for one fold or pooled evaluation set."""

    row_count: int
    positive_count: int
    prevalence: float
    roc_auc: float
    pr_auc: float
    pr_auc_lift: float
    log_loss: float
    brier: float
    bss_causal_prior: float
    bss_realized: float
    ece_quantile_10: float
    mce_quantile_10: float
    ece_uniform_10: float
    mce_uniform_10: float
    top_fraction: float
    top_k_count: int
    precision_at_5pct_pooled: float
    recall_at_5pct_pooled: float
    daily_precision: DailyPrecisionSummary
    calibration_curve_quantile: CalibrationCurve
    calibration_curve_uniform: CalibrationCurve

    def to_flat_metrics(self, *, prefix: str = "") -> dict[str, float]:
        """Return flat scalar metrics keyed for MLflow ``log_metrics`` / ``log_batch``."""
        p = f"{prefix}/" if prefix else ""
        return {
            f"{p}brier": self.brier,
            f"{p}bss_causal_prior": self.bss_causal_prior,
            f"{p}bss_realized": self.bss_realized,
            f"{p}daily_day_count": float(self.daily_precision.day_count),
            f"{p}daily_queue_size_mean": self.daily_precision.mean_daily_queue_size,
            f"{p}ece_quantile_10": self.ece_quantile_10,
            f"{p}ece_uniform_10": self.ece_uniform_10,
            f"{p}log_loss": self.log_loss,
            f"{p}mce_quantile_10": self.mce_quantile_10,
            f"{p}mce_uniform_10": self.mce_uniform_10,
            f"{p}pr_auc": self.pr_auc,
            f"{p}pr_auc_lift": self.pr_auc_lift,
            f"{p}precision_at_5pct_daily_mean": self.daily_precision.unweighted_mean,
            f"{p}precision_at_5pct_daily_median": self.daily_precision.median,
            f"{p}precision_at_5pct_daily_p10": self.daily_precision.p10,
            f"{p}precision_at_5pct_daily_p90": self.daily_precision.p90,
            f"{p}precision_at_5pct_daily_std": self.daily_precision.std,
            f"{p}precision_at_5pct_daily_weighted": self.daily_precision.queue_weighted_mean,
            f"{p}precision_at_5pct_pooled": self.precision_at_5pct_pooled,
            f"{p}recall_at_5pct_pooled": self.recall_at_5pct_pooled,
            f"{p}roc_auc": self.roc_auc,
            f"{p}top_k_count": float(self.top_k_count),
            f"{p}val_positives": float(self.positive_count),
            f"{p}val_prevalence": self.prevalence,
            f"{p}val_rows": float(self.row_count),
        }

    def to_dict(self, *, include_calibration_curves: bool = False) -> dict[str, Any]:
        """Serialize to a deterministic JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "brier": self.brier,
            "bss_causal_prior": self.bss_causal_prior,
            "bss_realized": self.bss_realized,
            "daily_precision": self.daily_precision.to_dict(),
            "ece_quantile_10": self.ece_quantile_10,
            "ece_uniform_10": self.ece_uniform_10,
            "log_loss": self.log_loss,
            "mce_quantile_10": self.mce_quantile_10,
            "mce_uniform_10": self.mce_uniform_10,
            "positive_count": self.positive_count,
            "pr_auc": self.pr_auc,
            "pr_auc_lift": self.pr_auc_lift,
            "precision_at_5pct_pooled": self.precision_at_5pct_pooled,
            "prevalence": self.prevalence,
            "recall_at_5pct_pooled": self.recall_at_5pct_pooled,
            "roc_auc": self.roc_auc,
            "row_count": self.row_count,
            "top_fraction": self.top_fraction,
            "top_k_count": self.top_k_count,
        }
        if include_calibration_curves:
            payload["calibration_curve_quantile"] = self.calibration_curve_quantile.to_dict()
            payload["calibration_curve_uniform"] = self.calibration_curve_uniform.to_dict()
        return payload


def evaluate_binary_predictions(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_prob: Sequence[float] | npt.NDArray[Any],
    *,
    causal_reference_prevalence: float | Sequence[float] | npt.NDArray[Any],
    brt_dates: Sequence[date | str] | npt.NDArray[Any],
    tie_breaker_keys: Sequence[str] | npt.NDArray[np.str_] | None = None,
    top_fraction: float = DEFAULT_PRECISION_AT_K_FRACTION,
    ece_n_bins: int = DEFAULT_ECE_N_BINS,
    log_loss_eps: float = DEFAULT_LOG_LOSS_EPS,
) -> EvaluationMetricBundle:
    """Compute the full canonical metric suite and both raw calibration curves."""
    y = _to_binary_labels(y_true)
    probs = _to_finite_scores(
        y_prob,
        expected_len=y.size,
        require_probability_bounds=True,
        field_name="y_prob",
    )
    frac = _validate_top_fraction(top_fraction)

    n_rows = int(y.size)
    n_pos = int(np.sum(y == 1))
    prevalence = float(n_pos) / float(n_rows)

    roc = roc_auc_score_binary(y, probs)
    pr = pr_auc_average_precision(y, probs)
    lift = pr_auc_lift(pr, prevalence)
    ll = log_loss_binary(y, probs, eps=log_loss_eps)
    bs = brier_score(y, probs)
    bss_causal = brier_skill_score(
        y,
        probs,
        reference_prevalence=causal_reference_prevalence,
    )
    bss_realized = brier_skill_score(
        y,
        probs,
        reference_prevalence=prevalence,
    )

    curve_q = compute_calibration_curve(y, probs, n_bins=ece_n_bins, strategy=PRIMARY_ECE_STRATEGY)
    curve_u = compute_calibration_curve(
        y, probs, n_bins=ece_n_bins, strategy=COMPANION_ECE_STRATEGY
    )

    top_idx = _select_top_k_indices(
        probs,
        top_fraction=frac,
        tie_breaker_keys=tie_breaker_keys,
    )
    top_k_count = int(top_idx.size)
    top_hits = int(np.sum(y[top_idx] == 1))
    p_at_k = float(top_hits) / float(top_k_count)
    r_at_k = float(top_hits) / float(n_pos)

    daily = daily_precision_at_k_summary(
        y,
        probs,
        brt_dates,
        top_fraction=frac,
        tie_breaker_keys=tie_breaker_keys,
    )

    return EvaluationMetricBundle(
        row_count=n_rows,
        positive_count=n_pos,
        prevalence=prevalence,
        roc_auc=roc,
        pr_auc=pr,
        pr_auc_lift=lift,
        log_loss=ll,
        brier=bs,
        bss_causal_prior=bss_causal,
        bss_realized=bss_realized,
        ece_quantile_10=curve_q.ece,
        mce_quantile_10=curve_q.mce,
        ece_uniform_10=curve_u.ece,
        mce_uniform_10=curve_u.mce,
        top_fraction=frac,
        top_k_count=top_k_count,
        precision_at_5pct_pooled=p_at_k,
        recall_at_5pct_pooled=r_at_k,
        daily_precision=daily,
        calibration_curve_quantile=curve_q,
        calibration_curve_uniform=curve_u,
    )


@dataclass(frozen=True)
class ThresholdOperatingPointMetrics:
    """Operational gate metrics for one ``(C_FP, C_FN)`` / ``t*`` operating point."""

    cost_fp: float
    cost_fn: float
    fn_to_fp_ratio: float
    threshold: float
    is_selected: bool
    total_flights: int
    total_positives: int
    prevalence: float
    alerted_flights: int
    discarded_flights: int
    tp: int
    fp: int
    fn: int
    tn: int
    share_discarded: float
    share_alerted: float
    alerts_per_1000_flights: float
    precision: float
    recall: float
    f1: float
    precision_lift: float
    active_brt_days: int
    flights_per_day_mean: float
    positives_per_day_mean: float
    alerts_per_day_mean: float
    alerts_per_day_std: float
    alerts_per_day_min: int
    alerts_per_day_p10: float
    alerts_per_day_median: float
    alerts_per_day_p90: float
    alerts_per_day_max: int
    tp_per_day_mean: float
    fp_per_day_mean: float
    zero_alert_days: int
    expected_cost_per_flight: float
    never_alert_cost_per_flight: float
    always_alert_cost_per_flight: float
    best_trivial_policy: str
    best_trivial_cost_per_flight: float
    expected_cost_reduction_vs_trivial: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize operating point metrics to a JSON-safe dictionary."""
        return {
            "active_brt_days": self.active_brt_days,
            "alerted_flights": self.alerted_flights,
            "alerts_per_1000_flights": self.alerts_per_1000_flights,
            "alerts_per_day_max": self.alerts_per_day_max,
            "alerts_per_day_mean": self.alerts_per_day_mean,
            "alerts_per_day_median": self.alerts_per_day_median,
            "alerts_per_day_min": self.alerts_per_day_min,
            "alerts_per_day_p10": self.alerts_per_day_p10,
            "alerts_per_day_p90": self.alerts_per_day_p90,
            "alerts_per_day_std": self.alerts_per_day_std,
            "always_alert_cost_per_flight": self.always_alert_cost_per_flight,
            "best_trivial_cost_per_flight": self.best_trivial_cost_per_flight,
            "best_trivial_policy": self.best_trivial_policy,
            "cost_fn": self.cost_fn,
            "cost_fp": self.cost_fp,
            "discarded_flights": self.discarded_flights,
            "expected_cost_per_flight": self.expected_cost_per_flight,
            "expected_cost_reduction_vs_trivial": self.expected_cost_reduction_vs_trivial,
            "f1": self.f1,
            "flights_per_day_mean": self.flights_per_day_mean,
            "fn": self.fn,
            "fn_to_fp_ratio": self.fn_to_fp_ratio,
            "fp": self.fp,
            "fp_per_day_mean": self.fp_per_day_mean,
            "is_selected": self.is_selected,
            "never_alert_cost_per_flight": self.never_alert_cost_per_flight,
            "positives_per_day_mean": self.positives_per_day_mean,
            "precision": self.precision,
            "precision_lift": self.precision_lift,
            "prevalence": self.prevalence,
            "recall": self.recall,
            "share_alerted": self.share_alerted,
            "share_discarded": self.share_discarded,
            "threshold": self.threshold,
            "tn": self.tn,
            "total_flights": self.total_flights,
            "total_positives": self.total_positives,
            "tp": self.tp,
            "tp_per_day_mean": self.tp_per_day_mean,
            "zero_alert_days": self.zero_alert_days,
        }


def encode_brt_day_indices(
    dep_dates: Sequence[str] | npt.NDArray[Any],
) -> tuple[npt.NDArray[np.intp], int]:
    """Encode BRT calendar date strings into compact indices ``[0, active_days)``."""
    unique_dates, inverse = np.unique(np.asarray(dep_dates, dtype=object), return_inverse=True)
    return inverse.astype(np.intp, copy=False), int(unique_dates.size)


def evaluate_threshold_operating_point(
    y_true: npt.NDArray[np.int8],
    calibrated_prob: npt.NDArray[np.float64],
    day_indices: npt.NDArray[np.intp],
    *,
    active_brt_days: int,
    costs: CostParameters,
    is_selected: bool = False,
) -> ThresholdOperatingPointMetrics:
    """Compute exact gate, confusion, daily-volume, and Bayes-cost metrics for one ``(C_FP, C_FN)``.

    Args:
        y_true: 1-D binary outcome array in ``{0, 1}``.
        calibrated_prob: 1-D calibrated probability array in ``[0.0, 1.0]``.
        day_indices: 1-D integer array in ``[0, active_brt_days)`` indexing each
            row's BRT calendar date so zero-alert active days are always included
            in daily distribution statistics.
        active_brt_days: Total count of distinct active BRT days (``>= 1``).
        costs: Strictly positive :class:`CostParameters` defining ``t*``.
        is_selected: Whether this cost ratio is the selected production ratio.
    """
    if y_true.ndim != 1 or calibrated_prob.ndim != 1 or day_indices.ndim != 1:
        raise ValueError("y_true, calibrated_prob, and day_indices must be 1-D arrays.")
    n_total = int(y_true.size)
    if n_total == 0 or calibrated_prob.size != n_total or day_indices.size != n_total:
        raise ValueError(
            "y_true, calibrated_prob, and day_indices must be non-empty arrays of equal length."
        )
    if active_brt_days <= 0:
        raise ValueError(f"active_brt_days must be >= 1; got {active_brt_days}.")

    threshold = costs.optimal_threshold
    alerted = calibrated_prob >= threshold
    positives = y_true == 1

    alerted_flights = int(np.sum(alerted))
    discarded_flights = n_total - alerted_flights
    total_positives = int(np.sum(positives))
    tp = int(np.sum(alerted & positives))
    fp = alerted_flights - tp
    fn = total_positives - tp
    tn = discarded_flights - fn

    prevalence = total_positives / n_total
    share_alerted = alerted_flights / n_total
    share_discarded = discarded_flights / n_total
    alerts_per_1000 = 1000.0 * share_alerted

    precision = (tp / alerted_flights) if alerted_flights > 0 else 0.0
    recall = (tp / total_positives) if total_positives > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    precision_lift = (precision / prevalence) if prevalence > 0.0 else 0.0

    daily_alerts = np.bincount(
        day_indices,
        weights=alerted.astype(np.int64),
        minlength=active_brt_days,
    ).astype(np.int64)
    daily_alerts_f = daily_alerts.astype(np.float64)

    alerts_per_day_mean = float(np.mean(daily_alerts_f))
    alerts_per_day_std = float(np.std(daily_alerts_f, ddof=0))
    alerts_per_day_min = int(np.min(daily_alerts))
    alerts_per_day_p10 = float(np.quantile(daily_alerts_f, 0.10))
    alerts_per_day_median = float(np.median(daily_alerts_f))
    alerts_per_day_p90 = float(np.quantile(daily_alerts_f, 0.90))
    alerts_per_day_max = int(np.max(daily_alerts))
    zero_alert_days = int(np.sum(daily_alerts == 0))

    expected_cost = (costs.cost_fp * fp + costs.cost_fn * fn) / n_total
    never_alert_cost = (costs.cost_fn * total_positives) / n_total
    always_alert_cost = (costs.cost_fp * (n_total - total_positives)) / n_total
    if never_alert_cost <= always_alert_cost:
        best_trivial_policy = "never_alert"
        best_trivial_cost = never_alert_cost
    else:
        best_trivial_policy = "always_alert"
        best_trivial_cost = always_alert_cost

    cost_reduction = 1.0 - (expected_cost / best_trivial_cost) if best_trivial_cost > 0.0 else 0.0

    return ThresholdOperatingPointMetrics(
        cost_fp=costs.cost_fp,
        cost_fn=costs.cost_fn,
        fn_to_fp_ratio=costs.fn_to_fp_ratio,
        threshold=threshold,
        is_selected=is_selected,
        total_flights=n_total,
        total_positives=total_positives,
        prevalence=prevalence,
        alerted_flights=alerted_flights,
        discarded_flights=discarded_flights,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        share_discarded=share_discarded,
        share_alerted=share_alerted,
        alerts_per_1000_flights=alerts_per_1000,
        precision=precision,
        recall=recall,
        f1=f1,
        precision_lift=precision_lift,
        active_brt_days=active_brt_days,
        flights_per_day_mean=n_total / active_brt_days,
        positives_per_day_mean=total_positives / active_brt_days,
        alerts_per_day_mean=alerts_per_day_mean,
        alerts_per_day_std=alerts_per_day_std,
        alerts_per_day_min=alerts_per_day_min,
        alerts_per_day_p10=alerts_per_day_p10,
        alerts_per_day_median=alerts_per_day_median,
        alerts_per_day_p90=alerts_per_day_p90,
        alerts_per_day_max=alerts_per_day_max,
        tp_per_day_mean=tp / active_brt_days,
        fp_per_day_mean=fp / active_brt_days,
        zero_alert_days=zero_alert_days,
        expected_cost_per_flight=expected_cost,
        never_alert_cost_per_flight=never_alert_cost,
        always_alert_cost_per_flight=always_alert_cost,
        best_trivial_policy=best_trivial_policy,
        best_trivial_cost_per_flight=best_trivial_cost,
        expected_cost_reduction_vs_trivial=cost_reduction,
    )
