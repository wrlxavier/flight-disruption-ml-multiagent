"""Pure-NumPy binary classification, ranking, and probability calibration metrics.

All metric implementations are deterministic, free of ``scikit-learn`` and
``pandas`` dependencies, and explicitly handle tied predicted scores:

- :func:`roc_auc_score_binary`: exact Wilcoxon-Mann-Whitney rank-sum statistic
  assigning average mid-ranks to tied scores.
- :func:`pr_auc_average_precision`: exact step-function Average Precision
  ``sum_k (R_k - R_{k-1}) * P_k`` collapsing tied score levels first so constant
  or cold-start tied predictions are order-invariant and free of optimistic
  trapezoidal interpolation artifacts.
- :func:`brier_score` and :func:`brier_skill_score`: quadratic proper scoring
  rule supporting both scalar realized prevalence and per-row causal prior-fold
  training prevalence arrays.
- :func:`expected_calibration_error`: supports explicit ``strategy="uniform"``
  (equal-width bins over ``[0.0, 1.0]``) and ``strategy="quantile"``
  (empirical equal-frequency bins), weighted strictly by bin sample share
  ``n_b / N``.
- :func:`precision_at_k_fraction` and :func:`mean_daily_precision_at_k_fraction`:
  selects ``K = max(1, floor(top_fraction * N))`` with deterministic ascending
  tie-breaking on ``tie_breaker_keys`` (e.g. ``flight_key``), grouping per-day
  views strictly by BRT calendar dates.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

type EceStrategy = Literal["uniform", "quantile"]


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
        reference_prevalence: Scalar baseline prevalence (e.g. realized 2025
            mean) or a 1-D per-row baseline probability array (e.g. each fold's
            strictly causal prior training prevalence).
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


def expected_calibration_error(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_prob: Sequence[float] | npt.NDArray[Any],
    *,
    n_bins: int = 10,
    strategy: EceStrategy = "uniform",
) -> float:
    """Compute sample-weighted Expected Calibration Error ``sum_b (n_b / N) |p_b - y_b|``.

    Args:
        y_true: Realized binary labels ``{0, 1}``.
        y_prob: Predicted probabilities in ``[0.0, 1.0]``.
        n_bins: Number of target bins (``>= 1``; default ``10``).
        strategy: Binning strategy:
            - ``"uniform"``: equal-width intervals across ``[0.0, 1.0]``
              (``[0, 1/B], (1/B, 2/B], ..., ((B-1)/B, 1]``).
            - ``"quantile"``: empirical equal-frequency quantile edges over
              ``y_prob`` (collapsing duplicate quantile edges cleanly).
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

    if n_bins == 1:
        return float(abs(float(np.mean(probs)) - float(np.mean(y))))

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        interior = edges[1:-1]
    else:
        raw_edges = np.quantile(probs, np.linspace(0.0, 1.0, n_bins + 1))
        unique_edges = np.unique(raw_edges)
        if unique_edges.size <= 2:
            return float(abs(float(np.mean(probs)) - float(np.mean(y))))
        interior = unique_edges[1:-1]

    # side="left" places x <= interior[0] in bin 0, interior[0] < x <= interior[1] in bin 1, etc.
    bin_ids = np.searchsorted(interior, probs, side="left")
    num_actual_bins = int(interior.size + 1)

    counts = np.bincount(bin_ids, minlength=num_actual_bins).astype(np.float64)
    prob_sums = np.bincount(bin_ids, weights=probs, minlength=num_actual_bins)
    label_sums = np.bincount(bin_ids, weights=y, minlength=num_actual_bins)

    non_empty = counts > 0.0
    return float(np.sum(np.abs(prob_sums[non_empty] - label_sums[non_empty])) / float(y.size))


def precision_at_k_fraction(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_score: Sequence[float] | npt.NDArray[Any],
    *,
    top_fraction: float = 0.05,
    tie_breaker_keys: Sequence[str] | npt.NDArray[np.str_] | None = None,
) -> float:
    """Compute Precision@K for ``K = max(1, floor(top_fraction * N))``.

    Ties at the score cutoff are broken deterministically in ascending lexical
    order of ``tie_breaker_keys`` (e.g. ``flight_key``), or by ascending input
    position when ``tie_breaker_keys`` is ``None``.
    """
    if (
        isinstance(top_fraction, bool)
        or not isinstance(top_fraction, (int, float))
        or not np.isfinite(top_fraction)
        or top_fraction <= 0.0
        or top_fraction > 1.0
    ):
        raise ValueError(f"top_fraction must lie in (0.0, 1.0]; got {top_fraction!r}.")

    y = _to_binary_labels(y_true).astype(np.float64)
    scores = _to_finite_scores(y_score, expected_len=y.size)

    k = max(1, int(np.floor(float(top_fraction) * float(y.size))))

    if tie_breaker_keys is not None:
        keys_arr = np.asarray(tie_breaker_keys, dtype=np.str_)
        if keys_arr.ndim != 1 or keys_arr.size != y.size:
            raise ValueError(
                f"tie_breaker_keys must be a 1-D sequence of length {y.size}; "
                f"got shape {keys_arr.shape}."
            )
        # np.lexsort uses last key as primary (-scores asc) and first key as secondary (keys asc).
        order = np.lexsort((keys_arr, -scores))
    else:
        order = np.argsort(-scores, kind="mergesort")

    top_idx = order[:k]
    return float(np.mean(y[top_idx]))


def mean_daily_precision_at_k_fraction(
    y_true: Sequence[int | bool] | npt.NDArray[Any],
    y_score: Sequence[float] | npt.NDArray[Any],
    brt_dates: Sequence[date | str] | npt.NDArray[Any],
    *,
    top_fraction: float = 0.05,
    tie_breaker_keys: Sequence[str] | npt.NDArray[np.str_] | None = None,
) -> float:
    """Compute unweighted mean daily Precision@K across unique BRT calendar dates."""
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

    daily_precisions = np.empty(bounds.size - 1, dtype=np.float64)
    for idx in range(bounds.size - 1):
        start = int(bounds[idx])
        end = int(bounds[idx + 1])
        day_keys_slice = sorted_keys[start:end] if sorted_keys is not None else None
        daily_precisions[idx] = precision_at_k_fraction(
            sorted_y[start:end],
            sorted_scores[start:end],
            top_fraction=top_fraction,
            tie_breaker_keys=day_keys_slice,
        )

    return float(np.mean(daily_precisions))
