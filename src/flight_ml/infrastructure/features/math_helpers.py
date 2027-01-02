"""Feature-engineering math helpers and Empirical-Bayes smoothing reference functions.

Kept in ``flight_ml.infrastructure.features`` (rather than ``flight_ml.domain``)
so ``domain`` stays strictly focused on business and causal cutoff invariants
while feature-engineering weights, spherical geometry, and scalar reference
smoothing functions live alongside the Polars feature pipeline.

Global Prior & System Cold-Start Hierarchy (Frozen):
    - **Expanding features (``*_expanding``):** shrink toward the causal
      expanding global mean ``S_global_exp(t) / N_global_exp(t)`` when
      ``N_global_exp(t) > 0``, falling back strictly to the causal neutral
      constant ``0.0`` when ``N_global_exp(t) == 0``.
    - **Rolling window features (``*_30d``, ``*_7d``):** shrink toward the
      same-window causal global mean ``S_global_W(t) / N_global_W(t)`` when
      ``N_global_W(t) > 0``, falling back to ``S_global_exp(t) / N_global_exp(t)``
      when ``N_global_W(t) == 0`` and ``N_global_exp(t) > 0``, and falling back
      strictly to ``0.0`` when ``N_global_exp(t) == 0`` (never using an offline
      or future dataset prevalence).
"""

from __future__ import annotations

import math

from flight_ml.domain import InvalidFeatureParameterError

# IUGG / WGS-84 mean spherical Earth radius in kilometers.
EARTH_MEAN_RADIUS_KM: float = 6371.0088

# Minimum great-circle route distance (km) required to compute block padding ratio.
MIN_VALID_ROUTE_DISTANCE_KM: float = 1.0

# Upper cap (days) on unsigned distance to the nearest Brazilian statutory holiday.
MAX_HOLIDAY_DISTANCE_DAYS: int = 30

# Empirical-Bayes additive smoothing pseudo-counts (m-estimate weights).
ROUTE_SMOOTHING_WEIGHT: float = 20.0
AIRLINE_SMOOTHING_WEIGHT: float = 50.0
AIRLINE_7D_SMOOTHING_WEIGHT: float = 20.0

# Strictly causal neutral system cold-start constants when N_global == 0.
SYSTEM_COLD_START_NEUTRAL_RATE: float = 0.0
SYSTEM_COLD_START_NEUTRAL_MEAN_DELAY_MIN: float = 0.0


def validate_smoothing_weight(
    smoothing_weight: float,
    *,
    field_name: str = "smoothing_weight",
) -> float:
    """Validate that an Empirical-Bayes smoothing weight ``m`` is finite and ``> 0``."""
    if isinstance(smoothing_weight, bool) or not isinstance(smoothing_weight, (int, float)):
        raise InvalidFeatureParameterError(
            f"{field_name} must be a positive finite number; got {type(smoothing_weight).__name__}."
        )
    weight = float(smoothing_weight)
    if not math.isfinite(weight) or weight <= 0.0:
        raise InvalidFeatureParameterError(
            f"{field_name} must be finite and > 0; got {smoothing_weight!r}."
        )
    return weight


def haversine_distance_km(
    lat1_deg: float,
    lon1_deg: float,
    lat2_deg: float,
    lon2_deg: float,
) -> float:
    """Compute great-circle distance in kilometers on WGS-84 mean Earth radius."""
    for name, val in (
        ("lat1_deg", lat1_deg),
        ("lon1_deg", lon1_deg),
        ("lat2_deg", lat2_deg),
        ("lon2_deg", lon2_deg),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise InvalidFeatureParameterError(f"{name} must be a finite real number; got {val!r}.")

    lat1 = math.radians(float(lat1_deg))
    lon1 = math.radians(float(lon1_deg))
    lat2 = math.radians(float(lat2_deg))
    lon2 = math.radians(float(lon2_deg))

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    sin_half_dlat = math.sin(dlat / 2.0)
    sin_half_dlon = math.sin(dlon / 2.0)

    # Parenthesize (sin_half_dlon * sin_half_dlon) to match Polars'
    # ``lat1.cos() * lat2.cos() * (dlon / 2.0).sin().pow(2)`` bit-for-bit.
    a = (sin_half_dlat * sin_half_dlat) + (
        math.cos(lat1) * math.cos(lat2) * (sin_half_dlon * sin_half_dlon)
    )
    a_clamped = min(1.0, max(0.0, a))
    return 2.0 * EARTH_MEAN_RADIUS_KM * math.asin(math.sqrt(a_clamped))


def _validate_binary_counts(
    successes: int,
    trials: int,
    *,
    label: str,
) -> tuple[int, int]:
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise InvalidFeatureParameterError(f"{label}_successes must be an integer.")
    if isinstance(trials, bool) or not isinstance(trials, int):
        raise InvalidFeatureParameterError(f"{label}_trials must be an integer.")
    if trials < 0 or successes < 0 or successes > trials:
        raise InvalidFeatureParameterError(
            f"Invalid {label} counts: require 0 <= successes <= trials, "
            f"got successes={successes}, trials={trials}."
        )
    return successes, trials


def resolve_causal_global_prior_rate(
    *,
    window_global_successes: int,
    window_global_trials: int,
    expanding_global_successes: int | None = None,
    expanding_global_trials: int | None = None,
) -> float:
    """Resolve the frozen causal global prior rate for expanding or rolling windows.

    Hierarchy:
        1. ``window_global_successes / window_global_trials`` when ``> 0``
        2. ``expanding_global_successes / expanding_global_trials`` when ``> 0``
        3. ``SYSTEM_COLD_START_NEUTRAL_RATE`` (``0.0``) when ``N_global == 0``
    """
    win_s, win_n = _validate_binary_counts(
        window_global_successes,
        window_global_trials,
        label="window_global",
    )
    if win_n > 0:
        return win_s / win_n

    if expanding_global_trials is not None or expanding_global_successes is not None:
        if expanding_global_trials is None or expanding_global_successes is None:
            raise InvalidFeatureParameterError(
                "expanding_global_successes and expanding_global_trials must be provided together."
            )
        exp_s, exp_n = _validate_binary_counts(
            expanding_global_successes,
            expanding_global_trials,
            label="expanding_global",
        )
        if exp_n > 0:
            return exp_s / exp_n

    return SYSTEM_COLD_START_NEUTRAL_RATE


def compute_smoothed_rate_scalar(
    *,
    group_successes: int,
    group_trials: int,
    window_global_successes: int,
    window_global_trials: int,
    smoothing_weight: float,
    expanding_global_successes: int | None = None,
    expanding_global_trials: int | None = None,
) -> float:
    """Scalar reference implementation of causal Empirical-Bayes rate smoothing.

    Matches the vectorized Polars smoothing expression to within ``<= 1e-12``.
    """
    weight = validate_smoothing_weight(smoothing_weight)
    grp_s, grp_n = _validate_binary_counts(group_successes, group_trials, label="group")
    prior = resolve_causal_global_prior_rate(
        window_global_successes=window_global_successes,
        window_global_trials=window_global_trials,
        expanding_global_successes=expanding_global_successes,
        expanding_global_trials=expanding_global_trials,
    )
    raw = (grp_s + weight * prior) / (grp_n + weight)
    return min(1.0, max(0.0, raw))


def resolve_causal_global_prior_mean(
    *,
    window_global_sum: float,
    window_global_count: int,
    expanding_global_sum: float | None = None,
    expanding_global_count: int | None = None,
) -> float:
    """Resolve the frozen causal global prior mean for signed continuous quantities."""
    if isinstance(window_global_count, bool) or not isinstance(window_global_count, int):
        raise InvalidFeatureParameterError("window_global_count must be an integer.")
    if window_global_count < 0:
        raise InvalidFeatureParameterError(
            f"window_global_count must be >= 0; got {window_global_count}."
        )
    if isinstance(window_global_sum, bool) or not isinstance(window_global_sum, (int, float)):
        raise InvalidFeatureParameterError("window_global_sum must be a real number.")
    win_sum = float(window_global_sum)
    if not math.isfinite(win_sum):
        raise InvalidFeatureParameterError("window_global_sum must be finite.")

    if window_global_count > 0:
        return win_sum / window_global_count

    if expanding_global_count is not None or expanding_global_sum is not None:
        if expanding_global_count is None or expanding_global_sum is None:
            raise InvalidFeatureParameterError(
                "expanding_global_sum and expanding_global_count must be provided together."
            )
        if (
            isinstance(expanding_global_count, bool)
            or not isinstance(expanding_global_count, int)
            or expanding_global_count < 0
        ):
            raise InvalidFeatureParameterError("expanding_global_count must be a non-negative int.")
        if isinstance(expanding_global_sum, bool) or not isinstance(
            expanding_global_sum, (int, float)
        ):
            raise InvalidFeatureParameterError("expanding_global_sum must be a real number.")
        exp_sum = float(expanding_global_sum)
        if not math.isfinite(exp_sum):
            raise InvalidFeatureParameterError("expanding_global_sum must be finite.")
        if expanding_global_count > 0:
            return exp_sum / expanding_global_count

    return SYSTEM_COLD_START_NEUTRAL_MEAN_DELAY_MIN


def compute_smoothed_mean_scalar(
    *,
    group_sum: float,
    group_count: int,
    window_global_sum: float,
    window_global_count: int,
    smoothing_weight: float,
    expanding_global_sum: float | None = None,
    expanding_global_count: int | None = None,
) -> float:
    """Scalar reference implementation of unclamped signed mean smoothing (minutes)."""
    weight = validate_smoothing_weight(smoothing_weight)
    if isinstance(group_count, bool) or not isinstance(group_count, int) or group_count < 0:
        raise InvalidFeatureParameterError(
            f"group_count must be a non-negative integer; got {group_count!r}."
        )
    if isinstance(group_sum, bool) or not isinstance(group_sum, (int, float)):
        raise InvalidFeatureParameterError("group_sum must be a real number.")
    grp_sum = float(group_sum)
    if not math.isfinite(grp_sum):
        raise InvalidFeatureParameterError("group_sum must be finite.")

    prior = resolve_causal_global_prior_mean(
        window_global_sum=window_global_sum,
        window_global_count=window_global_count,
        expanding_global_sum=expanding_global_sum,
        expanding_global_count=expanding_global_count,
    )
    return (grp_sum + weight * prior) / (group_count + weight)
