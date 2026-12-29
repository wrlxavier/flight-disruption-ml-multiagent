"""Unit tests for domain historical-lag invariants and feature math helpers."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta, timezone

import pytest

from flight_ml.domain import (
    ANAC_VRA_PUBLICATION_LAG,
    ANAC_VRA_PUBLICATION_LAG_DAYS,
    CANCELLATION_RESOLUTION_BUFFER,
    CANCELLATION_RESOLUTION_BUFFER_HOURS,
    LIVE_FEED_LAG,
    METRO_HUB_ICAOS,
    RJ_METRO_ICAOS,
    SP_METRO_ICAOS,
    InvalidFeatureParameterError,
    InvalidHistoryLagError,
    InvalidTimestampError,
    compute_effective_cancellation_cutoff_utc,
    compute_effective_history_cutoff_utc,
    validate_history_lag,
)
from flight_ml.infrastructure.features.math_helpers import (
    EARTH_MEAN_RADIUS_KM,
    compute_smoothed_mean_scalar,
    compute_smoothed_rate_scalar,
    haversine_distance_km,
    resolve_causal_global_prior_mean,
    resolve_causal_global_prior_rate,
    validate_smoothing_weight,
)


@pytest.mark.unit
def test_domain_lag_and_metro_constants() -> None:
    expected_lag = timedelta(days=27)
    expected_zero = timedelta(0)
    expected_buf = timedelta(hours=48)
    expected_sp = frozenset({"SBSP", "SBGR", "SBKP"})
    expected_rj = frozenset({"SBRJ", "SBGL"})
    expected_metro = frozenset({"SBSP", "SBGR", "SBKP", "SBRJ", "SBGL"})

    assert ANAC_VRA_PUBLICATION_LAG_DAYS == 27
    assert expected_lag == ANAC_VRA_PUBLICATION_LAG
    assert expected_zero == LIVE_FEED_LAG
    assert CANCELLATION_RESOLUTION_BUFFER_HOURS == 48
    assert expected_buf == CANCELLATION_RESOLUTION_BUFFER
    assert expected_sp == SP_METRO_ICAOS
    assert expected_rj == RJ_METRO_ICAOS
    assert expected_metro == METRO_HUB_ICAOS


@pytest.mark.unit
def test_compute_effective_history_cutoff_utc_and_negative_lag_rejection() -> None:
    dep_utc = datetime(2025, 3, 15, 14, 0, tzinfo=UTC)
    assert compute_effective_history_cutoff_utc(dep_utc) == datetime(2025, 3, 15, 12, 0, tzinfo=UTC)
    assert compute_effective_history_cutoff_utc(
        dep_utc,
        history_lag=ANAC_VRA_PUBLICATION_LAG,
    ) == datetime(2025, 2, 16, 12, 0, tzinfo=UTC)

    # Non-UTC aware datetime is normalized to UTC cleanly.
    brt_tz = timezone(timedelta(hours=-3))
    dep_brt = datetime(2025, 3, 15, 11, 0, tzinfo=brt_tz)
    assert compute_effective_history_cutoff_utc(dep_brt) == datetime(2025, 3, 15, 12, 0, tzinfo=UTC)

    # Naive datetime rejected.
    with pytest.raises(InvalidTimestampError):
        compute_effective_history_cutoff_utc(datetime(2025, 3, 15, 14, 0))  # noqa: DTZ001

    # Negative lag (even -1 microsecond) rejected with InvalidHistoryLagError.
    with pytest.raises(InvalidHistoryLagError) as exc_info:
        compute_effective_history_cutoff_utc(dep_utc, history_lag=timedelta(microseconds=-1))
    assert exc_info.value.code == "INVALID_HISTORY_LAG"

    with pytest.raises(InvalidHistoryLagError):
        validate_history_lag(27)  # type: ignore[arg-type]


@pytest.mark.unit
def test_compute_effective_cancellation_cutoff_enforces_minimum_48h_buffer() -> None:
    dep_utc = datetime(2025, 4, 10, 14, 0, tzinfo=UTC)
    cutoff_utc = datetime(2025, 4, 10, 12, 0, tzinfo=UTC)

    # At 0d, 12h, and 48h lag, effective cancellation cutoff is cutoff_utc - 48h.
    expected_48h = cutoff_utc - timedelta(hours=48)
    assert compute_effective_cancellation_cutoff_utc(dep_utc, history_lag=LIVE_FEED_LAG) == (
        expected_48h
    )
    assert (
        compute_effective_cancellation_cutoff_utc(dep_utc, history_lag=timedelta(hours=12))
        == expected_48h
    )
    assert (
        compute_effective_cancellation_cutoff_utc(dep_utc, history_lag=timedelta(hours=48))
        == expected_48h
    )

    # At 27d lag, max(27d, 48h) == 27d.
    assert compute_effective_cancellation_cutoff_utc(
        dep_utc,
        history_lag=ANAC_VRA_PUBLICATION_LAG,
    ) == cutoff_utc - timedelta(days=27)

    with pytest.raises(InvalidHistoryLagError):
        compute_effective_cancellation_cutoff_utc(
            dep_utc,
            min_resolution_buffer=timedelta(seconds=-1),
        )


@pytest.mark.unit
def test_frozen_global_prior_hierarchy_and_scalar_smoothing() -> None:
    # 1. Same-window global count > 0 -> uses same-window global rate (1 / 4 = 0.25).
    assert (
        resolve_causal_global_prior_rate(
            window_global_successes=1,
            window_global_trials=4,
            expanding_global_successes=9,
            expanding_global_trials=10,
        )
        == 0.25
    )

    # 2. Same-window global count == 0, expanding > 0 -> falls back to expanding (3 / 10 = 0.30).
    assert (
        resolve_causal_global_prior_rate(
            window_global_successes=0,
            window_global_trials=0,
            expanding_global_successes=3,
            expanding_global_trials=10,
        )
        == 0.30
    )

    # 3. System cold start (both 0) -> strictly causal neutral constant 0.0.
    assert (
        resolve_causal_global_prior_rate(
            window_global_successes=0,
            window_global_trials=0,
            expanding_global_successes=0,
            expanding_global_trials=0,
        )
        == 0.0
    )

    # Hand-computed Empirical-Bayes shrinkage: (1 + 20 * 0.25) / (2 + 20) = 6 / 22 = 3 / 11.
    rate = compute_smoothed_rate_scalar(
        group_successes=1,
        group_trials=2,
        window_global_successes=1,
        window_global_trials=4,
        smoothing_weight=20.0,
    )
    assert math.isclose(rate, 3.0 / 11.0, rel_tol=0.0, abs_tol=1e-12)

    # Unclamped negative signed mean delay in minutes:
    # global mean = -10.0; group (-40 over 2 flights) -> (-40 + 20 * -10) / 22 = -240 / 22.
    mean_delay = compute_smoothed_mean_scalar(
        group_sum=-40.0,
        group_count=2,
        window_global_sum=-30.0,
        window_global_count=3,
        smoothing_weight=20.0,
    )
    assert math.isclose(mean_delay, -240.0 / 22.0, rel_tol=0.0, abs_tol=1e-12)
    assert (
        resolve_causal_global_prior_mean(
            window_global_sum=0.0,
            window_global_count=0,
            expanding_global_sum=-15.0,
            expanding_global_count=3,
        )
        == -5.0
    )

    for bad_weight in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(InvalidFeatureParameterError):
            validate_smoothing_weight(bad_weight)

    with pytest.raises(InvalidFeatureParameterError):
        validate_smoothing_weight("bad")  # type: ignore[arg-type]

    with pytest.raises(InvalidFeatureParameterError):
        compute_smoothed_rate_scalar(
            group_successes=3,
            group_trials=2,
            window_global_successes=3,
            window_global_trials=4,
            smoothing_weight=20.0,
        )


@pytest.mark.unit
def test_haversine_distance_km_geometry_and_edge_cases() -> None:
    # Identical point -> exact 0.0 km.
    assert haversine_distance_km(-23.6261, -46.6564, -23.6261, -46.6564) == 0.0

    # Congonhas (SBSP) to Santos Dumont (SBRJ) ~ 365.6 km.
    dist_sp_rj = haversine_distance_km(-23.6261, -46.6564, -22.9105, -43.1631)
    assert 360.0 < dist_sp_rj < 370.0

    # Antipodal points -> pi * R without floating-point domain error on asin(sqrt(a)).
    antipodal = haversine_distance_km(0.0, 0.0, 0.0, 180.0)
    assert math.isclose(antipodal, math.pi * EARTH_MEAN_RADIUS_KM, rel_tol=1e-12)

    with pytest.raises(InvalidFeatureParameterError):
        haversine_distance_km(float("nan"), 0.0, 0.0, 0.0)
