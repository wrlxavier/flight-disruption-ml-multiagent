"""Hand-computed cold-start, boundary, 48h buffer, self-exclusion, and anti-leakage tests (`M1-05`).

All tests execute 100% offline against hand-constructed or M0-09 synthetic
fixtures so CI requires zero real ANAC/IEM files.
"""

from __future__ import annotations

import ast
import json
import math
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from flight_ml.domain import (
    ANAC_VRA_PUBLICATION_LAG,
    LIVE_FEED_LAG,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import ingest_auxiliary_datasets
from flight_ml.infrastructure.data.synthetic import SyntheticDatasetSummary
from flight_ml.infrastructure.data.vra_sanitizer import sanitize_vra_dataset
from flight_ml.infrastructure.evaluation.cli import main as eval_cli_main
from flight_ml.infrastructure.features import (
    AIRLINE_7D_SMOOTHING_WEIGHT,
    AIRLINE_SMOOTHING_WEIGHT,
    HISTORICAL_RATE_OUTPUT_COLUMNS,
    ROUTE_SMOOTHING_WEIGHT,
    STEP1_FEATURE_COLUMNS,
    assemble_step1_features,
    build_historical_rate_index,
    compute_smoothed_mean_scalar,
    compute_smoothed_rate_scalar,
    query_historical_rates,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_clean_history(
    rows: list[tuple[str, str, str, str, datetime, int]],
) -> pl.DataFrame:
    """Build clean operated history from ``(key, airline, orig, dest, arr_act_utc, delay)``."""
    return pl.DataFrame(
        {
            "flight_key": [r[0] for r in rows],
            "airline_icao": [r[1] for r in rows],
            "origin_icao": [r[2] for r in rows],
            "dest_icao": [r[3] for r in rows],
            "arr_act_utc": [r[4] for r in rows],
            "arr_delay_min": [r[5] for r in rows],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "arr_delay_min": pl.Int64,
        },
    )


def _make_sched_history(
    rows: list[tuple[str, str, str, str, datetime, datetime, bool]],
) -> pl.DataFrame:
    """Build scheduled history from ``(key, airline, orig, dest, dep_s, arr_s, cancelled)``."""
    return pl.DataFrame(
        {
            "flight_key": [r[0] for r in rows],
            "airline_icao": [r[1] for r in rows],
            "origin_icao": [r[2] for r in rows],
            "dest_icao": [r[3] for r in rows],
            "dep_sched_utc": [r[4] for r in rows],
            "arr_sched_utc": [r[5] for r in rows],
            "is_cancelled": [r[6] for r in rows],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
            "is_cancelled": pl.Boolean,
        },
    )


def _make_targets(
    rows: list[tuple[str, str, str, str, datetime]],
) -> pl.DataFrame:
    """Build a target scheduled DataFrame from ``(key, airline, orig, dest, dep_sched_utc)``."""
    return pl.DataFrame(
        {
            "flight_key": [r[0] for r in rows],
            "airline_icao": [r[1] for r in rows],
            "origin_icao": [r[2] for r in rows],
            "dest_icao": [r[3] for r in rows],
            "dep_sched_utc": [r[4] for r in rows],
            "arr_sched_utc": [r[4] + timedelta(hours=1) for r in rows],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
        },
    )


# ---------------------------------------------------------------------------
# 1. Hand-computed cold-start routes, strict target thresholds, and negative delays
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_hand_computed_system_cold_start_route_cold_start_and_negative_mean_delay() -> None:
    base_ts = datetime(2025, 3, 10, 12, 0, tzinfo=UTC)

    # Four prior operated flights completing 2 days before target cutoff (all within 7d & 30d):
    # - H1: SBSP->SBRJ, AZU, arr_delay_min = 61 (> 60 -> y_sev60=1, y_del15=1)
    # - H2: SBSP->SBRJ, AZU, arr_delay_min = 60 (exact 60 -> y_sev60=0! y_del15=1)
    # - H3: SBGR->SBCF, GLO, arr_delay_min = 16 (> 15 -> y_sev60=0, y_del15=1)
    # - H4: SBGR->SBCF, GLO, arr_delay_min = 15 (exact 15 -> y_sev60=0, y_del15=0!)
    # Sum of delays = 61 + 60 + 16 + 15 = 152 -> global mean = 38.0 min.
    # Global y_sev60 = 1/4 = 0.25; global y_del15 = 3/4 = 0.75.
    clean_hist = _make_clean_history(
        [
            ("H1", "AZU", "SBSP", "SBRJ", base_ts - timedelta(days=2), 61),
            ("H2", "AZU", "SBSP", "SBRJ", base_ts - timedelta(days=2, minutes=10), 60),
            ("H3", "GLO", "SBGR", "SBCF", base_ts - timedelta(days=3), 16),
            ("H4", "GLO", "SBGR", "SBCF", base_ts - timedelta(days=4), 15),
        ]
    )

    # Four scheduled flights completing 5 days before target cutoff (< cutoff - 48h):
    # 1 cancelled on SBSP->SBRJ (AZU), 3 operated -> global cancel prior = 1/4 = 0.25.
    sched_hist = _make_sched_history(
        [
            (
                "S1",
                "AZU",
                "SBSP",
                "SBRJ",
                base_ts - timedelta(days=5, hours=1),
                base_ts - timedelta(days=5),
                True,
            ),
            (
                "S2",
                "AZU",
                "SBSP",
                "SBRJ",
                base_ts - timedelta(days=5, hours=2),
                base_ts - timedelta(days=5, hours=1),
                False,
            ),
            (
                "S3",
                "GLO",
                "SBGR",
                "SBCF",
                base_ts - timedelta(days=6, hours=1),
                base_ts - timedelta(days=6),
                False,
            ),
            (
                "S4",
                "GLO",
                "SBGR",
                "SBCF",
                base_ts - timedelta(days=6, hours=2),
                base_ts - timedelta(days=6, hours=1),
                False,
            ),
        ]
    )

    idx = build_historical_rate_index(clean_hist, sched_hist)

    targets = _make_targets(
        [
            # T_SYS_COLD: departs 2025-02-01 -> cutoff before ALL history (N_global == 0).
            ("T_SYS_COLD", "TAM", "SBKP", "SBPA", datetime(2025, 2, 1, 10, 0, tzinfo=UTC)),
            # T_ROUTE_AIRLINE_COLD: new route SBKP->SBPA & new airline TAM at base_ts + 2h.
            ("T_ROUTE_AIRLINE_COLD", "TAM", "SBKP", "SBPA", base_ts + timedelta(hours=2)),
            # T_EXISTING_ROUTE: SBSP->SBRJ on AZU (2 clean flights: 1 sev60, 2 del15, sum_delay=121;
            # 2 scheduled flights: 1 cancelled).
            ("T_EXISTING_ROUTE", "AZU", "SBSP", "SBRJ", base_ts + timedelta(hours=2)),
        ]
    )

    out = query_historical_rates(targets, idx, history_lag=LIVE_FEED_LAG)
    rows = {r["flight_key"]: r for r in out.iter_rows(named=True)}

    # 1. System cold start (N_global == 0) -> strictly 0 counts and 0.0 neutral fallback.
    sys_cold = rows["T_SYS_COLD"]
    assert sys_cold["route_clean_count_30d"] == 0
    assert sys_cold["airline_clean_count_30d"] == 0
    for col in HISTORICAL_RATE_OUTPUT_COLUMNS[2:]:
        assert sys_cold[col] == 0.0

    # 2. Route & airline cold start (n_group == 0, N_global == 4) -> equals causal global prior!
    rc = rows["T_ROUTE_AIRLINE_COLD"]
    assert rc["route_clean_count_30d"] == 0
    assert rc["airline_clean_count_30d"] == 0
    assert math.isclose(rc["route_sev60_rate_expanding"], 0.25, abs_tol=1e-12)
    assert math.isclose(rc["route_sev60_rate_30d"], 0.25, abs_tol=1e-12)
    assert math.isclose(rc["route_del15_rate_30d"], 0.75, abs_tol=1e-12)
    assert math.isclose(rc["route_mean_arr_delay_30d"], 38.0, abs_tol=1e-12)
    assert math.isclose(rc["airline_sev60_rate_expanding"], 0.25, abs_tol=1e-12)
    assert math.isclose(rc["airline_sev60_rate_30d"], 0.25, abs_tol=1e-12)
    assert math.isclose(rc["airline_sev60_rate_7d"], 0.25, abs_tol=1e-12)
    assert math.isclose(rc["route_cancel_rate_expanding"], 0.25, abs_tol=1e-12)
    assert math.isclose(rc["route_cancel_rate_30d"], 0.25, abs_tol=1e-12)
    assert math.isclose(rc["airline_cancel_rate_expanding"], 0.25, abs_tol=1e-12)
    assert math.isclose(rc["airline_cancel_rate_30d"], 0.25, abs_tol=1e-12)

    # 3. Existing route SBSP->SBRJ on AZU: exact hand-computed Empirical-Bayes values:
    # route sev60: (1 + 20 * 0.25) / (2 + 20) = 6 / 22 = 3 / 11
    # route del15: (2 + 20 * 0.75) / (2 + 20) = 17 / 22
    # route mean delay: (121 + 20 * 38.0) / 22 = 881 / 22
    # airline sev60 (m=50): (1 + 50 * 0.25) / (2 + 50) = 13.5 / 52 = 27 / 104
    # airline 7d sev60 (m=20): (1 + 20 * 0.25) / (2 + 20) = 3 / 11
    # route cancel (m=20): (1 + 20 * 0.25) / (2 + 20) = 3 / 11
    # airline cancel (m=50): (1 + 50 * 0.25) / (2 + 50) = 27 / 104
    ex = rows["T_EXISTING_ROUTE"]
    assert ex["route_clean_count_30d"] == 2
    assert ex["airline_clean_count_30d"] == 2
    assert math.isclose(ex["route_sev60_rate_expanding"], 3.0 / 11.0, abs_tol=1e-12)
    assert math.isclose(ex["route_sev60_rate_30d"], 3.0 / 11.0, abs_tol=1e-12)
    assert math.isclose(ex["route_del15_rate_30d"], 17.0 / 22.0, abs_tol=1e-12)
    assert math.isclose(ex["route_mean_arr_delay_30d"], 881.0 / 22.0, abs_tol=1e-12)
    assert math.isclose(ex["airline_sev60_rate_expanding"], 27.0 / 104.0, abs_tol=1e-12)
    assert math.isclose(ex["airline_sev60_rate_30d"], 27.0 / 104.0, abs_tol=1e-12)
    assert math.isclose(ex["airline_sev60_rate_7d"], 3.0 / 11.0, abs_tol=1e-12)
    assert math.isclose(ex["route_cancel_rate_expanding"], 3.0 / 11.0, abs_tol=1e-12)
    assert math.isclose(ex["route_cancel_rate_30d"], 3.0 / 11.0, abs_tol=1e-12)
    assert math.isclose(ex["airline_cancel_rate_expanding"], 27.0 / 104.0, abs_tol=1e-12)
    assert math.isclose(ex["airline_cancel_rate_30d"], 27.0 / 104.0, abs_tol=1e-12)

    # 4. Verify negative mean arrival delay is NEVER clamped to [0.0, 1.0]!
    early_clean = _make_clean_history(
        [
            ("E1", "AZU", "SBSP", "SBRJ", base_ts - timedelta(days=1), -20),
            ("E2", "AZU", "SBSP", "SBRJ", base_ts - timedelta(days=2), -10),
        ]
    )
    early_idx = build_historical_rate_index(early_clean, sched_hist.head(0))
    early_out = query_historical_rates(
        _make_targets([("T_EARLY", "AZU", "SBSP", "SBRJ", base_ts + timedelta(hours=2))]),
        early_idx,
    )
    # Global mean = -15.0; route sum = -30 over 2 flights -> (-30 + 20 * -15) / 22 = -15.0 min!
    assert math.isclose(early_out["route_mean_arr_delay_30d"][0], -15.0, abs_tol=1e-12)


@pytest.mark.leakage
def test_rolling_prior_falls_back_to_expanding_when_rolling_window_globally_empty() -> None:
    cutoff = datetime(2025, 4, 15, 10, 0, tzinfo=UTC)
    # Only two historical events exist, both 45 days before cutoff (outside 30d & 7d windows):
    # 1 severe delay, 1 on-time -> expanding global prior = 0.5, 30d global count = 0.
    clean_hist = _make_clean_history(
        [
            ("OLD1", "AZU", "SBSP", "SBRJ", cutoff - timedelta(days=45), 90),
            ("OLD2", "GLO", "SBGR", "SBCF", cutoff - timedelta(days=46), 0),
        ]
    )
    sched_hist = _make_sched_history([])
    idx = build_historical_rate_index(clean_hist, sched_hist)

    out = query_historical_rates(
        _make_targets([("T1", "TAM", "SBKP", "SBPA", cutoff + timedelta(hours=2))]),
        idx,
    ).row(0, named=True)

    assert out["route_clean_count_30d"] == 0
    assert math.isclose(out["route_sev60_rate_expanding"], 0.5, abs_tol=1e-12)
    # 30d and 7d rolling priors fall back to expanding global prior 0.5 (not 0.0!).
    assert math.isclose(out["route_sev60_rate_30d"], 0.5, abs_tol=1e-12)
    assert math.isclose(out["airline_sev60_rate_30d"], 0.5, abs_tol=1e-12)
    assert math.isclose(out["airline_sev60_rate_7d"], 0.5, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Exact boundary timestamps (cutoff - 1m, cutoff, cutoff + 1us, + 1m, -30d, 27d lag)
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_exact_cutoff_microsecond_boundaries_rolling_window_edge_and_27d_lag() -> None:
    dep_sched = datetime(2025, 5, 20, 14, 0, tzinfo=UTC)
    cutoff = dep_sched - timedelta(hours=2)  # 2025-05-20 12:00:00 UTC

    clean_hist = _make_clean_history(
        [
            # Exact 30d left edge (cutoff - 30d): EXCLUDED from 30d, INCLUDED in expanding!
            ("AT_M30D_EXACT", "AZU", "SBSP", "SBRJ", cutoff - timedelta(days=30), 0),
            # 1 us inside 30d window: INCLUDED in 30d (on-time).
            (
                "INSIDE_M30D_1US",
                "AZU",
                "SBSP",
                "SBRJ",
                cutoff - timedelta(days=30) + timedelta(microseconds=1),
                0,
            ),
            # Exact 27d lag boundary (cutoff - 27d): INCLUDED under lag=27d!
            ("AT_M27D_EXACT", "AZU", "SBSP", "SBRJ", cutoff - timedelta(days=27), 80),
            # 1 us after 27d lag boundary: EXCLUDED under lag=27d, INCLUDED under lag=0d!
            (
                "AFTER_M27D_1US",
                "AZU",
                "SBSP",
                "SBRJ",
                cutoff - timedelta(days=27) + timedelta(microseconds=1),
                90,
            ),
            # cutoff - 1 min: INCLUDED under lag=0d (on-time).
            ("AT_CUTOFF_M1M", "AZU", "SBSP", "SBRJ", cutoff - timedelta(minutes=1), 0),
            # exact cutoff: INCLUDED under lag=0d (severe delay).
            ("AT_CUTOFF_EXACT", "AZU", "SBSP", "SBRJ", cutoff, 100),
            # cutoff + 1 us: EXCLUDED!
            ("AFTER_CUTOFF_1US", "AZU", "SBSP", "SBRJ", cutoff + timedelta(microseconds=1), 200),
            # cutoff + 1 min: EXCLUDED!
            ("AFTER_CUTOFF_1M", "AZU", "SBSP", "SBRJ", cutoff + timedelta(minutes=1), 300),
        ]
    )
    idx = build_historical_rate_index(clean_hist, _make_sched_history([]))
    target = _make_targets([("TARGET", "AZU", "SBSP", "SBRJ", dep_sched)])

    # A. Under lag = 0d:
    # Expanding includes 6 events (AT_M30D_EXACT .. AT_CUTOFF_EXACT): 3 positives out of 6 -> 0.5.
    # 30d window (cutoff - 30d, cutoff] excludes AT_M30D_EXACT -> 5 events, 3 positives -> 0.6!
    res_0d = query_historical_rates(target, idx, history_lag=LIVE_FEED_LAG).row(0, named=True)
    assert res_0d["route_clean_count_30d"] == 5
    assert math.isclose(res_0d["route_sev60_rate_expanding"], 0.5, abs_tol=1e-12)
    assert math.isclose(res_0d["route_sev60_rate_30d"], 0.6, abs_tol=1e-12)

    # B. Under lag = 27d (effective_cutoff = cutoff - 27d):
    # Events <= cutoff - 27d are ONLY: AT_M30D_EXACT (0), INSIDE_M30D_1US (0), AT_M27D_EXACT (1).
    # All 3 fall inside ((cutoff - 27d) - 30d, cutoff - 27d] -> count_30d == 3, 1 positive -> 1/3!
    res_27d = query_historical_rates(target, idx, history_lag=ANAC_VRA_PUBLICATION_LAG).row(
        0, named=True
    )
    assert res_27d["route_clean_count_30d"] == 3
    assert math.isclose(res_27d["route_sev60_rate_expanding"], 1.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(res_27d["route_sev60_rate_30d"], 1.0 / 3.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 3. Mandatory 48-hour cancellation resolution buffer & airborne anti-leakage
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_cancellation_stream_excludes_rows_within_48h_of_cutoff_at_zero_lag() -> None:
    dep_sched = datetime(2025, 6, 10, 14, 0, tzinfo=UTC)
    cutoff = dep_sched - timedelta(hours=2)  # 2025-06-10 12:00 UTC
    cancel_cutoff_48h = cutoff - timedelta(hours=48)  # 2025-06-08 12:00 UTC

    sched_hist = _make_sched_history(
        [
            # 1 min before cutoff - 48h -> INCLUDED (operated, is_cancelled=False).
            (
                "S_BEFORE_48H",
                "AZU",
                "SBSP",
                "SBRJ",
                cancel_cutoff_48h - timedelta(hours=1, minutes=1),
                cancel_cutoff_48h - timedelta(minutes=1),
                False,
            ),
            # Exact cutoff - 48h -> INCLUDED (operated, is_cancelled=False).
            (
                "S_EXACT_48H",
                "AZU",
                "SBSP",
                "SBRJ",
                cancel_cutoff_48h - timedelta(hours=1),
                cancel_cutoff_48h,
                False,
            ),
            # 1 us inside the 48h unresolved zone (cutoff - 48h + 1 us) -> MUST BE EXCLUDED!
            (
                "S_INSIDE_48H_1US",
                "AZU",
                "SBSP",
                "SBRJ",
                cancel_cutoff_48h - timedelta(hours=1),
                cancel_cutoff_48h + timedelta(microseconds=1),
                True,
            ),
            # 12 hours before cutoff -> MUST BE EXCLUDED!
            (
                "S_INSIDE_48H_12H",
                "AZU",
                "SBSP",
                "SBRJ",
                cutoff - timedelta(hours=13),
                cutoff - timedelta(hours=12),
                True,
            ),
            # Exact cutoff -> MUST BE EXCLUDED!
            (
                "S_AT_CUTOFF",
                "AZU",
                "SBSP",
                "SBRJ",
                cutoff - timedelta(hours=1),
                cutoff,
                True,
            ),
        ]
    )

    idx = build_historical_rate_index(_make_clean_history([]), sched_hist)
    res = query_historical_rates(
        _make_targets([("T_CANCEL_BUF", "AZU", "SBSP", "SBRJ", dep_sched)]),
        idx,
        history_lag=LIVE_FEED_LAG,
    ).row(0, named=True)

    # All 3 cancelled flights fall inside (cutoff - 48h, cutoff] and are excluded;
    # only the 2 operated flights <= cutoff - 48h are visible -> exact 0.0 cancellation rate!
    assert res["route_cancel_rate_expanding"] == 0.0
    assert res["route_cancel_rate_30d"] == 0.0
    assert res["airline_cancel_rate_expanding"] == 0.0
    assert res["airline_cancel_rate_30d"] == 0.0


@pytest.mark.leakage
def test_airborne_delayed_flight_scheduled_before_cutoff_does_not_leak() -> None:
    """A flight scheduled to arrive before cutoff that actually lands AFTER cutoff must not leak."""
    dep_target = datetime(2025, 7, 1, 14, 0, tzinfo=UTC)
    cutoff_target = dep_target - timedelta(hours=2)  # 12:00 UTC

    # Flight H_SETTLED landed at 09:00 UTC (on time, arr_delay=0).
    # Flight H_AIRBORNE was scheduled 08:00->09:00 UTC (3h BEFORE cutoff!),
    # suffered a +190 min delay, and only landed at 12:10 UTC (10 min AFTER cutoff!).
    clean_hist = pl.DataFrame(
        {
            "flight_key": ["H_SETTLED", "H_AIRBORNE"],
            "airline_icao": ["AZU", "AZU"],
            "origin_icao": ["SBSP", "SBSP"],
            "dest_icao": ["SBRJ", "SBRJ"],
            "dep_sched_utc": [
                datetime(2025, 7, 1, 8, 0, tzinfo=UTC),
                datetime(2025, 7, 1, 8, 0, tzinfo=UTC),
            ],
            "arr_sched_utc": [
                datetime(2025, 7, 1, 9, 0, tzinfo=UTC),
                datetime(2025, 7, 1, 9, 0, tzinfo=UTC),
            ],
            "arr_act_utc": [
                datetime(2025, 7, 1, 9, 0, tzinfo=UTC),
                cutoff_target + timedelta(minutes=10),
            ],
            "arr_delay_min": [0, 190],
        },
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "arr_delay_min": pl.Int64,
        },
    )
    idx = build_historical_rate_index(clean_hist, _make_sched_history([]))
    res = query_historical_rates(
        _make_targets([("T_NO_AIRBORNE_LEAK", "AZU", "SBSP", "SBRJ", dep_target)]),
        idx,
    ).row(0, named=True)

    assert res["route_clean_count_30d"] == 1
    assert res["route_sev60_rate_30d"] == 0.0
    assert res["route_sev60_rate_expanding"] == 0.0


# ---------------------------------------------------------------------------
# 4. Adversarial self-exclusion across global, route, airline & rolling windows
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_adversarial_self_exclusion_exact_across_global_and_rolling_windows() -> None:
    dep_sched = datetime(2025, 8, 1, 14, 0, tzinfo=UTC)
    t_delay = dep_sched - timedelta(hours=2)
    t_cancel = t_delay - timedelta(hours=48)

    base_clean = _make_clean_history(
        [
            ("BG_1", "GLO", "SBGR", "SBCF", t_delay - timedelta(days=2), 0),
            ("BG_2", "AZU", "SBSP", "SBRJ", t_delay - timedelta(days=10), 80),
            ("BG_3", "AZU", "SBSP", "SBRJ", t_delay - timedelta(days=40), 0),
        ]
    )
    base_sched = _make_sched_history(
        [
            (
                "SBG_1",
                "GLO",
                "SBGR",
                "SBCF",
                t_cancel - timedelta(days=3, hours=1),
                t_cancel - timedelta(days=3),
                False,
            ),
            (
                "SBG_2",
                "AZU",
                "SBSP",
                "SBRJ",
                t_cancel - timedelta(days=40, hours=1),
                t_cancel - timedelta(days=40),
                True,
            ),
        ]
    )

    target = _make_targets([("SELF_KEY", "AZU", "SBSP", "SBRJ", dep_sched)])

    # Ground-truth features when SELF_KEY is physically absent from history:
    clean_ref_idx = build_historical_rate_index(base_clean, base_sched)
    expected = query_historical_rates(target, clean_ref_idx)

    # Test 3 adversarial self-injection horizons: (a) 1d, (b) 15d, (c) 45d before cutoff.
    for offset_days in (1, 15, 45):
        injected_clean = pl.concat(
            [
                base_clean,
                _make_clean_history(
                    [
                        (
                            "SELF_KEY",
                            "AZU",
                            "SBSP",
                            "SBRJ",
                            t_delay - timedelta(days=offset_days),
                            250,
                        )
                    ]
                ),
            ]
        )
        injected_sched = pl.concat(
            [
                base_sched,
                _make_sched_history(
                    [
                        (
                            "SELF_KEY",
                            "AZU",
                            "SBSP",
                            "SBRJ",
                            t_cancel - timedelta(days=offset_days, hours=1),
                            t_cancel - timedelta(days=offset_days),
                            True,
                        )
                    ]
                ),
            ]
        )
        inj_idx = build_historical_rate_index(injected_clean, injected_sched)
        actual = query_historical_rates(target, inj_idx)
        assert actual.equals(expected), f"Self-exclusion mismatch for offset_days={offset_days}"

    # Mutated route/airline self-collision (target flight_key matches a history row on a DIFFERENT
    # route/airline): must subtract from global without underflowing target's route/airline counts!
    mutated_clean = pl.concat(
        [
            base_clean.head(1),  # Only GLO SBGR->SBCF exists
            _make_clean_history(
                [("SELF_KEY", "TAM", "SBKP", "SBPA", t_delay - timedelta(days=1), 120)]
            ),
        ]
    )
    mut_idx = build_historical_rate_index(mutated_clean, base_sched.head(1))
    mut_out = query_historical_rates(target, mut_idx).row(0, named=True)
    assert mut_out["route_clean_count_30d"] == 0
    assert mut_out["airline_clean_count_30d"] == 0
    assert mut_out["route_sev60_rate_30d"] == 0.0

    # Duplicate flight_key in history tables must be rejected up front.
    dup_clean = pl.concat([base_clean, base_clean.head(1)])
    with pytest.raises(ValueError, match="duplicate 'flight_key'"):
        build_historical_rate_index(dup_clean, base_sched)


# ---------------------------------------------------------------------------
# 5. Tie shuffling, scalar parity, batch-vs-1-row serving parity & future perturbation
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_simultaneous_tie_shuffling_scalar_parity_and_batch_vs_single_row_serving_parity() -> None:
    tie_ts_1 = datetime(2025, 4, 1, 10, 0, tzinfo=UTC)
    tie_ts_2 = datetime(2025, 4, 2, 15, 30, tzinfo=UTC)

    clean_rows = [
        ("C1", "AZU", "SBSP", "SBRJ", tie_ts_1, 90),
        ("C2", "AZU", "SBSP", "SBRJ", tie_ts_1, 0),
        ("C3", "AZU", "SBSP", "SBRJ", tie_ts_1, -10),
        ("C4", "GLO", "SBGR", "SBCF", tie_ts_1, 75),
        ("C5", "AZU", "SBSP", "SBRJ", tie_ts_2, 20),
        ("C6", "GLO", "SBGR", "SBCF", tie_ts_2, 0),
    ]
    sched_rows = [
        ("S1", "AZU", "SBSP", "SBRJ", tie_ts_1 - timedelta(hours=1), tie_ts_1, True),
        ("S2", "AZU", "SBSP", "SBRJ", tie_ts_1 - timedelta(hours=1), tie_ts_1, False),
        ("S3", "GLO", "SBGR", "SBCF", tie_ts_1 - timedelta(hours=1), tie_ts_1, False),
    ]

    idx_a = build_historical_rate_index(
        _make_clean_history(clean_rows),
        _make_sched_history(sched_rows),
    )
    rng = random.Random(20261229)
    shuffled_clean = list(clean_rows)
    shuffled_sched = list(sched_rows)
    rng.shuffle(shuffled_clean)
    rng.shuffle(shuffled_sched)
    idx_b = build_historical_rate_index(
        _make_clean_history(shuffled_clean),
        _make_sched_history(shuffled_sched),
    )

    # Shuffled target query timestamps (non-monotonic!)
    target_rows = [
        ("Q_LATE", "AZU", "SBSP", "SBRJ", tie_ts_2 + timedelta(days=3)),
        ("Q_EARLY", "AZU", "SBSP", "SBRJ", tie_ts_1 + timedelta(hours=2)),
        ("Q_COLD", "TAM", "ZZZZ", "SBSP", tie_ts_2 + timedelta(hours=2)),
    ]
    targets_df = _make_targets(target_rows)

    out_a = query_historical_rates(targets_df, idx_a)
    out_b = query_historical_rates(targets_df, idx_b)
    assert out_a.equals(out_b)
    assert out_a["flight_key"].to_list() == ["Q_LATE", "Q_EARLY", "Q_COLD"]

    # Scalar reference parity <= 1e-12 on Q_LATE (sees all 6 clean & all 3 scheduled events):
    q_late = out_a.row(0, named=True)
    expected_route_s60 = compute_smoothed_rate_scalar(
        group_successes=1,
        group_trials=4,
        window_global_successes=2,
        window_global_trials=6,
        smoothing_weight=ROUTE_SMOOTHING_WEIGHT,
    )
    expected_airline_s60 = compute_smoothed_rate_scalar(
        group_successes=1,
        group_trials=4,
        window_global_successes=2,
        window_global_trials=6,
        smoothing_weight=AIRLINE_SMOOTHING_WEIGHT,
    )
    expected_airline_7d = compute_smoothed_rate_scalar(
        group_successes=1,
        group_trials=4,
        window_global_successes=2,
        window_global_trials=6,
        smoothing_weight=AIRLINE_7D_SMOOTHING_WEIGHT,
    )
    expected_mean_delay = compute_smoothed_mean_scalar(
        group_sum=100.0,
        group_count=4,
        window_global_sum=175.0,
        window_global_count=6,
        smoothing_weight=ROUTE_SMOOTHING_WEIGHT,
    )
    assert math.isclose(q_late["route_sev60_rate_30d"], expected_route_s60, abs_tol=1e-12)
    assert math.isclose(q_late["airline_sev60_rate_30d"], expected_airline_s60, abs_tol=1e-12)
    assert math.isclose(q_late["airline_sev60_rate_7d"], expected_airline_7d, abs_tol=1e-12)
    assert math.isclose(q_late["route_mean_arr_delay_30d"], expected_mean_delay, abs_tol=1e-12)

    # Batch vs 1-row serving parity <= 1e-12 against the cached HistoricalRateIndex:
    single_row_frames = [
        query_historical_rates(targets_df.slice(i, 1), idx_a) for i in range(targets_df.height)
    ]
    reassembled = pl.concat(single_row_frames, how="vertical")
    for col in HISTORICAL_RATE_OUTPUT_COLUMNS:
        if out_a.schema[col] == pl.Float64:
            max_diff = (out_a[col] - reassembled[col]).abs().max()
            assert isinstance(max_diff, (int, float))
            assert float(max_diff) <= 1e-12
        else:
            assert out_a[col].equals(reassembled[col])


@pytest.mark.leakage
def test_future_perturbation_leaves_all_38_step1_features_bit_for_bit_unchanged(
    synthetic_raw_dataset: SyntheticDatasetSummary,
) -> None:
    sanitized = sanitize_vra_dataset(synthetic_raw_dataset.output_dir, write_outputs=False)
    aux = ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        holidays_csv=synthetic_raw_dataset.output_dir / synthetic_raw_dataset.holidays_file,
        write_outputs=False,
    )

    pivot_utc = brt_wall_to_utc(2025, 6, 15, 12, 0)
    targets = sanitized.clean_df.filter(
        (pl.col("dep_sched_utc") >= brt_wall_to_utc(2025, 1, 1))
        & (pl.col("dep_sched_utc") <= pivot_utc)
    )
    assert targets.height > 0
    max_target_cutoff = pivot_utc - timedelta(hours=2)

    # Baseline features built from full 2023-2025 development history:
    idx_full = build_historical_rate_index(
        sanitized.clean_df,
        sanitized.scheduled_df,
        aerodromes_df=aux.aerodromes_df,
    )
    baseline_feats = assemble_step1_features(
        targets,
        index=idx_full,
        aerodromes_df=aux.aerodromes_df,
        holidays_df=aux.holidays_df,
    )
    assert tuple(baseline_feats.columns) == ("flight_key", *STEP1_FEATURE_COLUMNS)

    # Perturb EVERY post-cutoff operated delay and scheduled cancellation:
    perturbed_clean = sanitized.clean_df.with_columns(
        pl.when(pl.col("arr_act_utc") > max_target_cutoff)
        .then(pl.lit(2800, dtype=pl.Int64))
        .otherwise(pl.col("arr_delay_min"))
        .alias("arr_delay_min")
    )
    perturbed_sched = sanitized.scheduled_df.with_columns(
        pl.when(
            pl.max_horizontal("dep_sched_utc", "arr_sched_utc")
            > (max_target_cutoff - timedelta(hours=48))
        )
        .then(~pl.col("is_cancelled"))
        .otherwise(pl.col("is_cancelled"))
        .alias("is_cancelled")
    )
    idx_perturbed = build_historical_rate_index(
        perturbed_clean,
        perturbed_sched,
        aerodromes_df=aux.aerodromes_df,
    )
    perturbed_feats = assemble_step1_features(
        targets,
        index=idx_perturbed,
        aerodromes_df=aux.aerodromes_df,
        holidays_df=aux.holidays_df,
    )
    assert baseline_feats.equals(perturbed_feats)

    # Also delete all post-cutoff history rows entirely: must STILL be bit-for-bit identical!
    truncated_clean = sanitized.clean_df.filter(pl.col("arr_act_utc") <= max_target_cutoff)
    truncated_sched = sanitized.scheduled_df.filter(
        pl.max_horizontal("dep_sched_utc", "arr_sched_utc")
        <= (max_target_cutoff - timedelta(hours=48))
    )
    idx_truncated = build_historical_rate_index(
        truncated_clean,
        truncated_sched,
        aerodromes_df=aux.aerodromes_df,
    )
    truncated_feats = assemble_step1_features(
        targets,
        index=idx_truncated,
        aerodromes_df=aux.aerodromes_df,
        holidays_df=aux.holidays_df,
    )
    assert baseline_feats.equals(truncated_feats)


# ---------------------------------------------------------------------------
# 6. Offline synthetic lag-sensitivity CLI & lightweight data CLI boundary test
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_lag_sensitivity_cli_runs_offline_on_synthetic_data_and_data_cli_stays_lightweight(
    synthetic_raw_dataset: SyntheticDatasetSummary,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Verify data/cli.py never imports lightgbm, numpy, or evaluation modules.
    data_cli_path = REPO_ROOT / "src" / "flight_ml" / "infrastructure" / "data" / "cli.py"
    tree = ast.parse(data_cli_path.read_text(encoding="utf-8"), filename=str(data_cli_path))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    for mod in imported_modules:
        assert not mod.startswith(("lightgbm", "numpy", "flight_ml.infrastructure.evaluation")), (
            f"data/cli.py must stay lightweight without importing {mod!r}"
        )

    # 2. Materialize synthetic interim Parquets and execute evaluation CLI offline.
    interim_dir = tmp_path / "interim"
    sanitize_vra_dataset(
        synthetic_raw_dataset.output_dir,
        output_dir=interim_dir,
        write_outputs=True,
    )
    ingest_auxiliary_datasets(
        synthetic_raw_dataset.output_dir,
        output_dir=interim_dir,
        holidays_csv=synthetic_raw_dataset.output_dir / synthetic_raw_dataset.holidays_file,
        write_outputs=True,
    )

    rc = eval_cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "lag-sensitivity",
            "--interim-dir",
            str(interim_dir),
            "--num-boost-round",
            "12",
            "--num-threads",
            "1",
            "--write-json",
            "--json",
        ]
    )
    assert rc == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["holdout_rows_accessed"] == 0
    assert payload["step1_feature_count"] == 38
    assert payload["snapshot_historical_cancellation_rate_column"] == "route_cancel_rate_30d"
    assert payload["cancellation_min_resolution_buffer_hours"] == 48
    assert payload["publication_lag_days"] == 27
    assert len(payload["regimes"]) == 9
    assert len(payload["deltas"]) == 5
    assert (interim_dir / "lag_sensitivity_2025_report.json").is_file()
