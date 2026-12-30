"""Boundary, adversarial, self-exclusion, parity, and anti-leakage tests (`M1-06`).

Proves strict T-2 h causal boundaries for both METAR weather features and
network-cascade features:
- METAR exact boundaries at ``cutoff - 2h - 1m``, ``cutoff - 2h - 1us``,
  ``cutoff - 2h``, ``cutoff - 1m``, ``cutoff``, ``cutoff + 1us``, and
  ``cutoff + 1m`` for origin and destination.
- Network-cascade exact boundaries at ``cutoff - W``, ``cutoff - W + 1us``,
  ``cutoff - 1m``, ``cutoff``, ``cutoff + 1us``, and ``cutoff + 1m`` on actual
  departure (``dep_act_utc``) and actual arrival (``arr_act_utc``) streams.
- Scheduled-timestamp-proxy immunity (DoD #3) and airborne separation.
- Adversarial self-exclusion including ``count: 1 -> 0`` and exact left-edge
  ``cutoff - 2h`` under half-open ``2h`` vs. ``4h`` windows.
- Simultaneous tie-shuffling determinism, fast-vs-batch & 1-row serving parity
  (``<= 1e-12``), and future-perturbation / future-deletion invariance on M0-09
  synthetic fixtures.
"""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import polars as pl
import pytest

from flight_ml.domain import brt_wall_to_utc
from flight_ml.infrastructure.data.auxiliary_ingestion import ingest_auxiliary_datasets
from flight_ml.infrastructure.data.synthetic import SyntheticDatasetSummary
from flight_ml.infrastructure.data.vra_sanitizer import sanitize_vra_dataset
from flight_ml.infrastructure.features import (
    NETWORK_CASCADE_OUTPUT_COLUMNS,
    WEATHER_METAR_OUTPUT_COLUMNS,
    build_network_cascade_index,
    build_weather_metar_index,
    query_network_cascade_features,
    query_weather_metar_features,
)


def _metar_row(
    icao: str,
    valid_utc: datetime,
    *,
    vis: float = 6.21,
    ceil: float | None = None,
    fog: bool = False,
    wx: str | None = None,
    wind: float = 5.0,
    temp: float = 20.0,
    dewp: float = 15.0,
) -> dict[str, Any]:
    return {
        "aerodrome_icao": icao,
        "valid_utc": valid_utc,
        "visibility_sm": vis,
        "ceiling_ft": ceil,
        "has_fog_mist": fog,
        "wxcodes": wx,
        "wind_speed_kt": wind,
        "temp_c": temp,
        "dewpoint_c": dewp,
    }


def _make_metar_df(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "aerodrome_icao": pl.String(),
            "valid_utc": pl.Datetime("us", "UTC"),
            "visibility_sm": pl.Float64(),
            "ceiling_ft": pl.Float64(),
            "has_fog_mist": pl.Boolean(),
            "wxcodes": pl.String(),
            "wind_speed_kt": pl.Float64(),
            "temp_c": pl.Float64(),
            "dewpoint_c": pl.Float64(),
        },
    )


def _make_history_df(
    rows: list[tuple[str, str, str, str, datetime, datetime, int, int]],
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "flight_key": [r[0] for r in rows],
            "airline_icao": [r[1] for r in rows],
            "origin_icao": [r[2] for r in rows],
            "dest_icao": [r[3] for r in rows],
            "dep_act_utc": [r[4] for r in rows],
            "arr_act_utc": [r[5] for r in rows],
            "dep_delay_min": [r[6] for r in rows],
            "arr_delay_min": [r[7] for r in rows],
        },
        schema={
            "flight_key": pl.String(),
            "airline_icao": pl.String(),
            "origin_icao": pl.String(),
            "dest_icao": pl.String(),
            "dep_act_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "dep_delay_min": pl.Int64(),
            "arr_delay_min": pl.Int64(),
        },
    )


def _make_targets_df(rows: list[tuple[str, str, str, str, datetime]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "flight_key": [r[0] for r in rows],
            "airline_icao": [r[1] for r in rows],
            "origin_icao": [r[2] for r in rows],
            "dest_icao": [r[3] for r in rows],
            "dep_sched_utc": [r[4] for r in rows],
        },
        schema={
            "flight_key": pl.String(),
            "airline_icao": pl.String(),
            "origin_icao": pl.String(),
            "dest_icao": pl.String(),
            "dep_sched_utc": pl.Datetime("us", "UTC"),
        },
    )


# ---------------------------------------------------------------------------
# 1. METAR boundary tests: cutoff - 2h - 1m, -2h - 1us, -2h, -1m, 0, +1us, +1m
# ---------------------------------------------------------------------------


@pytest.mark.leakage
@pytest.mark.parametrize("exec_path", ["fast", "batch"])
def test_metar_exact_cutoff_and_2h_tolerance_boundaries_origin_and_dest(
    exec_path: Literal["fast", "batch"],
) -> None:
    dep_sched = datetime(2025, 6, 25, 14, 0, tzinfo=UTC)
    c = dep_sched - timedelta(hours=2)  # 12:00:00 UTC

    boundary_cases: list[tuple[str, timedelta, bool]] = [
        ("m2h_1m", -timedelta(hours=2, minutes=1), False),
        ("m2h_1us", -timedelta(hours=2, microseconds=1), False),
        ("m2h_exact", -timedelta(hours=2), True),
        ("m1m", -timedelta(minutes=1), True),
        ("exact_cutoff", timedelta(0), True),
        ("p1us", timedelta(microseconds=1), False),
        ("p1m", timedelta(minutes=1), False),
    ]

    for label, delta, should_match in boundary_cases:
        obs_ts = c + delta
        # Test both origin-only and dest-only matching at exact boundary offset.
        metar = _make_metar_df(
            [
                _metar_row("SBSP", obs_ts, vis=0.12, ceil=100.0, fog=True, wx="FG"),
                _metar_row("SBRJ", obs_ts, vis=0.25, ceil=200.0, fog=True, wx="FG"),
            ]
        )
        idx = build_weather_metar_index(metar)
        target = _make_targets_df([(f"T_{label}", "AZU", "SBSP", "SBRJ", dep_sched)])
        out = query_weather_metar_features(
            target,
            idx,
            include_observation_timestamps=True,
            _execution_path=exec_path,
        )
        row = out.row(0, named=True)
        if should_match:
            assert row["origin_metar_missing"] == 0, f"{exec_path}/{label}: origin should match"
            assert row["dest_metar_missing"] == 0, f"{exec_path}/{label}: dest should match"
            assert row["metar_missing"] == 0
            assert row["origin_visibility_sm"] == pytest.approx(0.12)
            assert row["dest_visibility_sm"] == pytest.approx(0.25)
            assert row["_origin_metar_valid_utc"] == obs_ts
            assert row["_dest_metar_valid_utc"] == obs_ts
        else:
            assert row["origin_metar_missing"] == 1, f"{exec_path}/{label}: origin must miss"
            assert row["dest_metar_missing"] == 1, f"{exec_path}/{label}: dest must miss"
            assert row["metar_missing"] == 1
            assert row["origin_visibility_sm"] is None
            assert row["dest_visibility_sm"] is None
            assert row["origin_has_fog_mist"] is None
            assert row["_origin_metar_valid_utc"] is None
            assert row["_dest_metar_valid_utc"] is None

    # Fallback check: when BOTH cutoff - 1m AND cutoff + 1m exist, MUST select cutoff - 1m!
    fallback_metar = _make_metar_df(
        [
            _metar_row("SBSP", c - timedelta(minutes=1), vis=5.5, ceil=3000.0, fog=False),
            _metar_row("SBSP", c + timedelta(minutes=1), vis=0.06, ceil=100.0, fog=True, wx="FG"),
            _metar_row("SBRJ", c, vis=4.0, ceil=1200.0, fog=False),
            _metar_row("SBRJ", c + timedelta(minutes=1), vis=0.10, ceil=100.0, fog=True, wx="FG"),
        ]
    )
    fb_idx = build_weather_metar_index(fallback_metar)
    fb_out = query_weather_metar_features(
        _make_targets_df([("T_FALLBACK", "AZU", "SBSP", "SBRJ", dep_sched)]),
        fb_idx,
        include_observation_timestamps=True,
        _execution_path=exec_path,
    ).row(0, named=True)
    assert fb_out["origin_visibility_sm"] == pytest.approx(5.5)
    assert fb_out["origin_has_fog_mist"] == 0
    assert fb_out["_origin_metar_valid_utc"] == c - timedelta(minutes=1)
    assert fb_out["dest_visibility_sm"] == pytest.approx(4.0)
    assert fb_out["dest_has_fog_mist"] == 0
    assert fb_out["_dest_metar_valid_utc"] == c


# ---------------------------------------------------------------------------
# 2. Network-cascade exact cutoff boundaries (cutoff - 1m, cutoff, cutoff + 1m)
# ---------------------------------------------------------------------------


@pytest.mark.leakage
@pytest.mark.parametrize("exec_path", ["fast", "batch"])
def test_network_cascade_exact_boundaries_for_actual_departures_and_arrivals(
    exec_path: Literal["fast", "batch"],
) -> None:
    dep_sched = datetime(2025, 7, 10, 14, 0, tzinfo=UTC)
    c = dep_sched - timedelta(hours=2)  # 12:00:00 UTC

    # Departure stream boundaries on SBSP -> SBGR (AZU):
    # - Exact left edge c - 2h: EXCLUDED from 2h, INCLUDED in 4h! (dep_delay = 100)
    # - c - 2h + 1us: INCLUDED in 2h & 4h (dep_delay = 10)
    # - c - 1m: INCLUDED in 2h & 4h (dep_delay = 20)
    # - c (exact): INCLUDED in 2h & 4h (dep_delay = 90)
    # - c + 1us: EXCLUDED! (dep_delay = 1000)
    # - c + 1m: EXCLUDED! (dep_delay = 2000)
    # Arrival stream boundaries on SBGR -> SBRJ (dest == SBRJ, GLO):
    # - Exact left edge c - 2h: EXCLUDED from 2h! (arr_delay = 500)
    # - c - 2h + 1us: INCLUDED in 2h (arr_delay = 0)
    # - c - 1m: INCLUDED in 2h (arr_delay = 30)
    # - c (exact): INCLUDED in 2h (arr_delay = 90)
    # - c + 1us: EXCLUDED! (arr_delay = 1000)
    # - c + 1m: EXCLUDED! (arr_delay = 2000)
    far_future = c + timedelta(hours=10)
    far_past = c - timedelta(hours=10)

    history = _make_history_df(
        [
            ("D_M2H_EXACT", "AZU", "SBSP", "SBGR", c - timedelta(hours=2), far_future, 100, 0),
            (
                "D_M2H_P1US",
                "AZU",
                "SBSP",
                "SBGR",
                c - timedelta(hours=2) + timedelta(microseconds=1),
                far_future,
                10,
                0,
            ),
            ("D_M1M", "AZU", "SBSP", "SBGR", c - timedelta(minutes=1), far_future, 20, 0),
            ("D_EXACT", "AZU", "SBSP", "SBGR", c, far_future, 90, 0),
            (
                "D_P1US",
                "AZU",
                "SBSP",
                "SBGR",
                c + timedelta(microseconds=1),
                far_future,
                1000,
                0,
            ),
            ("D_P1M", "AZU", "SBSP", "SBGR", c + timedelta(minutes=1), far_future, 2000, 0),
            ("A_M2H_EXACT", "GLO", "SBGR", "SBRJ", far_past, c - timedelta(hours=2), 0, 500),
            (
                "A_M2H_P1US",
                "GLO",
                "SBGR",
                "SBRJ",
                far_past,
                c - timedelta(hours=2) + timedelta(microseconds=1),
                0,
                0,
            ),
            ("A_M1M", "GLO", "SBGR", "SBRJ", far_past, c - timedelta(minutes=1), 0, 30),
            ("A_EXACT", "GLO", "SBGR", "SBRJ", far_past, c, 0, 90),
            (
                "A_P1US",
                "GLO",
                "SBGR",
                "SBRJ",
                far_past,
                c + timedelta(microseconds=1),
                0,
                1000,
            ),
            ("A_P1M", "GLO", "SBGR", "SBRJ", far_past, c + timedelta(minutes=1), 0, 2000),
        ]
    )
    idx = build_network_cascade_index(history)
    target = _make_targets_df([("T_BOUNDARY", "AZU", "SBSP", "SBRJ", dep_sched)])
    out = query_network_cascade_features(
        target,
        idx,
        include_observation_timestamps=True,
        _execution_path=exec_path,
    ).row(0, named=True)

    # Departure 2h: D_M2H_P1US (10), D_M1M (20), D_EXACT (90) -> count=3, mean=40.0
    # Departure 4h: + D_M2H_EXACT (100) -> count=4, mean=55.0
    assert out["orig_dep_count_2h"] == 3
    assert out["orig_dep_mean_delay_2h"] == pytest.approx(40.0, abs=1e-12)
    assert out["orig_dep_del15_rate_2h"] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert out["orig_dep_sev60_rate_2h"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert out["orig_dep_mean_delay_4h"] == pytest.approx(55.0, abs=1e-12)
    assert out["_max_network_dep_act_utc"] == c

    # Arrival 2h at dest SBRJ: A_M2H_P1US (0), A_M1M (30), A_EXACT (90) -> count=3, mean=40.0
    assert out["dest_arr_count_2h"] == 3
    assert out["dest_arr_mean_delay_2h"] == pytest.approx(40.0, abs=1e-12)
    assert out["dest_arr_sev60_rate_2h"] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert out["_max_network_arr_act_utc"] == c


# ---------------------------------------------------------------------------
# 3. Scheduled-timestamp-proxy immunity & airborne cross-contamination (DoD #3)
# ---------------------------------------------------------------------------


@pytest.mark.leakage
@pytest.mark.parametrize("exec_path", ["fast", "batch"])
def test_scheduled_time_never_used_as_proxy_and_airborne_arrival_never_leaks(
    exec_path: Literal["fast", "batch"],
) -> None:
    dep_sched = datetime(2025, 8, 5, 14, 0, tzinfo=UTC)
    c = dep_sched - timedelta(hours=2)  # 12:00 UTC

    # Even if history_clean ALSO carries dep_sched_utc and arr_sched_utc columns:
    # 1. H_LATE_DEP: scheduled BEFORE cutoff (dep_sched = c - 1h, arr_sched = c - 10m),
    #    but ACTUALLY departed at c + 1m (+61 min delay) and landed at c + 61m (+71 min delay).
    #    MUST BE 100% INVISIBLE at cutoff!
    # 2. H_AIRBORNE: departed at c - 30m (dep_delay = 0), scheduled to arrive at c - 5m,
    #    but delayed in flight and ACTUALLY landed at c + 1m (arr_delay = +240 min!).
    #    MUST contribute ONLY its dep_delay=0 to departure features and ZERO to arrival features!
    # 3. H_EARLY_DEP: scheduled AFTER cutoff (dep_sched = c + 15m),
    #    but ACTUALLY departed early at c - 1m (dep_delay = -16 min), landed at c + 45m.
    #    MUST contribute its dep_delay=-16 to departure features and ZERO to arrival features!
    history_with_sched = pl.DataFrame(
        {
            "flight_key": ["H_LATE_DEP", "H_AIRBORNE", "H_EARLY_DEP"],
            "airline_icao": ["AZU", "AZU", "AZU"],
            "origin_icao": ["SBSP", "SBSP", "SBSP"],
            "dest_icao": ["SBRJ", "SBRJ", "SBRJ"],
            "dep_sched_utc": [
                c - timedelta(hours=1),
                c - timedelta(minutes=30),
                c + timedelta(minutes=15),
            ],
            "arr_sched_utc": [
                c - timedelta(minutes=10),
                c - timedelta(minutes=5),
                c + timedelta(hours=1, minutes=15),
            ],
            "dep_act_utc": [
                c + timedelta(minutes=1),
                c - timedelta(minutes=30),
                c - timedelta(minutes=1),
            ],
            "arr_act_utc": [
                c + timedelta(minutes=61),
                c + timedelta(minutes=1),
                c + timedelta(minutes=45),
            ],
            "dep_delay_min": [61, 0, -16],
            "arr_delay_min": [71, 240, -30],
        },
        schema={
            "flight_key": pl.String(),
            "airline_icao": pl.String(),
            "origin_icao": pl.String(),
            "dest_icao": pl.String(),
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
            "dep_act_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "dep_delay_min": pl.Int64(),
            "arr_delay_min": pl.Int64(),
        },
    )

    idx = build_network_cascade_index(history_with_sched)
    out = query_network_cascade_features(
        _make_targets_df([("T_NO_PROXY", "AZU", "SBSP", "SBRJ", dep_sched)]),
        idx,
        include_observation_timestamps=True,
        _execution_path=exec_path,
    ).row(0, named=True)

    # Departure stream sees ONLY H_AIRBORNE (0) and H_EARLY_DEP (-16) -> count=2, mean=-8.0!
    assert out["orig_dep_count_2h"] == 2
    assert out["orig_dep_mean_delay_2h"] == pytest.approx(-8.0, abs=1e-12)
    assert out["orig_dep_del15_rate_2h"] == pytest.approx(0.0, abs=1e-12)
    assert out["orig_dep_sev60_rate_2h"] == pytest.approx(0.0, abs=1e-12)
    assert out["_max_network_dep_act_utc"] == c - timedelta(minutes=1)

    # Arrival stream sees ZERO flights (all 3 landed AFTER cutoff!) -> count=0, all None!
    assert out["dest_arr_count_2h"] == 0
    assert out["dest_arr_mean_delay_2h"] is None
    assert out["dest_arr_sev60_rate_2h"] is None
    assert out["system_arr_sev60_rate_2h"] is None
    assert out["_max_network_arr_act_utc"] is None


# ---------------------------------------------------------------------------
# 4. Adversarial self-exclusion: 1 -> 0, left-edge cutoff - W, & sole-bucket
# ---------------------------------------------------------------------------


@pytest.mark.leakage
@pytest.mark.parametrize("exec_path", ["fast", "batch"])
def test_adversarial_self_exclusion_count_one_to_zero_left_edge_and_timestamp_stepback(
    exec_path: Literal["fast", "batch"],
) -> None:
    dep_sched = datetime(2025, 9, 1, 14, 0, tzinfo=UTC)
    c = dep_sched - timedelta(hours=2)  # 12:00 UTC

    # Case A: Target flight has dep_delay_min == -120 -> dep_act_utc == cutoff_utc!
    # It is the SOLE flight in the entire history -> count transitions 1 -> 0!
    sole_self_hist = _make_history_df(
        [("SELF_M120", "AZU", "SBSP", "SBRJ", c, c + timedelta(hours=1), -120, -110)]
    )
    target_self = _make_targets_df([("SELF_M120", "AZU", "SBSP", "SBRJ", dep_sched)])
    sole_out = query_network_cascade_features(
        target_self,
        build_network_cascade_index(sole_self_hist),
        include_observation_timestamps=True,
        _execution_path=exec_path,
    ).row(0, named=True)
    assert sole_out["orig_dep_count_2h"] == 0
    assert sole_out["orig_dep_mean_delay_2h"] is None
    assert sole_out["orig_dep_del15_rate_2h"] is None
    assert sole_out["orig_dep_sev60_rate_2h"] is None
    assert sole_out["orig_dep_mean_delay_4h"] is None
    assert sole_out["airline_dep_mean_delay_2h"] is None
    assert sole_out["system_dep_mean_delay_2h"] is None
    assert sole_out["_max_network_dep_act_utc"] is None
    assert sole_out["_max_network_arr_act_utc"] is None

    # Case B: Sole-bucket latest timestamp step-back!
    # Another flight OTHER_1 departed at c - 25m (delay=18); SELF_M120 is sole occupant of c.
    # _max_network_dep_act_utc MUST step back to c - 25m!
    stepback_hist = _make_history_df(
        [
            (
                "OTHER_1",
                "AZU",
                "SBSP",
                "SBGR",
                c - timedelta(minutes=25),
                c + timedelta(hours=1),
                18,
                10,
            ),
            ("SELF_M120", "AZU", "SBSP", "SBRJ", c, c + timedelta(hours=1), -120, -110),
        ]
    )
    sb_out = query_network_cascade_features(
        target_self,
        build_network_cascade_index(stepback_hist),
        include_observation_timestamps=True,
        _execution_path=exec_path,
    ).row(0, named=True)
    assert sb_out["orig_dep_count_2h"] == 1
    assert sb_out["orig_dep_mean_delay_2h"] == pytest.approx(18.0, abs=1e-12)
    assert sb_out["_max_network_dep_act_utc"] == c - timedelta(minutes=25)

    # Case C: Shared latest timestamp bucket (bucket_n == 2 at exact c):
    # _max_network_dep_act_utc MUST stay at c (because OTHER_TIE also departed at c)!
    tie_hist = _make_history_df(
        [
            ("OTHER_TIE", "AZU", "SBSP", "SBGR", c, c + timedelta(hours=1), 30, 10),
            ("SELF_M120", "AZU", "SBSP", "SBRJ", c, c + timedelta(hours=1), -120, -110),
        ]
    )
    tie_out = query_network_cascade_features(
        target_self,
        build_network_cascade_index(tie_hist),
        include_observation_timestamps=True,
        _execution_path=exec_path,
    ).row(0, named=True)
    assert tie_out["orig_dep_count_2h"] == 1
    assert tie_out["orig_dep_mean_delay_2h"] == pytest.approx(30.0, abs=1e-12)
    assert tie_out["_max_network_dep_act_utc"] == c

    # Case D (Refinement #4): Exact left edge cutoff - 2h under self-exclusion!
    # SELF_EDGE has dep_act_utc == c - 2h (exact left edge of 2h window -> NOT in (c-2h, c],
    # MUST BE in (c-4h, c]!). OTHER_2H departed at c - 30m (delay=40).
    # OTHER_4H departed at c - 3h (delay=20).
    edge_hist = _make_history_df(
        [
            (
                "OTHER_4H",
                "AZU",
                "SBSP",
                "SBGR",
                c - timedelta(hours=3),
                c + timedelta(hours=1),
                20,
                0,
            ),
            (
                "SELF_EDGE",
                "AZU",
                "SBSP",
                "SBRJ",
                c - timedelta(hours=2),
                c + timedelta(hours=1),
                -120,
                0,
            ),
            (
                "OTHER_2H",
                "AZU",
                "SBSP",
                "SBGR",
                c - timedelta(minutes=30),
                c + timedelta(hours=1),
                40,
                0,
            ),
        ]
    )
    edge_ref_hist = edge_hist.filter(pl.col("flight_key") != "SELF_EDGE")
    edge_target = _make_targets_df([("SELF_EDGE", "AZU", "SBSP", "SBRJ", dep_sched)])

    edge_actual = query_network_cascade_features(
        edge_target,
        build_network_cascade_index(edge_hist),
        include_observation_timestamps=True,
        _execution_path=exec_path,
    )
    edge_expected = query_network_cascade_features(
        edge_target,
        build_network_cascade_index(edge_ref_hist),
        include_observation_timestamps=True,
        _execution_path=exec_path,
    )
    assert edge_actual.equals(edge_expected)
    r_edge = edge_actual.row(0, named=True)
    # 2h window sees ONLY OTHER_2H (count=1, mean=40.0); SELF_EDGE was NOT double-subtracted!
    assert r_edge["orig_dep_count_2h"] == 1
    assert r_edge["orig_dep_mean_delay_2h"] == pytest.approx(40.0, abs=1e-12)
    # 4h window sees OTHER_4H (20) and OTHER_2H (40) -> mean=30.0 (SELF_EDGE WAS subtracted!).
    assert r_edge["orig_dep_mean_delay_4h"] == pytest.approx(30.0, abs=1e-12)

    # Case E: Adversarial arrival self-exclusion (1 -> 0) and mutated-key collision (no underflow).
    adv_arr_hist = _make_history_df(
        [
            (
                "SELF_ARR",
                "AZU",
                "SBKP",
                "SBSP",
                c - timedelta(hours=1),
                c - timedelta(minutes=5),
                50,
                95,
            ),
        ]
    )
    # Target has flight_key SELF_ARR on a DIFFERENT route (TAM, SBGR -> SBRJ):
    # must subtract from system_arr without underflowing SBGR/SBRJ/TAM!
    mut_target = _make_targets_df([("SELF_ARR", "TAM", "SBGR", "SBRJ", dep_sched)])
    mut_out = query_network_cascade_features(
        mut_target,
        build_network_cascade_index(adv_arr_hist),
        include_observation_timestamps=True,
        _execution_path=exec_path,
    ).row(0, named=True)
    assert mut_out["orig_dep_count_2h"] == 0
    assert mut_out["dest_arr_count_2h"] == 0
    assert mut_out["system_dep_mean_delay_2h"] is None
    assert mut_out["system_arr_sev60_rate_2h"] is None
    assert mut_out["_max_network_dep_act_utc"] is None
    assert mut_out["_max_network_arr_act_utc"] is None


# ---------------------------------------------------------------------------
# 5. Simultaneous tie shuffling + fast-vs-batch & 1-row serving parity <= 1e-12
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_tie_shuffling_and_fast_vs_batch_and_single_row_serving_parity() -> None:
    t1 = datetime(2025, 5, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2025, 5, 1, 11, 30, tzinfo=UTC)

    hist_rows = [
        ("F1", "AZU", "SBSP", "SBRJ", t1, t1 + timedelta(minutes=55), 80, 90),
        ("F2", "AZU", "SBSP", "SBGR", t1, t1 + timedelta(minutes=55), -10, 0),
        ("F3", "GLO", "SBSP", "SBRJ", t1, t1 + timedelta(minutes=55), 25, 30),
        ("F4", "AZU", "SBKP", "SBSP", t1, t2, 15, 70),
        ("F5", "GLO", "SBRJ", "SBSP", t2, t2 + timedelta(minutes=50), 65, 10),
        ("F6", "TAM", "SBGR", "SBRJ", t2, t2 + timedelta(minutes=50), 0, 120),
        # Include a self-matching early departure (dep_delay=-120 -> dep_act == cutoff)!
        ("Q_SELF", "AZU", "SBSP", "SBRJ", t2, t2 + timedelta(hours=1), -120, -100),
    ]
    metar_rows = [
        _metar_row(
            "SBSP", t1, vis=3.0, ceil=1200.0, fog=False, wx="-RA", wind=10.0, temp=18.0, dewp=16.0
        ),
        _metar_row(
            "SBSP", t2, vis=0.19, ceil=200.0, fog=True, wx="FG", wind=4.0, temp=14.0, dewp=14.0
        ),
        _metar_row(
            "SBRJ",
            t1 + timedelta(minutes=30),
            vis=6.21,
            ceil=None,
            fog=False,
            wx=None,
            wind=7.0,
            temp=26.0,
            dewp=19.0,
        ),
        _metar_row(
            "SBGR",
            t2 - timedelta(minutes=15),
            vis=4.5,
            ceil=900.0,
            fog=False,
            wx="-TSRA",
            wind=15.0,
            temp=21.0,
            dewp=20.0,
        ),
    ]

    # Shuffle history & METAR input order with fixed seed -> must be bit-for-bit invariant!
    rng = random.Random(20261229)
    hist_shuffled = list(hist_rows)
    metar_shuffled = list(metar_rows)
    rng.shuffle(hist_shuffled)
    rng.shuffle(metar_shuffled)

    net_idx_a = build_network_cascade_index(_make_history_df(hist_rows))
    net_idx_b = build_network_cascade_index(_make_history_df(hist_shuffled))
    wx_idx_a = build_weather_metar_index(_make_metar_df(metar_rows))
    wx_idx_b = build_weather_metar_index(_make_metar_df(metar_shuffled))

    # Unsorted multi-row target query batch (non-monotonic timestamps, mixed airports).
    targets = _make_targets_df(
        [
            ("Q_LATE", "GLO", "SBRJ", "SBGR", t2 + timedelta(hours=3)),
            ("Q_SELF", "AZU", "SBSP", "SBRJ", t2 + timedelta(hours=2)),
            ("Q_EARLY", "TAM", "SBSP", "SBAC", t1 + timedelta(hours=2, minutes=10)),
            ("Q_COLD", "AZU", "SBCF", "SBPA", t1 - timedelta(hours=5)),
        ]
    )

    # 1. Tie-shuffling invariance + fast-vs-batch exact parity for network cascade.
    net_fast_a = query_network_cascade_features(
        targets, net_idx_a, include_observation_timestamps=True, _execution_path="fast"
    )
    net_fast_b = query_network_cascade_features(
        targets, net_idx_b, include_observation_timestamps=True, _execution_path="fast"
    )
    net_batch_a = query_network_cascade_features(
        targets, net_idx_a, include_observation_timestamps=True, _execution_path="batch"
    )
    assert net_fast_a.equals(net_fast_b)
    assert net_fast_a["flight_key"].to_list() == ["Q_LATE", "Q_SELF", "Q_EARLY", "Q_COLD"]

    # 1-row serving loop parity against batch path <= 1e-12 across every column.
    net_1row = pl.concat(
        [
            query_network_cascade_features(
                targets.slice(i, 1),
                net_idx_a,
                include_observation_timestamps=True,
                _execution_path="fast",
            )
            for i in range(targets.height)
        ],
        how="vertical",
    )
    for col in net_batch_a.columns:
        if net_batch_a.schema[col] == pl.Float64:
            for v_b, v_f, v_1 in zip(
                net_batch_a[col].to_list(),
                net_fast_a[col].to_list(),
                net_1row[col].to_list(),
                strict=True,
            ):
                if v_b is None:
                    assert v_f is None
                    assert v_1 is None
                else:
                    assert v_f is not None
                    assert math.isclose(v_b, v_f, abs_tol=1e-12)
                    assert v_1 is not None
                    assert math.isclose(v_b, v_1, abs_tol=1e-12)
        else:
            assert net_batch_a[col].equals(net_fast_a[col])
            assert net_batch_a[col].equals(net_1row[col])

    # 2. Shuffling invariance + fast-vs-batch + 1-row serving parity for METAR weather.
    wx_fast_a = query_weather_metar_features(
        targets, wx_idx_a, include_observation_timestamps=True, _execution_path="fast"
    )
    wx_fast_b = query_weather_metar_features(
        targets, wx_idx_b, include_observation_timestamps=True, _execution_path="fast"
    )
    wx_batch_a = query_weather_metar_features(
        targets, wx_idx_a, include_observation_timestamps=True, _execution_path="batch"
    )
    wx_1row = pl.concat(
        [
            query_weather_metar_features(
                targets.slice(i, 1),
                wx_idx_a,
                include_observation_timestamps=True,
                _execution_path="fast",
            )
            for i in range(targets.height)
        ],
        how="vertical",
    )
    assert wx_fast_a.equals(wx_fast_b)
    assert wx_fast_a.equals(wx_batch_a)
    assert wx_fast_a.equals(wx_1row)


# ---------------------------------------------------------------------------
# 6. Future-perturbation & future-deletion invariance on M0-09 synthetic fixtures
# ---------------------------------------------------------------------------


@pytest.mark.leakage
def test_future_perturbation_and_deletion_leave_all_39_m1_06_features_unchanged(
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
    max_cutoff = pivot_utc - timedelta(hours=2)

    # Baseline on full synthetic dataset.
    base_wx_idx = build_weather_metar_index(aux.metar_df, aerodromes_df=aux.aerodromes_df)
    base_net_idx = build_network_cascade_index(sanitized.clean_df, aerodromes_df=aux.aerodromes_df)

    base_wx = query_weather_metar_features(targets, base_wx_idx, aerodromes_df=aux.aerodromes_df)
    base_net = query_network_cascade_features(
        targets, base_net_idx, aerodromes_df=aux.aerodromes_df
    )
    assert tuple(base_wx.columns) == ("flight_key", *WEATHER_METAR_OUTPUT_COLUMNS)
    assert tuple(base_net.columns) == ("flight_key", *NETWORK_CASCADE_OUTPUT_COLUMNS)

    # Verify fast vs batch parity over the full M0-09 target slice as well.
    base_wx_batch = query_weather_metar_features(
        targets, base_wx_idx, aerodromes_df=aux.aerodromes_df, _execution_path="batch"
    )
    base_net_batch = query_network_cascade_features(
        targets, base_net_idx, aerodromes_df=aux.aerodromes_df, _execution_path="batch"
    )
    assert base_wx.equals(base_wx_batch)
    assert base_net.equals(base_net_batch)

    # Perturb ALL post-cutoff METAR rows, ALL post-cutoff departures, and ALL post-cutoff arrivals.
    perturbed_metar = aux.metar_df.with_columns(
        pl.when(pl.col("valid_utc") > max_cutoff)
        .then(pl.lit(0.01))
        .otherwise(pl.col("visibility_sm"))
        .alias("visibility_sm"),
        pl.when(pl.col("valid_utc") > max_cutoff)
        .then(pl.lit(True))
        .otherwise(pl.col("has_fog_mist"))
        .alias("has_fog_mist"),
        pl.when(pl.col("valid_utc") > max_cutoff)
        .then(pl.lit("+TSRA FG"))
        .otherwise(pl.col("wxcodes"))
        .alias("wxcodes"),
    )
    perturbed_clean = sanitized.clean_df.with_columns(
        pl.when(pl.col("dep_act_utc") > max_cutoff)
        .then(pl.lit(2800, dtype=pl.Int64))
        .otherwise(pl.col("dep_delay_min"))
        .alias("dep_delay_min"),
        pl.when(pl.col("arr_act_utc") > max_cutoff)
        .then(pl.lit(2800, dtype=pl.Int64))
        .otherwise(pl.col("arr_delay_min"))
        .alias("arr_delay_min"),
    )

    pert_wx = query_weather_metar_features(
        targets,
        build_weather_metar_index(perturbed_metar, aerodromes_df=aux.aerodromes_df),
        aerodromes_df=aux.aerodromes_df,
    )
    pert_net = query_network_cascade_features(
        targets,
        build_network_cascade_index(perturbed_clean, aerodromes_df=aux.aerodromes_df),
        aerodromes_df=aux.aerodromes_df,
    )
    assert base_wx.equals(pert_wx)
    assert base_net.equals(pert_net)

    # Delete ALL post-cutoff METAR rows and ALL flights whose dep_act_utc > max_cutoff
    # (which implies arr_act_utc > max_cutoff as well) -> STILL bit-for-bit identical!
    trunc_metar = aux.metar_df.filter(pl.col("valid_utc") <= max_cutoff)
    trunc_clean = sanitized.clean_df.filter(pl.col("dep_act_utc") <= max_cutoff)

    trunc_wx = query_weather_metar_features(
        targets,
        build_weather_metar_index(trunc_metar, aerodromes_df=aux.aerodromes_df),
        aerodromes_df=aux.aerodromes_df,
    )
    trunc_net = query_network_cascade_features(
        targets,
        build_network_cascade_index(trunc_clean, aerodromes_df=aux.aerodromes_df),
        aerodromes_df=aux.aerodromes_df,
    )
    assert base_wx.equals(trunc_wx)
    assert base_net.equals(trunc_net)
