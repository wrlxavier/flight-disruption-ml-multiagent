"""Unit tests for causal T-2 h network-cascade features (`M1-06`)."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from flight_ml.domain import (
    InvalidSnapshotError,
    InvalidTimestampError,
    PostCutoffFeatureError,
)
from flight_ml.infrastructure.features import (
    NETWORK_CASCADE_COUNT_COLUMNS,
    NETWORK_CASCADE_OUTPUT_COLUMNS,
    NETWORK_OBSERVATION_TIMESTAMP_COLUMNS,
    build_network_cascade_features,
    build_network_cascade_index,
    query_network_cascade_features,
    validate_network_cascade_features,
)


def _make_history(
    rows: list[tuple[str, str, str, str, datetime, datetime, int, int]],
) -> pl.DataFrame:
    """Build clean history from ``(key, airline, orig, dest, dep_act, arr_act, dep_d, arr_d)``."""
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


def _make_targets(rows: list[tuple[str, str, str, str, datetime]]) -> pl.DataFrame:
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
# 1. Hand-computed verification across all 5 propagation channels
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_hand_computed_all_five_network_cascade_channels() -> None:
    # Target flight: AZU flying SBSP -> SBRJ, dep_sched = 14:00 UTC -> cutoff = 12:00 UTC.
    dep_sched = datetime(2025, 5, 10, 14, 0, tzinfo=UTC)
    c = dep_sched - timedelta(hours=2)  # 12:00 UTC

    # Construct 6 historical flights exercising every channel & strict thresholds (15/16, 60/61):
    # H1: AZU, SBSP -> SBCF
    #   dep_act = c - 30m (in 2h & 4h), dep_delay = 61 (>15, >60)
    #   arr_act = c + 30m (FUTURE -> excluded from all arrival channels!)
    # H2: GLO, SBSP -> SBGR
    #   dep_act = c - 90m (in 2h & 4h), dep_delay = 15 (exact 15 -> NOT >15, NOT >60)
    #   arr_act = c - 15m (in 2h, dest=SBGR) arr_delay = 10
    # H3: TAM, SBSP -> SBPA
    #   dep_act = c - 3h (in 4h ONLY, outside 2h!), dep_delay = -15 (early!)
    #   arr_act = c - 1h (in 2h, dest=SBPA), arr_delay = 0
    # H4: AZU, SBKP -> SBSP  (inbound same-airline arrival at target's origin SBSP!)
    #   dep_act = c - 2h30m (outside 2h dep), dep_delay = 80
    #   arr_act = c - 45m (in 2h, 3h, 4h at dest=SBSP), arr_delay = 70 (>60)
    # H5: GLO, SBCF -> SBSP  (inbound other-airline arrival at target's origin SBSP!)
    #   dep_act = c - 4h30m (outside 4h), dep_delay = 5
    #   arr_act = c - 3h30m (in 4h ONLY at dest=SBSP, outside 2h & 3h), arr_delay = -10
    # H6: AZU, SBRJ -> SBGR  (departure from target's DEST SBRJ!)
    #   dep_act = c - 20m (in 2h at orig=SBRJ & airline=AZU & system), dep_delay = 20 (>15)
    #   arr_act = c + 40m (FUTURE -> excluded from arrivals!)
    # H7: GLO, SBGR -> SBRJ  (arrival at target's DEST SBRJ!)
    #   dep_act = c - 2h15m (outside 2h dep), dep_delay = 60
    #   arr_act = c - 50m (in 2h at dest=SBRJ & system), arr_delay = 60 (exact 60 -> NOT >60!)
    # H8: AZU, SBGR -> SBRJ (arrival at target's DEST SBRJ & airline=AZU!)
    #   dep_act = c - 3h40m (outside 2h dep), dep_delay = 100
    #   arr_act = c - 2h30m (in 3h for AZU, outside 2h for dest=SBRJ!), arr_delay = 120 (>60)
    history = _make_history(
        [
            (
                "H1",
                "AZU",
                "SBSP",
                "SBCF",
                c - timedelta(minutes=30),
                c + timedelta(minutes=30),
                61,
                90,
            ),
            (
                "H2",
                "GLO",
                "SBSP",
                "SBGR",
                c - timedelta(minutes=90),
                c - timedelta(minutes=15),
                15,
                10,
            ),
            ("H3", "TAM", "SBSP", "SBPA", c - timedelta(hours=3), c - timedelta(hours=1), -15, 0),
            (
                "H4",
                "AZU",
                "SBKP",
                "SBSP",
                c - timedelta(hours=2, minutes=30),
                c - timedelta(minutes=45),
                80,
                70,
            ),
            (
                "H5",
                "GLO",
                "SBCF",
                "SBSP",
                c - timedelta(hours=4, minutes=30),
                c - timedelta(hours=3, minutes=30),
                5,
                -10,
            ),
            (
                "H6",
                "AZU",
                "SBRJ",
                "SBGR",
                c - timedelta(minutes=20),
                c + timedelta(minutes=40),
                20,
                40,
            ),
            (
                "H7",
                "GLO",
                "SBGR",
                "SBRJ",
                c - timedelta(hours=2, minutes=15),
                c - timedelta(minutes=50),
                60,
                60,
            ),
            (
                "H8",
                "AZU",
                "SBGR",
                "SBRJ",
                c - timedelta(hours=3, minutes=40),
                c - timedelta(hours=2, minutes=30),
                100,
                120,
            ),
        ]
    )
    target = _make_targets([("T_MAIN", "AZU", "SBSP", "SBRJ", dep_sched)])
    out = build_network_cascade_features(
        target,
        history_clean=history,
        include_observation_timestamps=True,
    )
    assert tuple(out.columns) == (
        "flight_key",
        *NETWORK_CASCADE_OUTPUT_COLUMNS,
        *NETWORK_OBSERVATION_TIMESTAMP_COLUMNS,
    )
    r = out.row(0, named=True)

    # Channel A: Origin (SBSP) departures
    # 2h: H1 (61), H2 (15) -> count=2, mean=38.0, del15=1/2=0.5, sev60=1/2=0.5
    # 4h: H1 (61), H2 (15), H3 (-15) -> count=3, mean=61/3
    assert r["orig_dep_count_2h"] == 2
    assert r["orig_dep_mean_delay_2h"] == pytest.approx(38.0, abs=1e-12)
    assert r["orig_dep_del15_rate_2h"] == pytest.approx(0.5, abs=1e-12)
    assert r["orig_dep_sev60_rate_2h"] == pytest.approx(0.5, abs=1e-12)
    assert r["orig_dep_mean_delay_4h"] == pytest.approx(61.0 / 3.0, abs=1e-12)

    # Channel B: Origin (SBSP) inbound arrivals (dest == SBSP)
    # 2h: H4 (70) -> count=1, mean=70.0, sev60=1.0
    # 4h: H4 (70), H5 (-10) -> count=2, mean=30.0
    assert r["orig_arr_count_2h"] == 1
    assert r["orig_arr_mean_delay_2h"] == pytest.approx(70.0, abs=1e-12)
    assert r["orig_arr_sev60_rate_2h"] == pytest.approx(1.0, abs=1e-12)
    assert r["orig_arr_mean_delay_4h"] == pytest.approx(30.0, abs=1e-12)

    # Channel C: Same-airline (AZU) inbound arrivals at origin (SBSP) in 3h
    # 3h: H4 (70) -> count=1, mean=70.0, sev60=1.0
    assert r["airline_orig_arr_count_3h"] == 1
    assert r["airline_orig_arr_mean_delay_3h"] == pytest.approx(70.0, abs=1e-12)
    assert r["airline_orig_arr_sev60_rate_3h"] == pytest.approx(1.0, abs=1e-12)

    # Channel D: Destination (SBRJ) arrivals (2h) & departures (2h)
    # dest_arr 2h: H7 (60 -> NOT >60!) -> count=1, mean=60.0, sev60=0.0
    # dest_dep 2h: H6 (20) -> count=1, mean=20.0
    assert r["dest_arr_count_2h"] == 1
    assert r["dest_arr_mean_delay_2h"] == pytest.approx(60.0, abs=1e-12)
    assert r["dest_arr_sev60_rate_2h"] == pytest.approx(0.0, abs=1e-12)
    assert r["dest_dep_mean_delay_2h"] == pytest.approx(20.0, abs=1e-12)

    # Channel E: Airline-wide (AZU) & national system-wide
    # airline_dep 2h (AZU): H1 (61), H6 (20) -> mean=40.5
    # airline_arr 3h (AZU): H4 (70, >60), H8 (120, >60) -> sev60=2/2=1.0
    # system_dep 2h: H1 (61), H2 (15), H6 (20) -> mean=96/3=32.0
    # system_arr 2h: H2 (10), H3 (0), H4 (70, >60), H7 (60, NOT >60) -> sev60=1/4=0.25
    assert r["airline_dep_mean_delay_2h"] == pytest.approx(40.5, abs=1e-12)
    assert r["airline_arr_sev60_rate_3h"] == pytest.approx(1.0, abs=1e-12)
    assert r["system_dep_mean_delay_2h"] == pytest.approx(32.0, abs=1e-12)
    assert r["system_arr_sev60_rate_2h"] == pytest.approx(0.25, abs=1e-12)

    # Exact observation timestamps (latest <= cutoff across 4h lookback):
    # Max dep <= c is H6 at c - 20m; max arr <= c is H2 at c - 15m.
    assert r["_max_network_dep_act_utc"] == c - timedelta(minutes=20)
    assert r["_max_network_arr_act_utc"] == c - timedelta(minutes=15)


# ---------------------------------------------------------------------------
# 2. Empty windows, unclamped negative delays, canonical ICAOs & row ordering
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_empty_windows_negative_delays_canonical_icao_and_order_preservation() -> None:
    c = datetime(2025, 6, 1, 10, 0, tzinfo=UTC)
    aero = pl.DataFrame(
        {
            "airport_id": [1, 2],
            "canonical_icao": ["SBVC", "SBSP"],
            "ident": ["BR-0569", "SBSP"],
            "icao_code": ["SBVC", "SBSP"],
            "gps_code": ["SBVC", "SBSP"],
            "name": ["Vitoria da Conquista", "Congonhas"],
            "iso_region": ["BR-BA", "BR-SP"],
            "municipality": ["Vitoria da Conquista", "Sao Paulo"],
        }
    )

    # Early-departing / early-arriving flight on BR-0569 -> SBSP.
    hist = _make_history(
        [
            (
                "H_EARLY",
                "AZU",
                "BR-0569",
                "SBSP",
                c - timedelta(minutes=45),
                c - timedelta(minutes=10),
                -25,
                -18,
            )
        ]
    )
    idx = build_network_cascade_index(hist, aerodromes_df=aero)

    # Unsorted targets: T_EMPTY has no activity in any window; T_NEG sees negative means via SBVC.
    targets = _make_targets(
        [
            ("T_EMPTY", "TAM", "SBCF", "SBPA", c - timedelta(hours=10)),
            ("T_NEG", "azu", " sbvc ", " sbsp ", c + timedelta(hours=2)),
        ]
    )
    out = query_network_cascade_features(
        targets,
        idx,
        aerodromes_df=aero,
        include_observation_timestamps=True,
    )
    assert out["flight_key"].to_list() == ["T_EMPTY", "T_NEG"]

    r_empty = out.row(0, named=True)
    for cc in NETWORK_CASCADE_COUNT_COLUMNS:
        assert r_empty[cc] == 0
    for col in NETWORK_CASCADE_OUTPUT_COLUMNS:
        if col not in NETWORK_CASCADE_COUNT_COLUMNS:
            assert r_empty[col] is None
    assert r_empty["_max_network_dep_act_utc"] is None
    assert r_empty["_max_network_arr_act_utc"] is None

    r_neg = out.row(1, named=True)
    assert r_neg["orig_dep_count_2h"] == 1
    assert r_neg["orig_dep_mean_delay_2h"] == pytest.approx(-25.0, abs=1e-12)
    assert r_neg["orig_dep_del15_rate_2h"] == pytest.approx(0.0, abs=1e-12)
    assert r_neg["dest_arr_count_2h"] == 1
    assert r_neg["dest_arr_mean_delay_2h"] == pytest.approx(-18.0, abs=1e-12)
    assert r_neg["system_dep_mean_delay_2h"] == pytest.approx(-25.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Empty tables, input guards & validator negative controls (Refinement #5)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_empty_tables_input_guards_and_validator_rejections() -> None:
    empty_hist = _make_history([])
    empty_idx = build_network_cascade_index(empty_hist)
    assert empty_idx.event_count == 0

    empty_targets = _make_targets([])
    out_empty = query_network_cascade_features(empty_targets, empty_idx)
    assert out_empty.height == 0
    assert tuple(out_empty.columns) == ("flight_key", *NETWORK_CASCADE_OUTPUT_COLUMNS)

    out_empty_obs = query_network_cascade_features(
        empty_targets,
        empty_idx,
        include_observation_timestamps=True,
    )
    assert tuple(out_empty_obs.columns) == (
        "flight_key",
        *NETWORK_CASCADE_OUTPUT_COLUMNS,
        *NETWORK_OBSERVATION_TIMESTAMP_COLUMNS,
    )

    dep = datetime(2025, 4, 1, 14, 0, tzinfo=UTC)
    target = _make_targets([("T_ONLY", "AZU", "SBSP", "SBRJ", dep)])
    out_with_obs = query_network_cascade_features(
        target,
        empty_idx,
        include_observation_timestamps=True,
    )

    # Validator MUST reject helper observation timestamp columns (Refinement #5).
    with pytest.raises(InvalidSnapshotError, match="observation timestamp helper"):
        validate_network_cascade_features(out_with_obs, expect_flight_key=True)

    clean_out = out_with_obs.select(["flight_key", *NETWORK_CASCADE_OUTPUT_COLUMNS])
    validate_network_cascade_features(clean_out, expect_flight_key=True)

    # Validator rejects forbidden post-cutoff columns.
    with pytest.raises(PostCutoffFeatureError):
        validate_network_cascade_features(clean_out.with_columns(pl.lit(1).alias("dep_act_utc")))

    # Validator rejects NaN / inf.
    with pytest.raises(InvalidSnapshotError, match="non-finite"):
        validate_network_cascade_features(
            clean_out.with_columns(pl.lit(math.nan).alias("system_dep_mean_delay_2h"))
        )
    with pytest.raises(InvalidSnapshotError, match="non-finite"):
        validate_network_cascade_features(
            clean_out.with_columns(pl.lit(math.inf).alias("system_dep_mean_delay_2h"))
        )

    # Validator rejects negative count.
    with pytest.raises(InvalidSnapshotError, match="invalid entries"):
        validate_network_cascade_features(
            clean_out.with_columns(pl.lit(-1, dtype=pl.Int64).alias("orig_dep_count_2h"))
        )

    # Validator rejects out-of-range rate.
    with pytest.raises(InvalidSnapshotError, match="outside"):
        validate_network_cascade_features(
            clean_out.with_columns(pl.lit(1.2, dtype=pl.Float64).alias("system_arr_sev60_rate_2h"))
        )

    # Validator rejects count==0 with non-null derived feature, and count>0 with null derived.
    with pytest.raises(InvalidSnapshotError, match="when 'orig_dep_count_2h' == 0"):
        validate_network_cascade_features(
            clean_out.with_columns(pl.lit(5.0, dtype=pl.Float64).alias("orig_dep_mean_delay_2h"))
        )
    with pytest.raises(InvalidSnapshotError, match="when 'orig_dep_count_2h' > 0"):
        validate_network_cascade_features(
            clean_out.with_columns(pl.lit(1, dtype=pl.Int64).alias("orig_dep_count_2h"))
        )

    # Also verify multi-row (height > 1) Polars validation branch catches identical defects.
    clean_out_2 = pl.concat([clean_out, clean_out], how="vertical")
    with pytest.raises(InvalidSnapshotError, match="non-finite"):
        validate_network_cascade_features(
            clean_out_2.with_columns(pl.lit(math.nan).alias("system_dep_mean_delay_2h"))
        )
    with pytest.raises(InvalidSnapshotError, match="invalid entries"):
        validate_network_cascade_features(
            clean_out_2.with_columns(pl.lit(-1, dtype=pl.Int64).alias("orig_dep_count_2h"))
        )
    with pytest.raises(InvalidSnapshotError, match="outside"):
        validate_network_cascade_features(
            clean_out_2.with_columns(
                pl.lit(1.2, dtype=pl.Float64).alias("system_arr_sev60_rate_2h")
            )
        )
    with pytest.raises(InvalidSnapshotError, match="when 'orig_dep_count_2h' == 0"):
        validate_network_cascade_features(
            clean_out_2.with_columns(pl.lit(5.0, dtype=pl.Float64).alias("orig_dep_mean_delay_2h"))
        )
    with pytest.raises(InvalidSnapshotError, match="when 'orig_dep_count_2h' > 0"):
        validate_network_cascade_features(
            clean_out_2.with_columns(pl.lit(1, dtype=pl.Int64).alias("orig_dep_count_2h"))
        )

    # Duplicate flight_key and naive timestamps rejected at index build time.
    sample = _make_history(
        [("K1", "AZU", "SBSP", "SBRJ", dep - timedelta(hours=3), dep - timedelta(hours=2), 0, 0)]
    )
    with pytest.raises(ValueError, match="duplicate 'flight_key'"):
        build_network_cascade_index(pl.concat([sample, sample]))

    with pytest.raises(InvalidTimestampError):
        build_network_cascade_index(
            sample.with_columns(pl.col("dep_act_utc").dt.replace_time_zone(None))
        )
    with pytest.raises(InvalidTimestampError):
        build_network_cascade_index(
            sample.with_columns(pl.col("arr_act_utc").dt.replace_time_zone(None))
        )
    with pytest.raises(InvalidTimestampError):
        query_network_cascade_features(
            target.with_columns(pl.col("dep_sched_utc").dt.replace_time_zone(None)),
            empty_idx,
        )
