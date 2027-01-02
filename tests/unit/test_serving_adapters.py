"""Unit tests for M2-02 serving infrastructure adapters.

Covers protocol compliance, full scheduled population retention (including
later-cancelled flights and malformed-row resilience), point-in-time snapshot
delegation, atomic ``@champion`` state swapping, concurrent reload safety, and
failed-reload preservation + structured error logging.
"""

from __future__ import annotations

import logging
import threading
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from tests.unit.test_holdout_evaluation import (
    _build_synthetic_champion_bundle,
    _build_synthetic_interim_dataset,
)

from flight_ml.application import (
    ContextSnapshotPort,
    FindBackupFlights,
    FindBackupFlightsRequest,
    ModelRegistryPort,
    PredictorPort,
    PredictTactical,
    PredictTacticalRequest,
    ScheduleRepositoryPort,
)
from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    AmbiguousFlightKeyError,
    ContextSnapshot,
    FeatureStep,
    FlightKey,
    FlightNotFoundError,
    InvalidSnapshotError,
    ModelNotReadyError,
    ScheduledFlight,
    TripCriticality,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
    METAR_BR_FILENAME,
)
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
)
from flight_ml.infrastructure.features.point_in_time import (
    build_point_in_time_feature_index,
)
from flight_ml.infrastructure.ml.champion_bundle import (
    AtomicChampionBundle,
    AtomicChampionMetadata,
)
from flight_ml.infrastructure.ml.threshold_policy import (
    DEFAULT_DECISION_THRESHOLDS_REL_PATH,
    load_versioned_threshold_policy,
)
from flight_ml.infrastructure.mlops.model_registry import (
    LoadedChampionArtifact,
    RegisteredModelVersionInfo,
)
from flight_ml.infrastructure.serving import (
    MlflowChampionAdapter,
    PolarsContextSnapshotAdapter,
    PolarsScheduleRepositoryAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_POLICY_PATH = REPO_ROOT / DEFAULT_DECISION_THRESHOLDS_REL_PATH


def _make_loaded_artifact(
    bundle: AtomicChampionBundle,
    *,
    version: str,
    model_name: str = "flight-disruption-t2h",
    alias: str = "champion",
) -> LoadedChampionArtifact:
    uri = f"models:/{model_name}@{alias}"
    return LoadedChampionArtifact(
        bundle=bundle,
        version_info=RegisteredModelVersionInfo(
            model_name=model_name,
            version=version,
            run_id=f"run-{version}",
            source=f"mlartifacts/{version}",
            aliases=(alias,),
            tags={},
            current_stage="None",
            model_uri=uri,
        ),
        loaded_uri=uri,
    )


def _sample_schedule_df() -> pl.DataFrame:
    dep1 = brt_wall_to_utc(2026, 4, 9, 10, 0)
    dep2 = brt_wall_to_utc(2026, 4, 9, 12, 0)
    dep3 = brt_wall_to_utc(2026, 4, 9, 13, 0)
    return pl.DataFrame(
        [
            # Normal operated flight
            {
                "flight_key": f"SXA_1001_SBGR_SBGL_{dep1.strftime('%Y%m%dT%H%MZ')}",
                "airline_icao": "SXA",
                "flight_number": "1001",
                "origin_icao": "SBGR",
                "dest_icao": "SBGL",
                "dep_sched_utc": dep1,
                "arr_sched_utc": dep1 + timedelta(minutes=70),
                "equipment_model": "A320",
                "seat_count": 180,
                "codeshare": None,
                "flight_status": "REALIZADO",
                "is_cancelled": False,
                "arr_delay_min": 5,
            },
            # Later-cancelled flight (MUST be kept, outcome columns stripped!)
            {
                "flight_key": f"SXB_2002_SBGR_SBGL_{dep2.strftime('%Y%m%dT%H%MZ')}",
                "airline_icao": "SXB",
                "flight_number": "2002",
                "origin_icao": "SBGR",
                "dest_icao": "SBGL",
                "dep_sched_utc": dep2,
                "arr_sched_utc": dep2 + timedelta(minutes=75),
                "equipment_model": "B738",
                "seat_count": 0,  # Non-positive seat_count -> normalized to None
                "codeshare": "CS1",
                "flight_status": "CANCELADO",
                "is_cancelled": True,
                "arr_delay_min": None,
            },
            # Malformed ANAC VRA edge row: arr_sched_utc <= dep_sched_utc -> skipped + logged
            {
                "flight_key": f"SXC_3003_SBSP_SBCF_{dep3.strftime('%Y%m%dT%H%MZ')}",
                "airline_icao": "SXC",
                "flight_number": "3003",
                "origin_icao": "SBSP",
                "dest_icao": "SBCF",
                "dep_sched_utc": dep3,
                "arr_sched_utc": dep3,
                "equipment_model": "E195",
                "seat_count": 136,
                "codeshare": None,
                "flight_status": "REALIZADO",
                "is_cancelled": False,
                "arr_delay_min": 0,
            },
        ],
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "flight_number": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
            "equipment_model": pl.String,
            "seat_count": pl.Int32,
            "codeshare": pl.String,
            "flight_status": pl.String,
            "is_cancelled": pl.Boolean,
            "arr_delay_min": pl.Int64,
        },
    )


@pytest.mark.unit
def test_adapters_satisfy_application_port_protocols(tmp_path: Path) -> None:
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)

    sched_adapter = PolarsScheduleRepositoryAdapter.from_replay_interim_dir(interim_dir)
    snap_adapter = PolarsContextSnapshotAdapter.from_replay_interim_dir(interim_dir)
    bundle = _build_synthetic_champion_bundle(seed=7)
    champ_adapter = MlflowChampionAdapter(
        model_name="flight-disruption-t2h",
        loader=lambda: _make_loaded_artifact(bundle, version="1"),
    )

    assert isinstance(sched_adapter, ScheduleRepositoryPort)
    assert isinstance(snap_adapter, ContextSnapshotPort)
    assert isinstance(champ_adapter, ModelRegistryPort)
    assert isinstance(champ_adapter, PredictorPort)


@pytest.mark.unit
def test_schedule_adapter_retains_cancelled_flights_normalizes_seats_and_skips_malformed_rows(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="flight_disruption.ml_engine.schedule_adapter")
    adapter = PolarsScheduleRepositoryAdapter(_sample_schedule_df())

    # 1. Zero post-cutoff outcome/status/cancellation columns retained in memory.
    assert {c.lower() for c in adapter.indexed_columns}.isdisjoint(
        FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
    )

    # 2. Malformed row (arr_sched <= dep_sched) skipped and logged; cancelled flight retained.
    assert adapter.flight_count == 2
    assert adapter.skipped_invalid_row_count == 1
    assert any(
        getattr(rec, "event", rec.getMessage()) == "schedule_adapter_skipped_invalid_rows"
        for rec in caplog.records
    )

    # 3. Cancelled flight is resolvable by FlightKey and seat_count <= 0 normalized to None.
    dep2 = brt_wall_to_utc(2026, 4, 9, 12, 0)
    cancelled_key = FlightKey("SXB", "2002", "SBGR", "SBGL", dep2)
    matched = adapter.find_by_flight_key(cancelled_key)
    assert len(matched) == 1
    assert matched[0].flight_key == cancelled_key
    assert matched[0].seat_count is None
    assert matched[0].codeshare == "CS1"

    # 4. Half-open [start_utc, end_utc) window boundaries.
    dep1 = brt_wall_to_utc(2026, 4, 9, 10, 0)
    only_first = adapter.list_scheduled_flights(start_utc=dep1, end_utc=dep2)
    assert [f.flight_number for f in only_first] == ["1001"]

    both = adapter.list_scheduled_flights(
        start_utc=dep1,
        end_utc=dep2 + timedelta(microseconds=1),
    )
    assert [f.flight_number for f in both] == ["1001", "2002"]

    # Empty / reversed window returns empty tuple.
    assert adapter.list_scheduled_flights(start_utc=dep2, end_utc=dep1) == ()
    assert adapter.list_scheduled_flights(start_utc=dep1, end_utc=dep1) == ()

    # 5. FindBackupFlights includes later-cancelled scheduled flights without hindsight filtering.
    backup_uc = FindBackupFlights(schedule_repo=adapter, enforce_holdout_firewall=True)
    backup_res = backup_uc.execute(
        FindBackupFlightsRequest(flight_key=FlightKey("SXA", "1001", "SBGR", "SBGL", dep1))
    )
    assert [c.flight.flight_number for c in backup_res.candidates] == ["2002"]


@pytest.mark.unit
def test_schedule_adapter_preserves_duplicate_keys_for_ambiguity_and_missing_key_errors() -> None:
    dep1 = brt_wall_to_utc(2026, 4, 9, 10, 0)
    fk_str = f"SXA_1001_SBGR_SBGL_{dep1.strftime('%Y%m%dT%H%MZ')}"
    dup_df = pl.DataFrame(
        [
            {
                "flight_key": fk_str,
                "airline_icao": "SXA",
                "flight_number": "1001",
                "origin_icao": "SBGR",
                "dest_icao": "SBGL",
                "dep_sched_utc": dep1,
                "arr_sched_utc": dep1 + timedelta(minutes=70),
            },
            {
                "flight_key": fk_str,
                "airline_icao": "SXA",
                "flight_number": "1001",
                "origin_icao": "SBGR",
                "dest_icao": "SBGL",
                "dep_sched_utc": dep1,
                "arr_sched_utc": dep1 + timedelta(minutes=75),
            },
        ],
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "flight_number": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_sched_utc": pl.Datetime("us", "UTC"),
        },
    )
    adapter = PolarsScheduleRepositoryAdapter(dup_df)
    dup_key = FlightKey.parse(fk_str)
    assert len(adapter.find_by_flight_key(dup_key)) == 2

    missing_key = FlightKey("SXA", "9999", "SBGR", "SBGL", dep1)
    assert adapter.find_by_flight_key(missing_key) == ()

    # Verify PredictTactical surfaces distinct AmbiguousFlightKeyError / FlightNotFoundError.
    policy = load_versioned_threshold_policy(REAL_POLICY_PATH)
    bundle = _build_synthetic_champion_bundle(seed=13)
    champ = MlflowChampionAdapter(
        loader=lambda: _make_loaded_artifact(bundle, version="1"),
        load_on_init=True,
    )
    # Minimal dummy snapshot port never reached before schedule resolution fails.
    empty_snap_port = _UnusedSnapshotPort()
    uc = PredictTactical(
        schedule_repo=adapter,
        snapshot_port=empty_snap_port,
        predictor=champ,
        model_registry=champ,
        threshold_policy=policy,
    )
    with pytest.raises(AmbiguousFlightKeyError):
        uc.execute(
            PredictTacticalRequest(
                flight_key=dup_key,
                criticality=TripCriticality.NON_POSTPONABLE_COMMITMENT,
            )
        )
    with pytest.raises(FlightNotFoundError):
        uc.execute(
            PredictTacticalRequest(
                flight_key=missing_key,
                criticality=TripCriticality.NON_POSTPONABLE_COMMITMENT,
            )
        )


class _UnusedSnapshotPort:
    def get_snapshot(self, flight: ScheduledFlight) -> ContextSnapshot:
        raise AssertionError("Snapshot port should not be called when schedule resolution fails.")


@pytest.mark.unit
def test_champion_adapter_cold_start_hot_reload_and_failed_reload_keeps_previous_version(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)
    sched_adapter = PolarsScheduleRepositoryAdapter.from_replay_interim_dir(interim_dir)
    snap_adapter = PolarsContextSnapshotAdapter.from_replay_interim_dir(interim_dir)
    sample_flight = sched_adapter.list_scheduled_flights(
        start_utc=brt_wall_to_utc(2026, 4, 9, 0, 0),
        end_utc=brt_wall_to_utc(2026, 4, 10, 0, 0),
    )[0]
    snapshot = snap_adapter.get_snapshot(sample_flight)

    bundle_v1 = _build_synthetic_champion_bundle(seed=101, platt_b=-0.10)
    bundle_v2 = _build_synthetic_champion_bundle(seed=202, platt_b=+0.45)

    state: dict[str, Any] = {"mode": "v1"}

    def dynamic_loader() -> LoadedChampionArtifact:
        mode = state["mode"]
        if mode == "v1":
            return _make_loaded_artifact(bundle_v1, version="1")
        if mode == "v2":
            return _make_loaded_artifact(bundle_v2, version="2")
        if mode == "missing_alias":
            raise LookupError("models:/flight-disruption-t2h@champion not found")
        if mode == "schema_mismatch":
            bad_meta_dict = bundle_v2.metadata.to_dict()
            bad_meta_dict["feature_registry_version"] = "v9.9.9"
            bad_bundle = AtomicChampionBundle(
                booster=bundle_v2.booster,
                encoder=bundle_v2.encoder,
                calibrator=bundle_v2.calibrator,
                metadata=AtomicChampionMetadata.from_dict(bad_meta_dict),
                feature_list_artifact=bundle_v2.feature_list_artifact,
                data_manifest_artifact=bundle_v2.data_manifest_artifact,
            )
            return _make_loaded_artifact(bad_bundle, version="3")
        raise RuntimeError("corrupted MLflow artifact on disk")

    caplog.set_level(logging.INFO, logger="flight_disruption.ml_engine.champion_adapter")

    # 1. Cold start without load_on_init -> get_active_champion() is None, predict raises.
    adapter = MlflowChampionAdapter(
        model_name="flight-disruption-t2h",
        loader=dynamic_loader,
        load_on_init=False,
    )
    assert adapter.get_active_champion() is None
    with pytest.raises(ModelNotReadyError):
        adapter.predict(snapshot)

    # 2. Initial reload succeeds -> resolves version "1".
    info_v1 = adapter.reload_champion()
    assert info_v1.version == "1"
    assert info_v1.model_uri == "models:/flight-disruption-t2h@champion"
    assert info_v1.feature_registry_version == FEATURE_REGISTRY_V1.version
    assert adapter.get_active_champion() == info_v1

    pred_v1 = adapter.predict(snapshot)
    assert pred_v1.model_version == "1"
    assert len(pred_v1.top_drivers) == 3

    # 3. Failed reload (missing alias, I/O error, schema mismatch) keeps v1 active and logs ERROR!
    for failure_mode, exc_type in (
        ("missing_alias", LookupError),
        ("io_error", RuntimeError),
        ("schema_mismatch", ValueError),
    ):
        caplog.clear()
        state["mode"] = failure_mode
        with pytest.raises(exc_type):
            adapter.reload_champion()

        # Previously loaded version "1" remains active and produces exact same score.
        active = adapter.get_active_champion()
        assert active is not None
        assert active.version == "1"
        pred_after_fail = adapter.predict(snapshot)
        assert pred_after_fail.model_version == "1"
        assert pred_after_fail.calibrated_probability == pred_v1.calibrated_probability
        assert pred_after_fail.raw_score == pred_v1.raw_score

        error_records = [
            rec
            for rec in caplog.records
            if rec.levelno == logging.ERROR
            and getattr(rec, "event", rec.getMessage()) == "champion_model_reload_failed"
        ]
        assert len(error_records) == 1
        fields = getattr(error_records[0], "structured_fields", {})
        assert fields["retained_version"] == "1"
        assert fields["error_type"] == exc_type.__name__

    # 4. try_reload_champion returns None on failure while retaining v1.
    state["mode"] = "io_error"
    assert adapter.try_reload_champion() is None
    active_after_try = adapter.get_active_champion()
    assert active_after_try is not None
    assert active_after_try.version == "1"

    # 5. Hot-reload to v2 atomically updates version & predictions.
    state["mode"] = "v2"
    info_v2 = adapter.reload_champion()
    assert info_v2.version == "2"
    pred_v2 = adapter.predict(snapshot)
    assert pred_v2.model_version == "2"
    assert pred_v2.calibrated_probability != pred_v1.calibrated_probability

    # 6. Snapshot registry-version mismatch is rejected loudly.
    bad_snapshot = ContextSnapshot.at_cutoff(
        flight=sample_flight,
        observations=snapshot.observations,
        features=snapshot.features,
        metar_missing=snapshot.metar_missing,
        historical_cancellation_rate=snapshot.historical_cancellation_rate,
        feature_registry_version="v0.0.0-stale",
    )
    with pytest.raises(InvalidSnapshotError, match="Feature registry version mismatch"):
        adapter.predict(bad_snapshot)


@pytest.mark.unit
def test_champion_adapter_concurrent_predict_and_reload_never_mixes_version_and_score(
    tmp_path: Path,
) -> None:
    """Concurrent readers must always pair v1 weights with '1' and v2 weights with '2'."""
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)
    sched_adapter = PolarsScheduleRepositoryAdapter.from_replay_interim_dir(interim_dir)
    snap_adapter = PolarsContextSnapshotAdapter.from_replay_interim_dir(interim_dir)
    flight = sched_adapter.list_scheduled_flights(
        start_utc=brt_wall_to_utc(2026, 4, 9, 0, 0),
        end_utc=brt_wall_to_utc(2026, 4, 10, 0, 0),
    )[0]
    snapshot = snap_adapter.get_snapshot(flight)

    b1 = _build_synthetic_champion_bundle(seed=11, platt_b=-0.2)
    b2 = _build_synthetic_champion_bundle(seed=22, platt_b=+0.6)
    expected_probs = {
        "1": b1.predict_single_flight(snapshot.features).calibrated_probability,
        "2": b2.predict_single_flight(snapshot.features).calibrated_probability,
    }
    assert abs(expected_probs["1"] - expected_probs["2"]) > 1e-4

    toggle = {"v": "1"}
    adapter = MlflowChampionAdapter(
        loader=lambda: _make_loaded_artifact(
            b1 if toggle["v"] == "1" else b2,
            version=toggle["v"],
        ),
        load_on_init=True,
    )

    errors: list[str] = []
    stop_event = threading.Event()

    def reader() -> None:
        while not stop_event.is_set():
            res = adapter.predict(snapshot)
            expected = expected_probs[res.model_version]
            if abs(res.calibrated_probability - expected) > 1e-12:
                errors.append(
                    f"Version/weight skew: version={res.model_version} "
                    f"got={res.calibrated_probability} expected={expected}"
                )

    threads = [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        for i in range(20):
            toggle["v"] = "2" if i % 2 == 0 else "1"
            adapter.reload_champion()
    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=5.0)

    assert errors == []


@pytest.mark.unit
def test_snapshot_adapter_builds_validated_77_feature_snapshot_with_metar_missing_flag(
    tmp_path: Path,
) -> None:
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)

    clean_df = pl.read_parquet(interim_dir / VRA_CLEAN_FILENAME)
    sched_df = pl.read_parquet(interim_dir / VRA_SCHEDULED_FILENAME)
    metar_df = pl.read_parquet(interim_dir / METAR_BR_FILENAME)
    aero_df = pl.read_parquet(interim_dir / AERODROMES_BR_FILENAME)
    hol_df = pl.read_parquet(interim_dir / HOLIDAYS_BR_FILENAME)

    index = build_point_in_time_feature_index(
        history_clean=clean_df,
        history_scheduled=sched_df,
        metar_df=metar_df,
        aerodromes_df=aero_df,
        holidays_df=hol_df,
    )
    adapter = PolarsContextSnapshotAdapter(index, step=FeatureStep.STEP_3_WEATHER_METAR)

    dep = brt_wall_to_utc(2026, 4, 9, 10, 0)
    flight_with_metar = ScheduledFlight(
        "SXA", "5001", "SBGR", "SBGL", dep, dep + timedelta(hours=1)
    )
    flight_no_metar = ScheduledFlight("SXA", "5002", "SBVC", "SBGR", dep, dep + timedelta(hours=1))

    snap_ok = adapter.get_snapshot(flight_with_metar)
    snap_miss = adapter.get_snapshot(flight_no_metar)

    expected_cols = set(FEATURE_REGISTRY_V1.columns_for_step(FeatureStep.STEP_3_WEATHER_METAR))
    assert set(snap_ok.features.keys()) == expected_cols
    assert set(snap_miss.features.keys()) == expected_cols
    assert snap_ok.feature_registry_version == FEATURE_REGISTRY_V1.version
    assert snap_ok.metar_missing is False
    assert snap_miss.metar_missing is True
    assert all(obs.observed_at_utc <= snap_ok.cutoff_utc for obs in snap_ok.observations)
    assert all(obs.observed_at_utc <= snap_miss.cutoff_utc for obs in snap_miss.observations)


@pytest.mark.unit
def test_schedule_calendar_fast_and_batch_paths_are_bit_exact_across_all_1440_minutes(
    tmp_path: Path,
) -> None:
    """Prevent 1-ULP trig/ratio drift from flipping LightGBM splits on discrete 5-min bins."""
    from flight_ml.infrastructure.features.schedule_calendar import (
        build_schedule_calendar_index,
        query_schedule_and_calendar_features,
    )

    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)
    aero_df = pl.read_parquet(interim_dir / AERODROMES_BR_FILENAME)
    hol_df = pl.read_parquet(interim_dir / HOLIDAYS_BR_FILENAME)
    idx = build_schedule_calendar_index(aero_df, hol_df)

    base_dep = brt_wall_to_utc(2026, 4, 9, 0, 0)
    routes = [("SBGR", "SBGL"), ("SBSP", "SBCF"), ("SBFZ", "SBGR"), ("SBVC", "SBGR")]
    rows = []
    for minute in range(1440):
        dep = base_dep + timedelta(minutes=minute)
        orig, dest = routes[minute % len(routes)]
        rows.append(
            {
                "flight_key": f"SXA_{minute:04d}_{orig}_{dest}_{dep.strftime('%Y%m%dT%H%MZ')}",
                "airline_icao": "SXA",
                "origin_icao": orig,
                "dest_icao": dest,
                "dep_sched_utc": dep,
                "arr_sched_utc": dep + timedelta(minutes=90),
                "dur_sched_min": 90.0,
                "equipment_model": "S320",
                "seat_count": 180,
                "codeshare": None,
            }
        )
    flights_df = pl.DataFrame(rows)
    batch_df = query_schedule_and_calendar_features(flights_df, idx, _execution_path="batch")
    fast_df = query_schedule_and_calendar_features(flights_df, idx, _execution_path="fast")

    for col in ("dep_tod_sin", "dep_tod_cos", "route_distance_km", "sched_block_min_per_100km"):
        assert batch_df[col].to_list() == fast_df[col].to_list(), (
            f"Bit-exact ULP drift detected between batch and fast paths in column {col!r}."
        )
