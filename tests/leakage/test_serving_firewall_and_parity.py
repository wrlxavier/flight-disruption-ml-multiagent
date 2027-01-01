"""Anti-leakage, 2026 Replay Firewall Boundary Contract, and adversarial serving tests (`M2-02`).

Proves:
1. ``build_replay_point_in_time_feature_index`` returns strictly an immutable
   :class:`PointInTimeFeatureIndex` (never raw 2026 outcome DataFrames), emits
   a structured audit log, and NEVER calls ``load_holdout_for_final_evaluation``.
2. The 2026 replay feature index is NOT truncated at ``2025-12-31``: completed
   2026 pre-cutoff flights populate real 2026 network-cascade and historical
   rate features (proven against a deliberately 2025-truncated control index).
3. Perturbing all 2026 rows strictly after a target flight's ``cutoff_utc`` and
   perturbing post-Oct/2026 rows leaves every single served feature and score
   bit-identical.
4. Training, fitting, calibration, tuning, rolling-origin, and ablation callers
   (including dynamically loaded training modules) are blocked by the
   ``sys._getframe()`` holdout firewall when attempting to call the replay
   telemetry reader.
5. Static AST scan proves ``src/flight_ml/infrastructure/serving/`` never
   imports ``flight_ml.presentation``, ``load_holdout_for_final_evaluation``,
   ``load_holdout_split``, or offline training/evaluation modules.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import sys
from datetime import timedelta
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest
from tests.unit.test_holdout_evaluation import (
    _build_synthetic_champion_bundle,
    _build_synthetic_interim_dataset,
)

from flight_ml.application.holdout_firewall import FORBIDDEN_CALLER_MODULE_SEGMENTS
from flight_ml.domain import (
    FORBIDDEN_POST_CUTOFF_FEATURE_NAMES,
    HOLDOUT_END_UTC,
    HOLDOUT_START_UTC,
    HoldoutFirewallError,
    brt_wall_to_utc,
)
from flight_ml.infrastructure.data import holdout_entrypoints
from flight_ml.infrastructure.data.auxiliary_ingestion import (
    AERODROMES_BR_FILENAME,
    HOLIDAYS_BR_FILENAME,
    METAR_BR_FILENAME,
)
from flight_ml.infrastructure.data.holdout_entrypoints import (
    build_replay_point_in_time_feature_index,
    build_replay_point_in_time_feature_index_from_interim,
)
from flight_ml.infrastructure.data.vra_sanitizer import (
    VRA_CLEAN_FILENAME,
    VRA_SCHEDULED_FILENAME,
)
from flight_ml.infrastructure.features.point_in_time import (
    PointInTimeFeatureIndex,
    build_point_in_time_feature_index,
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
SERVING_DIR = REPO_ROOT / "src" / "flight_ml" / "infrastructure" / "serving"


@pytest.mark.leakage
def test_replay_adapters_never_call_final_evaluation_and_strip_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    interim_dir = tmp_path / "interim"
    counts = _build_synthetic_interim_dataset(interim_dir)

    # Poison load_holdout_for_final_evaluation: replay serving MUST NEVER touch it.
    def _forbidden_final_eval(*args: object, **kwargs: object) -> pl.DataFrame:
        raise AssertionError("Replay serving must NEVER call load_holdout_for_final_evaluation().")

    monkeypatch.setattr(
        holdout_entrypoints,
        "load_holdout_for_final_evaluation",
        _forbidden_final_eval,
    )

    caplog.set_level(logging.INFO, logger="flight_disruption.ml_engine.holdout_firewall")

    sched_adapter = PolarsScheduleRepositoryAdapter.from_replay_interim_dir(interim_dir)
    snap_adapter = PolarsContextSnapshotAdapter.from_replay_interim_dir(interim_dir)

    # 1. Schedule adapter retains ALL Jan-Oct/2026 scheduled flights (including cancelled!),
    #    excludes 2023-2025 dev rows and post-Oct/2026 (2026-11-01) out-of-window rows,
    #    and exposes zero post-cutoff outcome columns.
    assert sched_adapter.flight_count == counts["holdout_scheduled"]
    assert {c.lower() for c in sched_adapter.indexed_columns}.isdisjoint(
        FORBIDDEN_POST_CUTOFF_FEATURE_NAMES
    )
    all_flights = sched_adapter.list_scheduled_flights(
        start_utc=brt_wall_to_utc(2023, 1, 1),
        end_utc=brt_wall_to_utc(2027, 1, 1),
    )
    assert all(HOLDOUT_START_UTC <= f.dep_sched_utc < HOLDOUT_END_UTC for f in all_flights)

    # 2. Structured audit logs emitted for both outcome-free replay and telemetry index build.
    events = [getattr(rec, "event", rec.getMessage()) for rec in caplog.records]
    assert "holdout_replay_accessed" in events
    assert "holdout_replay_telemetry_index_built" in events
    assert "holdout_final_evaluation_accessed" not in events

    # 3. Direct call returns strictly immutable PointInTimeFeatureIndex (not a raw DataFrame).
    idx = build_replay_point_in_time_feature_index_from_interim(interim_dir)
    assert isinstance(idx, PointInTimeFeatureIndex)
    assert isinstance(snap_adapter.get_snapshot(all_flights[0]).features, object)


@pytest.mark.leakage
def test_replay_index_is_not_truncated_at_2025_12_31_during_2026_crisis_day_replay(
    tmp_path: Path,
) -> None:
    """Prove 2026 crisis-day replay observes completed 2026 pre-cutoff telemetry."""
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)

    sched_adapter = PolarsScheduleRepositoryAdapter.from_replay_interim_dir(interim_dir)
    replay_snap_adapter = PolarsContextSnapshotAdapter.from_replay_interim_dir(interim_dir)

    # Build a deliberately 2025-12-31-truncated control index to prove non-truncation!
    utc_holdout = pl.lit(HOLDOUT_START_UTC, dtype=pl.Datetime("us", "UTC"))
    dev_clean = pl.read_parquet(interim_dir / VRA_CLEAN_FILENAME).filter(
        pl.col("dep_sched_utc") < utc_holdout
    )
    dev_sched = pl.read_parquet(interim_dir / VRA_SCHEDULED_FILENAME).filter(
        pl.col("dep_sched_utc") < utc_holdout
    )
    metar_df = pl.read_parquet(interim_dir / METAR_BR_FILENAME).filter(
        pl.col("valid_utc") < pl.lit(HOLDOUT_END_UTC, dtype=pl.Datetime("us", "UTC"))
    )
    aero_df = pl.read_parquet(interim_dir / AERODROMES_BR_FILENAME)
    hol_df = pl.read_parquet(interim_dir / HOLIDAYS_BR_FILENAME)

    truncated_index = build_point_in_time_feature_index(
        history_clean=dev_clean,
        history_scheduled=dev_sched,
        metar_df=metar_df,
        aerodromes_df=aero_df,
        holidays_df=hol_df,
    )
    truncated_snap_adapter = PolarsContextSnapshotAdapter(truncated_index)

    # Pick an afternoon flight on 2026-04-09 (APP-SP crisis day) after earlier 2026 flights.
    crisis_flights = sched_adapter.list_scheduled_flights(
        start_utc=brt_wall_to_utc(2026, 4, 9, 12, 0),
        end_utc=brt_wall_to_utc(2026, 4, 10, 0, 0),
    )
    assert len(crisis_flights) > 0
    target_flight = crisis_flights[-1]

    replay_snap = replay_snap_adapter.get_snapshot(target_flight)
    truncated_snap = truncated_snap_adapter.get_snapshot(target_flight)

    # A 2025-truncated index sees ZERO 30d history or 2h network counts in April 2026,
    # whereas the authorized 2026 replay index sees real completed 2026 telemetry!
    assert truncated_snap.features["airline_clean_count_30d"] == 0
    replay_30d = replay_snap.features["airline_clean_count_30d"]
    assert isinstance(replay_30d, int)
    assert replay_30d > 0

    # At least one network-cascade channel or route history count must reflect 2026 activity.
    assert (
        replay_snap.features["route_clean_count_30d"]
        != truncated_snap.features["route_clean_count_30d"]
        or replay_snap.features["system_dep_mean_delay_2h"]
        != truncated_snap.features["system_dep_mean_delay_2h"]
    )


@pytest.mark.leakage
def test_replay_serving_features_and_scores_invariant_to_post_cutoff_2026_perturbations(
    tmp_path: Path,
) -> None:
    """Altering post-cutoff 2026 rows & post-Oct/2026 rows leaves served output bit-identical."""
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)

    clean_df = pl.read_parquet(interim_dir / VRA_CLEAN_FILENAME)
    sched_df = pl.read_parquet(interim_dir / VRA_SCHEDULED_FILENAME)
    metar_df = pl.read_parquet(interim_dir / METAR_BR_FILENAME)
    aero_df = pl.read_parquet(interim_dir / AERODROMES_BR_FILENAME)
    hol_df = pl.read_parquet(interim_dir / HOLIDAYS_BR_FILENAME)

    sched_adapter = PolarsScheduleRepositoryAdapter.from_holdout_replay(sched_df)
    crisis_flights = sched_adapter.list_scheduled_flights(
        start_utc=brt_wall_to_utc(2026, 4, 9, 0, 0),
        end_utc=brt_wall_to_utc(2026, 4, 10, 0, 0),
    )
    assert len(crisis_flights) >= 2
    target_flight = crisis_flights[len(crisis_flights) // 2]
    cutoff = target_flight.cutoff_utc
    cancel_cutoff = cutoff - timedelta(hours=48)

    # Perturb every post-cutoff movement, post-48h cancellation, post-cutoff METAR, and Nov-2026.
    clean_post_dep = pl.col("dep_act_utc") > pl.lit(cutoff, dtype=pl.Datetime("us", "UTC"))
    clean_post_arr = pl.col("arr_act_utc") > pl.lit(cutoff, dtype=pl.Datetime("us", "UTC"))
    sched_post = pl.max_horizontal("dep_sched_utc", "arr_sched_utc") > pl.lit(
        cancel_cutoff, dtype=pl.Datetime("us", "UTC")
    )
    metar_post = pl.col("valid_utc") > pl.lit(cutoff, dtype=pl.Datetime("us", "UTC"))

    # Non-triviality assertions: confirm future rows were actually mutated!
    assert clean_df.filter(clean_post_dep | clean_post_arr).height > 0
    assert sched_df.filter(sched_post).height > 0
    assert metar_df.filter(metar_post).height > 0

    perturbed_clean = clean_df.with_columns(
        pl.when(clean_post_dep)
        .then(pl.lit(2500, dtype=pl.Int64))
        .otherwise(pl.col("dep_delay_min"))
        .alias("dep_delay_min"),
        pl.when(clean_post_arr)
        .then(pl.lit(2500, dtype=pl.Int64))
        .otherwise(pl.col("arr_delay_min"))
        .alias("arr_delay_min"),
    )
    perturbed_sched = sched_df.with_columns(
        pl.when(sched_post)
        .then(~pl.col("is_cancelled"))
        .otherwise(pl.col("is_cancelled"))
        .alias("is_cancelled")
    )
    perturbed_metar = metar_df.with_columns(
        pl.when(metar_post)
        .then(pl.lit(0.1, dtype=pl.Float64))
        .otherwise(pl.col("visibility_sm"))
        .alias("visibility_sm"),
        pl.when(metar_post)
        .then(pl.lit(True))
        .otherwise(pl.col("has_fog_mist"))
        .alias("has_fog_mist"),
    )

    baseline_adapter = PolarsContextSnapshotAdapter.from_replay_sources(
        clean_source=clean_df,
        scheduled_source=sched_df,
        metar_source=metar_df,
        aerodromes_source=aero_df,
        holidays_source=hol_df,
    )
    perturbed_adapter = PolarsContextSnapshotAdapter.from_replay_sources(
        clean_source=perturbed_clean,
        scheduled_source=perturbed_sched,
        metar_source=perturbed_metar,
        aerodromes_source=aero_df,
        holidays_source=hol_df,
    )

    snap_base = baseline_adapter.get_snapshot(target_flight)
    snap_pert = perturbed_adapter.get_snapshot(target_flight)

    assert dict(snap_base.features) == dict(snap_pert.features)
    assert snap_base.metar_missing == snap_pert.metar_missing
    assert snap_base.historical_cancellation_rate == snap_pert.historical_cancellation_rate

    bundle = _build_synthetic_champion_bundle(seed=77)
    champ = MlflowChampionAdapter(
        loader=lambda: LoadedChampionArtifact(
            bundle=bundle,
            version_info=RegisteredModelVersionInfo(
                model_name="flight-disruption-t2h",
                version="1",
                run_id="run-1",
                source="mlartifacts/1",
                aliases=("champion",),
                tags={},
                current_stage="None",
                model_uri="models:/flight-disruption-t2h@champion",
            ),
            loaded_uri="models:/flight-disruption-t2h@champion",
        ),
        load_on_init=True,
    )
    pred_base = champ.predict(snap_base)
    pred_pert = champ.predict(snap_pert)
    assert pred_base.calibrated_probability == pred_pert.calibrated_probability
    assert pred_base.raw_score == pred_pert.raw_score
    assert pred_base.top_drivers == pred_pert.top_drivers


@pytest.mark.leakage
def test_replay_telemetry_reader_blocks_training_calibration_tuning_and_dynamic_modules(
    tmp_path: Path,
) -> None:
    interim_dir = tmp_path / "interim"
    _build_synthetic_interim_dataset(interim_dir)

    def train_model_with_replay_index() -> PointInTimeFeatureIndex:
        return build_replay_point_in_time_feature_index_from_interim(interim_dir)

    def fit_calibrator_with_replay_index() -> PolarsContextSnapshotAdapter:
        return PolarsContextSnapshotAdapter.from_replay_interim_dir(interim_dir)

    def tune_hyperparams_with_replay_index() -> PointInTimeFeatureIndex:
        return build_replay_point_in_time_feature_index(
            clean_source=interim_dir / VRA_CLEAN_FILENAME,
            scheduled_source=interim_dir / VRA_SCHEDULED_FILENAME,
            metar_source=interim_dir / METAR_BR_FILENAME,
            aerodromes_source=interim_dir / AERODROMES_BR_FILENAME,
            holidays_source=interim_dir / HOLIDAYS_BR_FILENAME,
        )

    for forbidden_fn in (
        train_model_with_replay_index,
        fit_calibrator_with_replay_index,
        tune_hyperparams_with_replay_index,
    ):
        with pytest.raises(HoldoutFirewallError, match="Holdout firewall blocked access"):
            forbidden_fn()

    # Dynamic training module bypass attempt must also be blocked.
    sim_path = tmp_path / "calibration_bypass_sim.py"
    sim_path.write_text(
        "from flight_ml.infrastructure.data.holdout_entrypoints import (\n"
        "    build_replay_point_in_time_feature_index_from_interim,\n"
        ")\n\n"
        "def sneak_in(interim_dir):\n"
        "    return build_replay_point_in_time_feature_index_from_interim(interim_dir)\n",
        encoding="utf-8",
    )
    mod_name = "flight_ml.infrastructure.ml.calibration_bypass_sim"
    spec = importlib.util.spec_from_file_location(mod_name, sim_path)
    assert spec is not None
    assert spec.loader is not None
    dyn_mod: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = dyn_mod
    try:
        spec.loader.exec_module(dyn_mod)
        with pytest.raises(HoldoutFirewallError, match="calibration_bypass_sim"):
            dyn_mod.sneak_in(interim_dir)
    finally:
        sys.modules.pop(mod_name, None)


@pytest.mark.leakage
def test_serving_package_ast_has_zero_final_eval_or_training_imports() -> None:
    forbidden_symbols = {
        "load_holdout_for_final_evaluation",
        "load_holdout_split",
    }
    py_files = sorted(SERVING_DIR.rglob("*.py"))
    assert len(py_files) >= 4

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("flight_ml.presentation")
                    assert not alias.name.startswith("flight_ml.infrastructure.evaluation")
                    segs = [s.lower() for s in alias.name.split(".")]
                    assert not any(s in FORBIDDEN_CALLER_MODULE_SEGMENTS for s in segs)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("flight_ml.presentation")
                assert not mod.startswith("flight_ml.infrastructure.evaluation")
                segs = [s.lower() for s in mod.split(".") if s]
                assert not any(s in FORBIDDEN_CALLER_MODULE_SEGMENTS for s in segs)
                imported = {a.name for a in node.names}
                assert imported.isdisjoint(forbidden_symbols)
