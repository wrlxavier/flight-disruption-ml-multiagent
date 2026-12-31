"""Unit tests for native LightGBM C++ TreeSHAP drivers and 1-thread benchmark (`M1-11`).

All tests run 100% offline with zero ``data/processed/`` or 2026 holdout access
and verify:
1. Exact TreeSHAP additivity: ``base_value + sum(contributions) == raw_score``.
2. Top-3 ``FeatureDriver`` contract: feature name, original domain value
   (never internal category codes or ``NaN``), direction, contribution, and
   human-readable label from ``FEATURE_REGISTRY_V1``.
3. Deterministic tie-breaking and ``-0.0`` normalization.
4. Explicit uncalibrated log-odds and association-not-causation metadata.
5. Zero external ``shap`` library loaded in the serving path.
6. ``CategoricalVocabEncoder.transform_row`` bit-identical parity with batch ``transform``.
7. Fail-closed error handling and synthetic 1-thread benchmark execution.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from flight_ml.domain import (
    FEATURE_REGISTRY_V1,
    ContextSnapshot,
    DecisionThreshold,
    DriverDirection,
    ScheduledFlight,
    TacticalPrediction,
    TripCriticality,
)
from flight_ml.infrastructure.evaluation.calibration import (
    CalibratorMethod,
    ScoreCalibrator,
)
from flight_ml.infrastructure.evaluation.rolling_origin import CategoricalVocabEncoder
from flight_ml.infrastructure.evaluation.treeshap_benchmark import (
    run_treeshap_benchmark_on_booster,
    summarize_latencies_ms,
)
from flight_ml.infrastructure.ml import (
    TREESHAP_CONTRIBUTION_SCALE,
    TreeShapExplainer,
    extract_top_drivers,
    verify_treeshap_additivity,
)

_SYNTHETIC_FEATURES: tuple[str, ...] = (
    "airline_icao",
    "origin_icao",
    "dest_icao",
    "equipment_model",
    "dur_sched_min",
    "dep_hour_brt",
    "orig_dep_mean_delay_2h",
    "origin_visibility_sm",
    "origin_ceiling_ft",
    "origin_has_fog_mist",
)
_SYNTHETIC_CATEGORICALS: tuple[str, ...] = (
    "airline_icao",
    "origin_icao",
    "dest_icao",
    "equipment_model",
)


def _build_synthetic_booster_and_data(
    *,
    n_train: int = 320,
    seed: int = 20261230,
) -> tuple[lgb.Booster, CategoricalVocabEncoder, pl.DataFrame, np.ndarray[Any, np.dtype[np.int8]]]:
    rng = np.random.default_rng(seed)
    airlines = np.array(["AZU", "GLO", "TAM"])
    origins = np.array(["SBSP", "SBGR", "SBRJ", "SBCF"])
    dests = np.array(["SBBR", "SBKP", "SBSV", "SBPA"])
    equips = np.array(["A320", "B738", "E195"])

    airline_col = rng.choice(airlines, size=n_train)
    origin_col = rng.choice(origins, size=n_train)
    dest_col = rng.choice(dests, size=n_train)
    equip_col = rng.choice(equips, size=n_train)
    dur = rng.uniform(45.0, 210.0, size=n_train)
    dep_hour = rng.integers(5, 23, size=n_train).astype(np.int8)
    orig_delay = rng.normal(8.0, 18.0, size=n_train)
    vis = rng.uniform(0.1, 10.0, size=n_train)
    ceiling: list[float | None] = [
        None if i % 7 == 0 else float(rng.uniform(100.0, 6000.0)) for i in range(n_train)
    ]
    fog = (vis < 2.0).astype(np.int8)

    logits = (
        -2.0
        + 0.06 * orig_delay
        + 1.6 * fog
        - 0.15 * vis
        + 0.9 * (origin_col == "SBSP").astype(np.float64)
        - 0.5 * (airline_col == "AZU").astype(np.float64)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0.0, 1.0, size=n_train) < probs).astype(np.int8)

    df = pl.DataFrame(
        {
            "airline_icao": airline_col.tolist(),
            "origin_icao": origin_col.tolist(),
            "dest_icao": dest_col.tolist(),
            "equipment_model": equip_col.tolist(),
            "dur_sched_min": dur.tolist(),
            "dep_hour_brt": dep_hour.tolist(),
            "orig_dep_mean_delay_2h": orig_delay.tolist(),
            "origin_visibility_sm": vis.tolist(),
            "origin_ceiling_ft": ceiling,
            "origin_has_fog_mist": fog.tolist(),
        }
    )

    encoder = CategoricalVocabEncoder.fit(
        df,
        feature_columns=_SYNTHETIC_FEATURES,
        categorical_columns=_SYNTHETIC_CATEGORICALS,
    )
    x_train = encoder.transform(df)
    dataset = lgb.Dataset(
        x_train,
        label=y.astype(np.int32),
        feature_name=list(_SYNTHETIC_FEATURES),
        categorical_feature=list(_SYNTHETIC_CATEGORICALS),
        free_raw_data=True,
    )
    booster = lgb.train(
        {
            "objective": "binary",
            "boosting": "gbdt",
            "learning_rate": 0.08,
            "num_leaves": 15,
            "min_data_in_leaf": 10,
            "device_type": "cpu",
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": 1,
            "seed": seed,
            "verbose": -1,
        },
        dataset,
        num_boost_round=25,
    )
    return booster, encoder, df, y


@pytest.mark.unit
def test_treeshap_additivity_single_row_and_batch_with_missing_and_unseen_categories() -> None:
    booster, encoder, train_df, _ = _build_synthetic_booster_and_data()
    explainer = TreeShapExplainer(
        booster,
        feature_columns=_SYNTHETIC_FEATURES,
        registry=FEATURE_REGISTRY_V1,
        num_threads=1,
        top_k=3,
    )

    # Construct evaluation rows containing nulls, missing ceiling, and unseen category tokens.
    eval_rows: list[dict[str, Any]] = [
        train_df.row(0, named=True),
        {
            "airline_icao": "UNSEEN_AIR",
            "origin_icao": "SBSP",
            "dest_icao": "SBBR",
            "equipment_model": None,
            "dur_sched_min": 95.0,
            "dep_hour_brt": 18,
            "orig_dep_mean_delay_2h": 42.5,
            "origin_visibility_sm": 0.25,
            "origin_ceiling_ft": None,
            "origin_has_fog_mist": 1,
        },
        {
            "airline_icao": "AZU",
            "origin_icao": "SBGR",
            "dest_icao": "UNSEEN_DEST",
            "equipment_model": "A320",
            "dur_sched_min": 60.0,
            "dep_hour_brt": 7,
            "orig_dep_mean_delay_2h": None,
            "origin_visibility_sm": None,
            "origin_ceiling_ft": 4500.0,
            "origin_has_fog_mist": 0,
        },
    ]
    x_eval = np.vstack([encoder.transform_row(r) for r in eval_rows])

    # Direct additivity verification via both standalone helper and explainer method.
    standalone_report = verify_treeshap_additivity(booster, x_eval, atol=1e-9, num_threads=1)
    method_report = explainer.verify_additivity(x_eval, atol=1e-9, num_threads=1)
    assert standalone_report.passed is True
    assert method_report.passed is True
    assert standalone_report.row_count == 3
    assert standalone_report.feature_count == len(_SYNTHETIC_FEATURES)
    assert standalone_report.max_abs_error < 1e-9

    raw_scores = explainer.predict_raw_score(x_eval, num_threads=1)
    batch_explanations = explainer.explain_batch(x_eval, raw_rows=eval_rows, num_threads=1)
    assert len(batch_explanations) == len(eval_rows)

    for idx, (row, batch_exp) in enumerate(zip(eval_rows, batch_explanations, strict=True)):
        single_exp = explainer.explain_row(x_eval[idx], raw_values=row, num_threads=1)
        assert math.isclose(
            single_exp.base_value + single_exp.contributions_sum,
            float(raw_scores[idx]),
            abs_tol=1e-9,
        )
        assert math.isclose(single_exp.raw_score, float(raw_scores[idx]), abs_tol=1e-9)
        assert single_exp == batch_exp


@pytest.mark.unit
def test_top3_drivers_preserve_domain_values_labels_and_integrate_with_tactical_prediction() -> (
    None
):
    booster, encoder, _, _ = _build_synthetic_booster_and_data()
    explainer = TreeShapExplainer(
        booster,
        feature_columns=_SYNTHETIC_FEATURES,
        registry=FEATURE_REGISTRY_V1,
        num_threads=1,
        top_k=3,
    )

    raw_row: dict[str, Any] = {
        "airline_icao": "GLO",
        "origin_icao": "SBSP",
        "dest_icao": "SBBR",
        "equipment_model": "B738",
        "dur_sched_min": 100.0,
        "dep_hour_brt": 19,
        "orig_dep_mean_delay_2h": 55.0,
        "origin_visibility_sm": 0.15,
        "origin_ceiling_ft": None,
        "origin_has_fog_mist": 1,
    }
    x_row = encoder.transform_row(raw_row)
    explanation = explainer.explain_row(x_row, raw_values=raw_row, num_threads=1)

    assert len(explanation.top_drivers) == 3
    assert explanation.scale == TREESHAP_CONTRIBUTION_SCALE
    assert "uncalibrated log-odds" in explanation.disclaimer.lower()
    assert "not the calibrated probability" in explanation.disclaimer.lower()
    assert "associations" in explanation.disclaimer.lower()
    assert "not causal" in explanation.disclaimer.lower()

    # Magnitudes must be sorted descending and domain values must never be codebook indices/NaN.
    abs_contribs = [abs(d.contribution) for d in explanation.top_drivers]
    assert abs_contribs == sorted(abs_contribs, reverse=True)

    for driver in explanation.top_drivers:
        assert driver.feature_name in _SYNTHETIC_FEATURES
        assert driver.label == FEATURE_REGISTRY_V1.treeshap_label(driver.feature_name)
        assert driver.feature_value == raw_row[driver.feature_name]
        if driver.feature_name in _SYNTHETIC_CATEGORICALS:
            assert isinstance(driver.feature_value, str)
        if driver.contribution > 0.0:
            assert driver.direction is DriverDirection.INCREASES_RISK
        elif driver.contribution < 0.0:
            assert driver.direction is DriverDirection.DECREASES_RISK
        else:
            assert driver.direction is DriverDirection.NEUTRAL

    # Verify seamless integration with domain TacticalPrediction entity.
    flight = ScheduledFlight(
        airline_icao="GLO",
        flight_number="1234",
        origin_icao="SBSP",
        dest_icao="SBBR",
        dep_sched_utc=datetime(2025, 6, 25, 22, 0, tzinfo=UTC),
        arr_sched_utc=datetime(2025, 6, 25, 23, 40, tzinfo=UTC),
    )
    snapshot = ContextSnapshot.at_cutoff(
        flight=flight,
        observations=(),
        features=raw_row,
        metar_missing=False,
    )
    calibrator = ScoreCalibrator.identity()
    cal_prob = float(calibrator.predict_proba(np.array([explanation.raw_score]))[0])
    threshold = DecisionThreshold.from_costs(
        criticality=TripCriticality.NON_POSTPONABLE_COMMITMENT,
        cost_fp=1.0,
        cost_fn=9.0,
    )
    prediction = TacticalPrediction.from_snapshot(
        snapshot=snapshot,
        calibrated_probability=cal_prob,
        decision_threshold=threshold,
        model_version="v1",
        top_drivers=explanation.top_drivers,
        raw_score=explanation.raw_score,
    )
    assert len(prediction.top_drivers) == 3
    assert prediction.raw_score == explanation.raw_score

    # JSON serialization must succeed cleanly.
    serialized = json.dumps(explanation.to_dict())
    assert '"scale": "uncalibrated_log_odds"' in serialized


@pytest.mark.unit
def test_extract_top_drivers_deterministic_tie_breaking_and_negative_zero() -> None:
    feature_columns = ("f_b", "f_a", "f_neg", "f_zero", "f_small")
    labels = ("Label B", "Label A", "Label Neg", "Label Zero", "Label Small")
    contributions = np.array([0.5, 0.5, -0.5, -0.0, 0.1], dtype=np.float64)
    raw_values = {
        "f_b": np.int64(10),
        "f_a": np.float64(float("nan")),
        "f_neg": "SBSP",
        "f_zero": np.bool_(True),
        "f_small": 3.14,
    }

    drivers = extract_top_drivers(
        contributions,
        feature_columns=feature_columns,
        labels=labels,
        raw_values=raw_values,
        top_k=4,
    )
    # Equal abs(0.5) tie-break: positive before negative, then lexical -> f_a, f_b, f_neg.
    assert [d.feature_name for d in drivers] == ["f_a", "f_b", "f_neg", "f_small"]
    assert drivers[0].feature_value is None  # NaN -> None
    assert drivers[1].feature_value == 10
    assert type(drivers[1].feature_value) is int
    assert drivers[2].feature_value == "SBSP"
    assert drivers[2].direction is DriverDirection.DECREASES_RISK

    all_five = extract_top_drivers(
        contributions,
        feature_columns=feature_columns,
        labels=labels,
        raw_values=raw_values,
        top_k=5,
    )
    zero_driver = all_five[4]
    assert zero_driver.feature_name == "f_zero"
    assert zero_driver.contribution == 0.0
    assert math.copysign(1.0, zero_driver.contribution) == 1.0  # -0.0 normalized to +0.0
    assert zero_driver.direction is DriverDirection.NEUTRAL
    assert zero_driver.feature_value is True


@pytest.mark.unit
def test_categorical_vocab_encoder_transform_row_matches_batch_transform() -> None:
    _, encoder, df, _ = _build_synthetic_booster_and_data(n_train=40)
    extra = pl.DataFrame(
        {
            "airline_icao": ["UNSEEN", None],
            "origin_icao": ["SBSP", "SBGR"],
            "dest_icao": ["SBBR", "UNSEEN"],
            "equipment_model": [None, "A320"],
            "dur_sched_min": [90.0, None],
            "dep_hour_brt": [12, 20],
            "orig_dep_mean_delay_2h": [None, 15.5],
            "origin_visibility_sm": [10.0, 0.5],
            "origin_ceiling_ft": [None, 300.0],
            "origin_has_fog_mist": [0, 1],
        },
        schema=df.schema,
    )
    combined = pl.concat([df.head(5), extra], how="vertical")
    batch_matrix = encoder.transform(combined)

    for idx in range(combined.height):
        row_dict = combined.row(idx, named=True)
        row_matrix = encoder.transform_row(row_dict)
        assert row_matrix.shape == (1, len(_SYNTHETIC_FEATURES))
        np.testing.assert_allclose(row_matrix[0], batch_matrix[idx], equal_nan=True)

    incomplete = dict(combined.row(0, named=True))
    del incomplete["origin_icao"]
    with pytest.raises(KeyError, match="origin_icao"):
        encoder.transform_row(incomplete)


@pytest.mark.unit
def test_treeshap_explainer_fail_closed_validation() -> None:
    booster, encoder, df, _ = _build_synthetic_booster_and_data(n_train=80)
    explainer = TreeShapExplainer(
        booster,
        feature_columns=_SYNTHETIC_FEATURES,
        registry=FEATURE_REGISTRY_V1,
    )
    row = encoder.transform_row(df.row(0, named=True))

    with pytest.raises(TypeError, match=r"lightgbm\.Booster"):
        TreeShapExplainer("not_a_booster", feature_columns=_SYNTHETIC_FEATURES)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=r"booster\.num_feature"):
        TreeShapExplainer(booster, feature_columns=_SYNTHETIC_FEATURES[:-1])

    with pytest.raises(ValueError, match="duplicate"):
        TreeShapExplainer(
            booster,
            feature_columns=(_SYNTHETIC_FEATURES[0],) * len(_SYNTHETIC_FEATURES),
        )

    with pytest.raises(KeyError):
        TreeShapExplainer(
            booster,
            feature_columns=("unknown_feature", *_SYNTHETIC_FEATURES[1:]),
        )

    with pytest.raises(ValueError, match="top_k"):
        TreeShapExplainer(booster, feature_columns=_SYNTHETIC_FEATURES, top_k=0)

    with pytest.raises(ValueError, match="top_k"):
        TreeShapExplainer(
            booster,
            feature_columns=_SYNTHETIC_FEATURES,
            top_k=len(_SYNTHETIC_FEATURES) + 1,
        )

    with pytest.raises(ValueError, match="num_threads"):
        TreeShapExplainer(booster, feature_columns=_SYNTHETIC_FEATURES, num_threads=0)

    with pytest.raises(ValueError, match="num_threads"):
        TreeShapExplainer(booster, feature_columns=_SYNTHETIC_FEATURES, num_threads=True)

    with pytest.raises(ValueError, match="single row"):
        explainer.explain_row(np.vstack([row, row]))

    with pytest.raises(ValueError, match="column count"):
        explainer.predict_contributions(np.zeros((1, 2), dtype=np.float64))

    with pytest.raises(ValueError, match="at least one row"):
        explainer.predict_contributions(np.zeros((0, len(_SYNTHETIC_FEATURES)), dtype=np.float64))

    bad_raw = dict(df.row(0, named=True))
    bad_raw["dur_sched_min"] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        explainer.explain_row(row, raw_values=bad_raw, top_k=len(_SYNTHETIC_FEATURES))


@pytest.mark.unit
def test_treeshap_benchmark_runner_and_latency_summary_on_synthetic_booster() -> None:
    booster, encoder, df, y = _build_synthetic_booster_and_data(n_train=240)
    x_all = encoder.transform(df)
    raw_scores = np.asarray(booster.predict(x_all, raw_score=True, num_threads=1), dtype=np.float64)
    calibrator = ScoreCalibrator.fit_from_raw_scores(
        raw_scores,
        y,
        method=CalibratorMethod.PLATT,
    )

    sample_rows = df.head(20).to_dicts()
    report = run_treeshap_benchmark_on_booster(
        booster=booster,
        encoder=encoder,
        calibrator=calibrator,
        raw_rows=sample_rows,
        model_config_id="synthetic_unit_test",
        num_leaves=15,
        train_rows=df.height,
        calibration_rows=df.height,
        validation_pool_rows=df.height,
        warmup_runs=5,
        num_threads=1,
        top_k=3,
    )

    assert report.holdout_rows_accessed == 0
    assert report.num_threads == 1
    assert report.additivity.passed is True
    assert report.additivity.row_count == 20
    assert report.booster_without_contrib.sample_count == 20
    assert report.booster_with_contrib.sample_count == 20
    assert report.serving_without_contrib.sample_count == 20
    assert report.serving_with_contrib.sample_count == 20
    assert report.slo_passed is True

    payload = report.to_dict()
    assert payload["interpretability_semantics"]["uses_external_shap_library"] is False
    assert payload["interpretability_semantics"]["scale"] == "uncalibrated_log_odds"
    assert payload["hardware"]["cpu_model"]
    assert payload["hardware"]["lightgbm_version"]
    json.dumps(payload)

    rendered = report.format_text()
    assert "booster_without_contrib" in rendered
    assert "booster_with_contrib" in rendered
    assert "Hardware:" in rendered
    assert "Additivity check" in rendered

    summary = summarize_latencies_ms(
        [1.0, 2.0, 3.0, 4.0], mode="demo", warmup_count=1, num_threads=1
    )
    assert summary.passes_slo is True
    assert summary.p50_ms == pytest.approx(2.5)


@pytest.mark.unit
def test_no_external_shap_library_loaded_in_serving_path() -> None:
    booster, encoder, df, _ = _build_synthetic_booster_and_data(n_train=60)
    explainer = TreeShapExplainer(
        booster,
        feature_columns=_SYNTHETIC_FEATURES,
        registry=FEATURE_REGISTRY_V1,
    )
    row = df.row(0, named=True)
    _ = explainer.explain_row(encoder.transform_row(row), raw_values=row)
    assert "shap" not in sys.modules
