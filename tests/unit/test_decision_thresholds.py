"""Unit tests for M1-13 versioned criticality threshold config, monotonicity & metrics."""

from __future__ import annotations

import copy
import itertools
import json
import math
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from flight_ml.domain import (
    CRITICALITY_ORDER,
    DEFAULT_THRESHOLD_COST_UNIT,
    MIN_SENSITIVITY_RATIOS_PER_LEVEL,
    THRESHOLD_POLICY_SCHEMA_VERSION,
    CostParameters,
    InvalidCostError,
    InvalidThresholdPolicyError,
    TripCriticality,
    VersionedThresholdPolicy,
    brt_wall_to_utc,
    compute_optimal_threshold,
)
from flight_ml.infrastructure.evaluation.threshold_tuning import (
    evaluate_threshold_operating_point,
    evaluate_threshold_policy_on_2025_oof,
)
from flight_ml.infrastructure.ml.threshold_policy import (
    DEFAULT_DECISION_THRESHOLDS_REL_PATH,
    load_versioned_threshold_policy,
    save_versioned_threshold_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMITTED_POLICY_PATH = REPO_ROOT / DEFAULT_DECISION_THRESHOLDS_REL_PATH


@pytest.mark.unit
def test_committed_decision_thresholds_config_is_valid_and_strictly_monotonic() -> None:
    """Assert the committed M1-13 config loads cleanly and higher criticality lowers t*."""
    policy = load_versioned_threshold_policy(COMMITTED_POLICY_PATH)

    assert policy.schema_version == THRESHOLD_POLICY_SCHEMA_VERSION
    assert policy.policy_version == "v1.0.0"
    assert policy.cost_unit == DEFAULT_THRESHOLD_COST_UNIT
    assert policy.target_column == "y_sev60"
    assert policy.calibrator_method == "platt"
    assert policy.policy_rationale.strip()

    # Core DoD assertion: higher criticality yields a strictly lower t*.
    thresholds = [policy.for_criticality(level).threshold for level in CRITICALITY_ORDER]
    ratios = [policy.level_config(level).fn_to_fp_ratio for level in CRITICALITY_ORDER]
    for lower_t, higher_t in itertools.pairwise(thresholds):
        assert higher_t < lower_t
    for lower_r, higher_r in itertools.pairwise(ratios):
        assert higher_r > lower_r

    assert math.isclose(policy.for_criticality(TripCriticality.ROUTINE).threshold, 0.20)
    assert math.isclose(policy.for_criticality(TripCriticality.TIGHT_CONNECTION).threshold, 0.10)
    assert math.isclose(
        policy.for_criticality(TripCriticality.NON_POSTPONABLE_COMMITMENT).threshold,
        0.05,
    )

    for level in CRITICALITY_ORDER:
        lvl = policy.level_config(level)
        assert lvl.rationale.strip()
        assert math.isclose(
            lvl.optimal_threshold,
            compute_optimal_threshold(lvl.cost_fp, lvl.cost_fn),
            rel_tol=1e-12,
        )
        assert len(lvl.sensitivity_candidates) >= MIN_SENSITIVITY_RATIOS_PER_LEVEL
        assert any(
            math.isclose(c.optimal_threshold, lvl.optimal_threshold, rel_tol=1e-12)
            for c in lvl.sensitivity_candidates
        )


@pytest.mark.unit
def test_versioned_threshold_policy_roundtrip_and_deterministic_hash(tmp_path: Path) -> None:
    policy = load_versioned_threshold_policy(COMMITTED_POLICY_PATH)
    digest_1 = policy.canonical_sha256()
    assert len(digest_1) == 64

    target = tmp_path / "thresholds.json"
    saved_path = save_versioned_threshold_policy(policy, target)
    assert saved_path == target.resolve()

    reloaded = load_versioned_threshold_policy(target)
    assert reloaded == policy
    assert reloaded.canonical_sha256() == digest_1


@pytest.mark.unit
def test_versioned_threshold_policy_rejects_invalid_and_tampered_payloads(tmp_path: Path) -> None:
    base_payload: dict[str, Any] = json.loads(COMMITTED_POLICY_PATH.read_text(encoding="utf-8"))

    # 1. Equal thresholds across levels -> rejected (must be strictly lower).
    equal_payload = copy.deepcopy(base_payload)
    equal_payload["levels"]["tight_connection"]["cost_fn"] = 4.0
    equal_payload["levels"]["tight_connection"]["threshold"] = 0.2
    equal_payload["levels"]["tight_connection"]["sensitivity_candidates"][1]["cost_fn"] = 4.0
    equal_payload["levels"]["tight_connection"]["sensitivity_candidates"][1]["threshold"] = 0.2
    equal_payload["levels"]["tight_connection"]["sensitivity_candidates"][0]["cost_fn"] = 3.0
    equal_payload["levels"]["tight_connection"]["sensitivity_candidates"][0]["threshold"] = 0.25
    with pytest.raises(InvalidThresholdPolicyError, match="strictly lower"):
        VersionedThresholdPolicy.from_dict(equal_payload)

    # 2. Inverted thresholds -> rejected.
    inverted_payload = copy.deepcopy(base_payload)
    inverted_payload["levels"]["routine"], inverted_payload["levels"]["tight_connection"] = (
        inverted_payload["levels"]["tight_connection"],
        inverted_payload["levels"]["routine"],
    )
    with pytest.raises(InvalidThresholdPolicyError, match="strictly lower"):
        VersionedThresholdPolicy.from_dict(inverted_payload)

    # 3. Tampered threshold inconsistent with C_FP / (C_FP + C_FN) -> rejected.
    tampered_t = copy.deepcopy(base_payload)
    tampered_t["levels"]["routine"]["threshold"] = 0.15
    with pytest.raises(InvalidCostError, match="does not match"):
        VersionedThresholdPolicy.from_dict(tampered_t)

    # 4. Empty rationale -> rejected.
    empty_rat = copy.deepcopy(base_payload)
    empty_rat["levels"]["routine"]["rationale"] = "   "
    with pytest.raises(InvalidThresholdPolicyError, match="rationale"):
        VersionedThresholdPolicy.from_dict(empty_rat)

    # 5. Fewer than 3 sensitivity candidates -> rejected.
    too_few = copy.deepcopy(base_payload)
    too_few["levels"]["routine"]["sensitivity_candidates"] = too_few["levels"]["routine"][
        "sensitivity_candidates"
    ][:2]
    with pytest.raises(InvalidThresholdPolicyError, match="at least 3"):
        VersionedThresholdPolicy.from_dict(too_few)

    # 6. Sensitivity grid missing selected ratio -> rejected.
    missing_sel = copy.deepcopy(base_payload)
    missing_sel["levels"]["routine"]["sensitivity_candidates"] = [
        c
        for c in missing_sel["levels"]["routine"]["sensitivity_candidates"]
        if not c["is_selected"]
    ]
    with pytest.raises(InvalidThresholdPolicyError, match="must include the selected"):
        VersionedThresholdPolicy.from_dict(missing_sel)

    # 7. Non-zero holdout_rows_accessed -> rejected.
    leaked_cfg = copy.deepcopy(base_payload)
    leaked_cfg["holdout_rows_accessed"] = 1
    with pytest.raises(InvalidThresholdPolicyError, match="2026 holdout"):
        VersionedThresholdPolicy.from_dict(leaked_cfg)

    # 8. Missing file & invalid JSON on disk.
    with pytest.raises(FileNotFoundError):
        load_versioned_threshold_policy(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(InvalidThresholdPolicyError, match="invalid JSON"):
        load_versioned_threshold_policy(bad_json)


@pytest.mark.unit
def test_evaluate_threshold_operating_point_hand_computed_and_tie_boundary() -> None:
    """Verify exact tie alerting (p == t*), zero-alert day inclusion, and Bayes cost math."""
    # 10 flights across 3 active BRT days:
    # Day 0 (4 flights): probs [0.25, 0.20, 0.19, 0.01], y [1, 0, 1, 0] -> 2 alerts (1 TP, 1 FP)
    # Day 1 (3 flights): probs [0.05, 0.10, 0.15], y [0, 0, 0] -> 0 alerts (zero-alert day)
    # Day 2 (3 flights): probs [0.50, 0.30, 0.02],       y [1, 1, 0]    -> 2 alerts (2 TP, 0 FP)
    # Threshold t* = 1 / (1 + 4) = 0.20 (exact tie 0.20 MUST alert).
    y_true = np.array([1, 0, 1, 0, 0, 0, 0, 1, 1, 0], dtype=np.int8)
    probs = np.array([0.25, 0.20, 0.19, 0.01, 0.05, 0.10, 0.15, 0.50, 0.30, 0.02], dtype=np.float64)
    day_idx = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.intp)
    costs = CostParameters(cost_fp=1.0, cost_fn=4.0)

    m = evaluate_threshold_operating_point(
        y_true,
        probs,
        day_idx,
        active_brt_days=3,
        costs=costs,
        is_selected=True,
    )

    assert math.isclose(m.threshold, 0.20)
    assert m.total_flights == 10
    assert m.total_positives == 4
    assert m.alerted_flights == 4  # 0.25, 0.20 (tie!), 0.50, 0.30
    assert m.discarded_flights == 6
    assert m.tp == 3
    assert m.fp == 1
    assert m.fn == 1
    assert m.tn == 5
    assert math.isclose(m.share_discarded, 0.60)
    assert math.isclose(m.share_alerted, 0.40)
    assert math.isclose(m.alerts_per_1000_flights, 400.0)
    assert math.isclose(m.precision, 0.75)
    assert math.isclose(m.recall, 0.75)
    assert math.isclose(m.f1, 0.75)
    assert math.isclose(m.precision_lift, 0.75 / 0.40)

    # Daily alerts per active day = [2, 0, 2] -> mean 4/3, median 2.0, min 0, max 2, zero_days = 1.
    assert m.active_brt_days == 3
    assert math.isclose(m.alerts_per_day_mean, 4.0 / 3.0)
    assert math.isclose(m.alerts_per_day_median, 2.0)
    assert m.alerts_per_day_min == 0
    assert m.alerts_per_day_max == 2
    assert m.zero_alert_days == 1

    # Bayes expected cost per flight: (1*1 + 4*1) / 10 = 0.50.
    # Never-alert: (4*4)/10 = 1.60; Always-alert: (1*6)/10 = 0.60 -> best_trivial = always_alert.
    assert math.isclose(m.expected_cost_per_flight, 0.50)
    assert math.isclose(m.never_alert_cost_per_flight, 1.60)
    assert math.isclose(m.always_alert_cost_per_flight, 0.60)
    assert m.best_trivial_policy == "always_alert"
    assert math.isclose(m.expected_cost_reduction_vs_trivial, 1.0 - 0.50 / 0.60)


@pytest.mark.unit
def test_evaluate_threshold_operating_point_zero_alerts_edge_case() -> None:
    y_true = np.array([0, 1, 0, 0], dtype=np.int8)
    probs = np.array([0.01, 0.02, 0.03, 0.04], dtype=np.float64)
    day_idx = np.array([0, 0, 1, 1], dtype=np.intp)
    costs = CostParameters(cost_fp=1.0, cost_fn=3.0)  # t* = 0.25

    m = evaluate_threshold_operating_point(
        y_true,
        probs,
        day_idx,
        active_brt_days=2,
        costs=costs,
    )
    assert m.alerted_flights == 0
    assert m.discarded_flights == 4
    assert math.isclose(m.share_discarded, 1.0)
    assert m.precision == 0.0
    assert m.recall == 0.0
    assert m.f1 == 0.0
    assert m.alerts_per_day_mean == 0.0
    assert m.zero_alert_days == 2


@pytest.mark.unit
def test_evaluate_threshold_policy_on_synthetic_2025_oof_monotonic_sensitivity() -> None:
    policy = load_versioned_threshold_policy(COMMITTED_POLICY_PATH)
    rng = np.random.default_rng(12345)

    rows: list[dict[str, Any]] = []
    seq = 0
    for month in (2, 6, 12):
        for day in (3, 10, 18):
            for k in range(25):
                seq += 1
                dep_utc = brt_wall_to_utc(2025, month, day, 8 + (k % 12), 0)
                prob = float(np.clip(rng.beta(0.6, 15.0), 1e-4, 0.95))
                y_val = 1 if rng.random() < prob else 0
                rows.append(
                    {
                        "flight_key": f"SYN_2025_{month:02d}_{seq:04d}",
                        "fold_index": month,
                        "fold_label": f"2025-{month:02d}",
                        "dep_sched_utc": dep_utc,
                        "arr_act_utc": dep_utc + timedelta(minutes=90 + (75 if y_val else 5)),
                        "dep_date_brt": f"2025-{month:02d}-{day:02d}",
                        "y_true": y_val,
                        "calibrated_prob": prob,
                        "selected_calibrator_method": "platt",
                    }
                )
    oof_df = pl.DataFrame(
        rows,
        schema={
            "flight_key": pl.String,
            "fold_index": pl.Int16,
            "fold_label": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "dep_date_brt": pl.String,
            "y_true": pl.Int8,
            "calibrated_prob": pl.Float64,
            "selected_calibrator_method": pl.String,
        },
    )

    report = evaluate_threshold_policy_on_2025_oof(oof_df, policy)
    assert report.holdout_rows_accessed == 0
    assert report.monotonicity_verified is True
    assert report.evaluated_rows == oof_df.height
    assert report.evaluated_fold_count == 3
    assert report.active_brt_days == 9

    # Higher criticality -> strictly lower t*, non-decreasing alerts/recall, non-increasing discard.
    selected_list = [report.levels[lvl].selected for lvl in CRITICALITY_ORDER]
    for lo, hi in itertools.pairwise(selected_list):
        assert hi.threshold < lo.threshold
        assert hi.alerted_flights >= lo.alerted_flights
        assert hi.recall >= lo.recall
        assert hi.share_discarded <= lo.share_discarded

    # Within each level's sensitivity table, decreasing t* preserves operational monotonicity.
    for lvl in CRITICALITY_ORDER:
        lvl_rep = report.levels[lvl]
        assert lvl_rep.ex_december_selected is not None
        assert len(lvl_rep.monthly_selected) == 3
        assert len(lvl_rep.sensitivity_table) >= MIN_SENSITIVITY_RATIOS_PER_LEVEL
        assert sum(1 for r in lvl_rep.sensitivity_table if r.is_selected) == 1
        for prev_r, next_r in itertools.pairwise(lvl_rep.sensitivity_table):
            assert next_r.threshold < prev_r.threshold
            assert next_r.alerted_flights >= prev_r.alerted_flights
            assert next_r.recall >= prev_r.recall
            assert next_r.share_discarded <= prev_r.share_discarded
