"""Compliance tests verifying scope, data notices, and milestone tracker invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCOPE_PATH = REPO_ROOT / "docs" / "SCOPE.md"
NOTICE_PATH = REPO_ROOT / "NOTICE.md"
MILESTONES_PATH = REPO_ROOT / "MILESTONES.md"
EVALUATION_PATH = REPO_ROOT / "docs" / "EVALUATION.md"
PERFORMANCE_PATH = REPO_ROOT / "docs" / "PERFORMANCE.md"
TREESHAP_BENCHMARK_REPORT_PATH = REPO_ROOT / "docs" / "reports" / "treeshap_benchmark_m1_11.json"
CHAMPION_REGISTRATION_REPORT_PATH = (
    REPO_ROOT / "docs" / "reports" / "champion_registration_m1_12.json"
)
DECISION_THRESHOLDS_CONFIG_PATH = REPO_ROOT / "config" / "decision_thresholds.json"
DECISION_THRESHOLDS_REPORT_PATH = REPO_ROOT / "docs" / "reports" / "decision_thresholds_2025.json"
DRIFT_THRESHOLDS_CONFIG_PATH = REPO_ROOT / "config" / "drift_thresholds.json"
DRIFT_GOVERNANCE_REPORT_PATH = REPO_ROOT / "docs" / "reports" / "drift_governance_2024_2025.json"


@pytest.mark.architecture
def test_scope_document_commits_out_of_scope_boundary_and_replay_statement() -> None:
    assert SCOPE_PATH.exists(), "docs/SCOPE.md must be committed."
    content = SCOPE_PATH.read_text(encoding="utf-8")
    lower = content.lower()

    assert "explicitly out of scope" in lower
    assert "real data vs. simulated b2b layer" in lower
    assert "agenda criticality" in lower
    assert "fare classes" in lower
    assert "brl" in lower
    assert "what if this system were operating today" in lower
    assert "current rules to historical flights" in lower


@pytest.mark.architecture
def test_notice_covers_all_required_sources_and_non_claims() -> None:
    assert NOTICE_PATH.exists(), "NOTICE.md must exist at repository root."
    content = NOTICE_PATH.read_text(encoding="utf-8")
    lower = content.lower()

    for required_term in (
        "anac vra",
        "anac resolutions",
        "400/2016",
        "813/2026",
        "noaa",
        "iem",
        "asos-metar",
        "ourairports",
        "holiday",
        "simulated",
        "agenda criticality",
        "fare classes",
        "brl",
        "what if this system were operating today",
    ):
        assert required_term in lower, f"NOTICE.md missing required disclosure: {required_term!r}"


@pytest.mark.architecture
def test_milestones_tracker_contains_status_table_exit_criteria_and_miss_rule() -> None:
    assert MILESTONES_PATH.exists(), "MILESTONES.md must exist at repository root."
    content = MILESTONES_PATH.read_text(encoding="utf-8")
    lower = content.lower()

    for milestone_heading in (
        "### m0 —",
        "### m1 —",
        "### m2 —",
        "### m3 —",
        "### m4 —",
        "### m5 —",
    ):
        assert milestone_heading in lower, f"Missing milestone section {milestone_heading!r}"

    assert "status overview" in lower
    assert "closing a milestone with a documented miss" in lower
    assert "zero-tolerance" in lower
    assert "what if this system were operating today" in lower


@pytest.mark.architecture
def test_treeshap_interpretability_disclosures_and_benchmark_report_committed() -> None:
    assert EVALUATION_PATH.exists(), "docs/EVALUATION.md must be committed."
    assert PERFORMANCE_PATH.exists(), "docs/PERFORMANCE.md must be committed."
    assert TREESHAP_BENCHMARK_REPORT_PATH.exists(), (
        "docs/reports/treeshap_benchmark_m1_11.json must be committed."
    )

    for doc_path in (EVALUATION_PATH, PERFORMANCE_PATH):
        lower = doc_path.read_text(encoding="utf-8").lower()
        assert "pred_contrib=true" in lower, f"{doc_path.name} must document pred_contrib=True"
        assert "uncalibrated log-odds" in lower, (
            f"{doc_path.name} must state contributions explain uncalibrated log-odds"
        )
        assert "calibrated probability" in lower, (
            f"{doc_path.name} must contrast contributions against calibrated probability"
        )
        assert "associations" in lower, f"{doc_path.name} must state contributions are associations"
        assert "not physical causes" in lower or "not causes" in lower, (
            f"{doc_path.name} must state contributions are not causes"
        )

    perf_lower = PERFORMANCE_PATH.read_text(encoding="utf-8").lower()
    assert "4.60" in perf_lower
    assert "0.06" in perf_lower
    assert "num_threads = 1" in perf_lower or "1 cpu thread" in perf_lower

    report = json.loads(TREESHAP_BENCHMARK_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["holdout_rows_accessed"] == 0
    assert report["num_threads"] == 1
    assert report["additivity"]["passed"] is True
    assert report["interpretability_semantics"]["uses_external_shap_library"] is False
    assert report["interpretability_semantics"]["scale"] == "uncalibrated_log_odds"
    assert report["hardware"]["cpu_model"]
    assert report["latencies"]["booster_with_contrib"]["p95_ms"] < 25.0
    assert report["latencies"]["serving_with_contrib"]["p95_ms"] < 25.0
    assert report["slo_passed"] is True


@pytest.mark.architecture
def test_champion_registration_boundary_decision_and_report_committed() -> None:
    assert EVALUATION_PATH.exists(), "docs/EVALUATION.md must be committed."
    assert CHAMPION_REGISTRATION_REPORT_PATH.exists(), (
        "docs/reports/champion_registration_m1_12.json must be committed."
    )

    eval_lower = EVALUATION_PATH.read_text(encoding="utf-8").lower()
    assert "2023\u20132024" in eval_lower or "2023-2024" in eval_lower
    assert "frozenestimator" in eval_lower
    assert "build_2025_2026_boundary_purge_spec" in eval_lower
    assert "flight-disruption-t2h" in eval_lower
    assert "765,274" in eval_lower
    assert "1,497,642" in eval_lower

    report = json.loads(CHAMPION_REGISTRATION_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["holdout_rows_accessed"] == 0
    assert report["promoted"] is True
    assert report["registry_policy"] == "aliases_only_no_stages"
    assert report["training_split"]["rows"] == 1_497_642
    assert report["training_split"]["arrivals_in_2025_or_later"] == 0
    assert report["calibration_split"]["rows"] == 765_274
    assert report["calibration_split"]["arrivals_in_2026_or_later"] == 0
    assert report["promotion_gates"]["passed"] is True
    assert report["bounds_and_monotonicity"]["passed"] is True
    assert report["reloaded_latency_ms"]["p95_ms"] < 25.0


@pytest.mark.architecture
def test_decision_thresholds_config_report_and_docs_committed() -> None:
    assert EVALUATION_PATH.exists(), "docs/EVALUATION.md must be committed."
    assert DECISION_THRESHOLDS_CONFIG_PATH.exists(), (
        "config/decision_thresholds.json must be committed."
    )
    assert DECISION_THRESHOLDS_REPORT_PATH.exists(), (
        "docs/reports/decision_thresholds_2025.json must be committed."
    )

    from flight_ml.domain import CRITICALITY_ORDER, MIN_SENSITIVITY_RATIOS_PER_LEVEL
    from flight_ml.infrastructure.ml.threshold_policy import load_versioned_threshold_policy

    policy = load_versioned_threshold_policy(DECISION_THRESHOLDS_CONFIG_PATH)
    report = json.loads(DECISION_THRESHOLDS_REPORT_PATH.read_text(encoding="utf-8"))

    assert report["holdout_rows_accessed"] == 0
    assert report["monotonicity_verified"] is True
    assert report["policy_version"] == policy.policy_version
    assert report["policy_sha256"] == policy.canonical_sha256()
    assert report["cost_unit"] == "dimensionless_relative_cost_units"
    assert report["evaluated_rows"] == 701_949
    assert report["active_brt_days"] == 334

    prev_t = 1.0
    for level in CRITICALITY_ORDER:
        lvl_report = report["levels"][level.value]
        sel = lvl_report["selected"]
        assert sel["threshold"] < prev_t
        prev_t = sel["threshold"]
        assert len(lvl_report["sensitivity_table"]) >= MIN_SENSITIVITY_RATIOS_PER_LEVEL
        assert lvl_report["rationale"].strip()
        for key in ("share_discarded", "precision", "recall", "alerts_per_day_mean"):
            assert key in sel

    eval_lower = EVALUATION_PATH.read_text(encoding="utf-8").lower()
    assert "## 5. criticality decision thresholds (`m1-13`)" in eval_lower
    assert "config/decision_thresholds.json" in eval_lower
    assert "docs/reports/decision_thresholds_2025.json" in eval_lower
    assert "dimensionless relative cost" in eval_lower
    assert "sensitivity table" in eval_lower
    assert "99.17%" in eval_lower
    assert "96.80%" in eval_lower
    assert "89.02%" in eval_lower


@pytest.mark.architecture
def test_drift_governance_config_report_and_docs_committed() -> None:
    assert EVALUATION_PATH.exists(), "docs/EVALUATION.md must be committed."
    assert DRIFT_THRESHOLDS_CONFIG_PATH.exists(), "config/drift_thresholds.json must be committed."
    assert DRIFT_GOVERNANCE_REPORT_PATH.exists(), (
        "docs/reports/drift_governance_2024_2025.json must be committed."
    )

    from flight_ml.infrastructure.ml.drift_policy import load_drift_monitoring_policy

    policy = load_drift_monitoring_policy(DRIFT_THRESHOLDS_CONFIG_PATH)
    report = json.loads(DRIFT_GOVERNANCE_REPORT_PATH.read_text(encoding="utf-8"))

    assert report["policy_version"] == policy.policy_version
    assert report["policy_sha256"] == policy.canonical_sha256()
    assert report["governance"]["holdout_rows_accessed"] == 0
    assert report["governance"]["anac_label_lag_days"] == 27
    assert report["governance"]["row_level_data_included"] is False
    assert report["governance"]["governance_reports_only"] is True
    assert report["governance"]["excluded_from_replay_simulator"] is True
    assert len(report["monthly_population_drift_vs_2023"]) == 24
    assert len(report["champion_2025_monitoring"]["monthly_2025"]) == 12

    # Ensure year-end operational snapshot keeps 2025-12 pending under 27-day ANAC lag.
    year_end_snap = report["champion_2025_monitoring"]["as_of_reconciliation_snapshots"][
        "year_end_2025_brt"
    ]
    assert year_end_snap["pending_month_labels"] == ["2025-12"]
    assert year_end_snap["reconciled_months_count"] == 11

    # Ensure SBPA (2024) and PTB (2025) are governance-only and outside the replay simulator.
    sbpa = report["regime_shifts"]["sbpa_closure_2024"]
    ptb = report["regime_shifts"]["ptb_suspension_2025"]
    assert sbpa["governance_report_only"] is True
    assert sbpa["excluded_from_replay_simulator"] is True
    assert sbpa["event_window"] == "2024-05..2024-10"
    assert ptb["governance_report_only"] is True
    assert ptb["excluded_from_replay_simulator"] is True
    assert ptb["event_window"] == "2025-03..2025-06"

    # Recursive check: zero row-level keys in the committed JSON report.
    forbidden_keys = {
        "flight_key",
        "flight_number",
        "dep_act_utc",
        "arr_act_utc",
        "arr_delay_min",
        "dep_delay_min",
    }

    def _walk(node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                assert k not in forbidden_keys, f"Forbidden row-level key in drift report: {k!r}"
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(report)

    eval_lower = EVALUATION_PATH.read_text(encoding="utf-8").lower()
    assert "## 7. historical drift & regime-shift governance (`m1-15`)" in eval_lower
    assert "config/drift_thresholds.json" in eval_lower
    assert "docs/reports/drift_governance_2024_2025.json" in eval_lower
    assert "27-day" in eval_lower
    assert "sbpa" in eval_lower
    assert "ptb" in eval_lower
    assert "governance reports only" in eval_lower
    assert "excluded_from_replay_simulator" in eval_lower
