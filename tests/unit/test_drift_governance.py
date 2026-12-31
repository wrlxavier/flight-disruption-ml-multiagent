"""Unit tests for M1-15 drift policy, PSI/KS/prior-shift primitives, 27d lag & regime shifts."""

from __future__ import annotations

import copy
import json
import math
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest

from flight_ml.domain import (
    ANAC_VRA_PUBLICATION_LAG,
    ANAC_VRA_PUBLICATION_LAG_DAYS,
    DRIFT_POLICY_SCHEMA_VERSION,
    AlertThresholdBand,
    DriftMonitoringPolicy,
    DriftSeverity,
    InvalidDriftPolicyError,
    ReconciliationStatus,
    brt_wall_to_utc,
    build_default_drift_monitoring_policy,
    compute_flight_reconciliation_available_utc,
    compute_monthly_reconciliation_available_utc,
)
from flight_ml.infrastructure.evaluation.drift import (
    analyze_ptb_suspension_2025,
    analyze_sbpa_closure_2024,
    compute_categorical_psi,
    compute_ks_two_sample,
    compute_numeric_psi,
    compute_prior_shift,
    reconcile_flights_as_of,
    reconcile_monthly_cohort_as_of,
)
from flight_ml.infrastructure.ml.drift_policy import (
    DEFAULT_DRIFT_THRESHOLDS_REL_PATH,
    load_drift_monitoring_policy,
    save_drift_monitoring_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMITTED_DRIFT_POLICY_PATH = REPO_ROOT / DEFAULT_DRIFT_THRESHOLDS_REL_PATH


def _bruteforce_ks_two_sample(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
) -> float:
    """Reference brute-force exact KS over every combined sample point."""
    combined = np.sort(np.concatenate([a, b]))
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    cdf_a = np.searchsorted(a_sorted, combined, side="right").astype(np.float64) / float(a.size)
    cdf_b = np.searchsorted(b_sorted, combined, side="right").astype(np.float64) / float(b.size)
    return float(np.max(np.abs(cdf_a - cdf_b)))


@pytest.mark.unit
def test_committed_drift_thresholds_policy_is_valid_and_roundtrips(tmp_path: Path) -> None:
    policy = load_drift_monitoring_policy(COMMITTED_DRIFT_POLICY_PATH)
    expected = build_default_drift_monitoring_policy()

    assert policy == expected
    assert policy.schema_version == DRIFT_POLICY_SCHEMA_VERSION
    assert policy.policy_version == "v1.0.0"
    assert policy.anac_label_lag_days == ANAC_VRA_PUBLICATION_LAG_DAYS == 27
    assert policy.label_lag == ANAC_VRA_PUBLICATION_LAG
    assert policy.holdout_rows_accessed == 0
    assert policy.policy_rationale.strip()

    digest = policy.canonical_sha256()
    assert len(digest) == 64

    saved = save_drift_monitoring_policy(policy, tmp_path / "drift_thresholds.json")
    reloaded = load_drift_monitoring_policy(saved)
    assert reloaded == policy
    assert reloaded.canonical_sha256() == digest


@pytest.mark.unit
def test_drift_policy_rejects_invalid_and_tampered_configs(tmp_path: Path) -> None:
    base_payload: dict[str, Any] = json.loads(
        COMMITTED_DRIFT_POLICY_PATH.read_text(encoding="utf-8")
    )

    # 1. warning >= critical -> rejected.
    inverted_psi = copy.deepcopy(base_payload)
    inverted_psi["thresholds"]["feature_psi"] = {"warning": 0.25, "critical": 0.10}
    with pytest.raises(InvalidDriftPolicyError, match="warning < critical"):
        DriftMonitoringPolicy.from_dict(inverted_psi)

    # 2. Non-zero holdout_rows_accessed -> rejected.
    leaked = copy.deepcopy(base_payload)
    leaked["holdout_rows_accessed"] = 1
    with pytest.raises(InvalidDriftPolicyError, match="holdout"):
        DriftMonitoringPolicy.from_dict(leaked)

    # 3. Zero label lag days -> rejected.
    zero_lag = copy.deepcopy(base_payload)
    zero_lag["anac_label_lag_days"] = 0
    with pytest.raises(InvalidDriftPolicyError, match="anac_label_lag_days"):
        DriftMonitoringPolicy.from_dict(zero_lag)

    # 4. KS critical > 1.0 -> rejected.
    bad_ks = copy.deepcopy(base_payload)
    bad_ks["thresholds"]["feature_ks"] = {"warning": 0.2, "critical": 1.2}
    with pytest.raises(InvalidDriftPolicyError, match="KS threshold"):
        DriftMonitoringPolicy.from_dict(bad_ks)

    # 5. Empty rationale -> rejected.
    no_rat = copy.deepcopy(base_payload)
    no_rat["policy_rationale"] = "   "
    with pytest.raises(InvalidDriftPolicyError, match="policy_rationale"):
        DriftMonitoringPolicy.from_dict(no_rat)

    # 6. AlertThresholdBand rejects NaN, bool, and negative values.
    band = AlertThresholdBand(warning=0.10, critical=0.25)
    with pytest.raises(InvalidDriftPolicyError):
        band.classify(float("nan"))
    with pytest.raises(InvalidDriftPolicyError):
        band.classify(-0.05)
    with pytest.raises(InvalidDriftPolicyError):
        band.classify(True)

    # 7. Missing file & malformed JSON.
    with pytest.raises(FileNotFoundError):
        load_drift_monitoring_policy(tmp_path / "missing.json")
    bad_file = tmp_path / "broken.json"
    bad_file.write_text("{broken", encoding="utf-8")
    with pytest.raises(InvalidDriftPolicyError, match="invalid JSON"):
        load_drift_monitoring_policy(bad_file)


@pytest.mark.unit
def test_numeric_psi_and_ks_unshifted_vs_shifted_synthetic_distributions() -> None:
    """Verify PSI & KS stay green on unshifted draws and alert on continuous/binary/null shifts."""
    policy = build_default_drift_monitoring_policy()
    rng = np.random.default_rng(20261230)
    n = 6_000

    # 1. Exact self-comparison -> exact 0.0 PSI and KS.
    ref_norm = rng.normal(0.0, 1.0, size=n)
    self_psi = compute_numeric_psi(ref_norm, ref_norm, n_bins=policy.psi_n_bins)
    self_ks = compute_ks_two_sample(ref_norm, ref_norm)
    assert self_psi.psi == 0.0
    assert self_ks.ks_statistic == 0.0
    assert self_ks.pvalue_asymptotic == 1.0
    assert policy.feature_psi.classify(self_psi.psi) is DriftSeverity.OK

    # 2. Synthetic UNSHIFTED continuous distribution (i.i.d. draw).
    cur_unshifted = rng.normal(0.0, 1.0, size=n)
    unsh_psi = compute_numeric_psi(ref_norm, cur_unshifted, n_bins=policy.psi_n_bins)
    unsh_ks = compute_ks_two_sample(ref_norm, cur_unshifted)
    assert unsh_psi.binning_mode == "quantile"
    assert 0.0 <= unsh_psi.psi < 0.02
    assert policy.feature_psi.classify(unsh_psi.psi) is DriftSeverity.OK
    assert unsh_ks.ks_statistic is not None
    assert unsh_ks.ks_statistic < 0.04
    assert policy.feature_ks.classify(unsh_ks.ks_statistic) is DriftSeverity.OK

    # 3. Synthetic MODERATELY SHIFTED continuous distribution -> warning band.
    cur_mod_shift = rng.normal(0.38, 1.0, size=n)
    mod_psi = compute_numeric_psi(ref_norm, cur_mod_shift, n_bins=policy.psi_n_bins)
    mod_ks = compute_ks_two_sample(ref_norm, cur_mod_shift)
    assert policy.feature_psi.classify(mod_psi.psi) is DriftSeverity.WARNING
    assert mod_ks.ks_statistic is not None
    assert policy.feature_ks.classify(mod_ks.ks_statistic) is DriftSeverity.WARNING

    # 4. Synthetic SEVERELY SHIFTED continuous distribution -> critical band.
    cur_sev_shift = rng.normal(1.1, 1.25, size=n)
    sev_psi = compute_numeric_psi(ref_norm, cur_sev_shift, n_bins=policy.psi_n_bins)
    sev_ks = compute_ks_two_sample(ref_norm, cur_sev_shift)
    assert policy.feature_psi.classify(sev_psi.psi) is DriftSeverity.CRITICAL
    assert sev_ks.ks_statistic is not None
    assert policy.feature_ks.classify(sev_ks.ks_statistic) is DriftSeverity.CRITICAL
    assert sev_ks.pvalue_asymptotic is not None
    assert sev_ks.pvalue_asymptotic < 1e-12

    # 5. Synthetic BINARY / LOW-CARDINALITY shift (proves zero 1-bin quantile collapse).
    ref_bin = (rng.random(n) < 0.02).astype(np.float64)
    cur_bin_unshifted = (rng.random(n) < 0.02).astype(np.float64)
    cur_bin_shifted = (rng.random(n) < 0.25).astype(np.float64)

    bin_unsh_psi = compute_numeric_psi(ref_bin, cur_bin_unshifted)
    assert bin_unsh_psi.binning_mode == "discrete"
    assert policy.feature_psi.classify(bin_unsh_psi.psi) is DriftSeverity.OK

    bin_sh_psi = compute_numeric_psi(ref_bin, cur_bin_shifted)
    bin_sh_ks = compute_ks_two_sample(ref_bin, cur_bin_shifted)
    assert bin_sh_psi.binning_mode == "discrete"
    assert bin_sh_psi.psi >= 0.25
    assert policy.feature_psi.classify(bin_sh_psi.psi) is DriftSeverity.CRITICAL
    assert bin_sh_ks.ks_statistic is not None
    assert bin_sh_ks.ks_statistic >= 0.20

    # 6. Synthetic MISSINGNESS-ONLY OUTAGE (identical non-null distribution, null rate 1% -> 20%).
    ref_with_nulls = ref_norm.copy()
    ref_with_nulls[: int(0.01 * n)] = np.nan
    cur_outage = cur_unshifted.copy()
    cur_outage[: int(0.20 * n)] = np.nan

    outage_psi = compute_numeric_psi(ref_with_nulls, cur_outage)
    outage_ks = compute_ks_two_sample(ref_with_nulls, cur_outage)
    assert outage_psi.missing_rate_delta == pytest.approx(0.19, abs=1e-6)
    assert (
        policy.missing_rate_delta.classify(
            outage_psi.missing_rate_delta,
            use_abs=True,
        )
        is DriftSeverity.CRITICAL
    )
    assert policy.feature_psi.classify(outage_psi.psi) is DriftSeverity.CRITICAL
    assert outage_ks.ks_statistic is not None
    assert outage_ks.ks_statistic < 0.05

    # 7. All-missing array degrades safely without raising.
    all_nan = np.full(50, np.nan, dtype=np.float64)
    nan_psi = compute_numeric_psi(all_nan, all_nan)
    nan_ks = compute_ks_two_sample(all_nan, all_nan)
    assert nan_psi.binning_mode == "all_missing"
    assert nan_psi.psi == 0.0
    assert nan_ks.ks_applicable is False
    assert nan_ks.ks_statistic is None


@pytest.mark.unit
def test_exact_ks_two_sample_matches_bruteforce_with_heavy_ties_and_symmetry() -> None:
    """Verify O(m log n) KS equals brute-force supremum across ties and edge cases."""
    # Hand-computed exact cases.
    ks_gap = compute_ks_two_sample([0.0, 1.0, 2.0, 10.0], [5.0])
    assert ks_gap.ks_statistic == pytest.approx(0.75, abs=1e-15)
    ks_gap_rev = compute_ks_two_sample([5.0], [0.0, 1.0, 2.0, 10.0])
    assert ks_gap_rev.ks_statistic == pytest.approx(0.75, abs=1e-15)

    ks_ties_eq = compute_ks_two_sample([1.0, 1.0, 2.0, 2.0], [1.0, 2.0])
    assert ks_ties_eq.ks_statistic == 0.0
    assert ks_ties_eq.pvalue_asymptotic == 1.0

    ks_ties_step = compute_ks_two_sample([1.0, 2.0, 2.0, 2.0], [2.0])
    assert ks_ties_step.ks_statistic == pytest.approx(0.25, abs=1e-15)

    # Randomized verification against brute-force reference with heavy ties and unequal lengths.
    rng = np.random.default_rng(42)
    for n_a, n_b, discrete_levels in (
        (150, 40, None),
        (50, 250, None),
        (300, 120, 5),
        (80, 80, 2),
    ):
        if discrete_levels is None:
            a = rng.normal(0.0, 1.0, size=n_a)
            b = rng.normal(0.3, 1.2, size=n_b)
        else:
            a = rng.integers(0, discrete_levels, size=n_a).astype(np.float64)
            b = rng.integers(0, discrete_levels, size=n_b).astype(np.float64)

        fast_ab = compute_ks_two_sample(a, b)
        fast_ba = compute_ks_two_sample(b, a)
        brute = _bruteforce_ks_two_sample(a, b)

        assert fast_ab.ks_statistic is not None
        assert fast_ba.ks_statistic is not None
        assert fast_ab.ks_statistic == pytest.approx(brute, abs=1e-14)
        assert fast_ba.ks_statistic == pytest.approx(brute, abs=1e-14)
        assert fast_ab.pvalue_asymptotic == pytest.approx(fast_ba.pvalue_asymptotic, abs=1e-14)


@pytest.mark.unit
def test_categorical_psi_unshifted_vs_disappearance_and_unseen_shift() -> None:
    """Verify categorical PSI stays low when unshifted and catches carrier/airport exits."""
    policy = build_default_drift_monitoring_policy()
    rng = np.random.default_rng(1234)
    n = 6_000
    airlines = np.array(["AZU", "TAM", "GLO", "PTB", "ACN"])
    ref_probs = np.array([0.35, 0.32, 0.25, 0.05, 0.03])

    ref = rng.choice(airlines, size=n, p=ref_probs)
    cur_unshifted = rng.choice(airlines, size=n, p=ref_probs)

    unsh = compute_categorical_psi(ref, cur_unshifted, eps=policy.psi_epsilon)
    assert unsh.psi < 0.01
    assert policy.feature_psi.classify(unsh.psi) is DriftSeverity.OK
    assert unsh.unseen_category_count == 0
    assert unsh.disappeared_category_count == 0

    # Carrier PTB disappears completely (5% -> 0%), redistributed across majors.
    cur_ptb_exit = rng.choice(
        np.array(["AZU", "TAM", "GLO", "ACN"]),
        size=n,
        p=np.array([0.37, 0.34, 0.26, 0.03]),
    )
    ptb_exit = compute_categorical_psi(ref, cur_ptb_exit, eps=policy.psi_epsilon)
    assert ptb_exit.disappeared_category_count == 1
    assert "PTB" in ptb_exit.top_disappeared_categories
    assert ptb_exit.disappeared_ref_share == pytest.approx(0.05, abs=0.01)
    assert policy.feature_psi.classify(ptb_exit.psi) is DriftSeverity.CRITICAL

    # Unseen category appears at 10% share.
    cur_unseen = rng.choice(
        np.array(["AZU", "TAM", "GLO", "PTB", "ACN", "NEWX"]),
        size=n,
        p=np.array([0.31, 0.29, 0.22, 0.05, 0.03, 0.10]),
    )
    unseen = compute_categorical_psi(ref, cur_unseen, eps=policy.psi_epsilon)
    assert unseen.unseen_category_count == 1
    assert unseen.top_unseen_categories == ("NEWX",)
    assert unseen.unseen_category_share == pytest.approx(0.10, abs=0.015)
    assert policy.feature_psi.classify(unseen.psi) is DriftSeverity.CRITICAL


@pytest.mark.unit
def test_prior_shift_unshifted_warning_critical_and_math_identities() -> None:
    policy = build_default_drift_monitoring_policy()

    y_ref = np.zeros(10_000, dtype=np.int8)
    y_ref[:300] = 1  # exact 3.00%

    # Unshifted: 3.05% (+0.05 pp, +1.7% rel) -> OK.
    y_ok = np.zeros(10_000, dtype=np.int8)
    y_ok[:305] = 1
    res_ok = compute_prior_shift(y_ref, y_ok, threshold_config=policy.prior_shift)
    assert res_ok.severity is DriftSeverity.OK
    assert res_ok.abs_delta_pp == pytest.approx(0.05, abs=1e-9)
    assert res_ok.ref_ci95_low < 0.03 < res_ok.ref_ci95_high

    # Moderate shift: 3.70% (+0.70 pp, +23.3% rel) -> WARNING.
    y_warn = np.zeros(10_000, dtype=np.int8)
    y_warn[:370] = 1
    res_warn = compute_prior_shift(y_ref, y_warn, threshold_config=policy.prior_shift)
    assert res_warn.severity is DriftSeverity.WARNING
    assert res_warn.abs_delta == pytest.approx(0.007, abs=1e-12)

    # Severe shift: 5.00% (+2.00 pp, +66.7% rel) -> CRITICAL.
    y_crit = np.zeros(10_000, dtype=np.int8)
    y_crit[:500] = 1
    res_crit = compute_prior_shift(y_ref, y_crit, threshold_config=policy.prior_shift)
    assert res_crit.severity is DriftSeverity.CRITICAL
    expected_logit_shift = math.log(0.05 / 0.95) - math.log(0.03 / 0.97)
    assert res_crit.log_odds_shift == pytest.approx(expected_logit_shift, abs=1e-12)
    assert res_crit.prevalence_ratio == pytest.approx(0.05 / 0.03, abs=1e-12)
    assert res_crit.pvalue_two_sided is not None
    assert res_crit.pvalue_two_sided < 1e-6


@pytest.mark.unit
def test_delayed_27_day_reconciliation_monthly_batch_and_rolling_flight_boundaries() -> None:
    """Verify exact 27-day ANAC lag cutoff in monthly-batch and rolling-flight modes."""
    policy = build_default_drift_monitoring_policy()

    # 1. Monthly-batch boundary: 2025-01 closes 2025-02-01 BRT -> matures 2025-02-28 BRT.
    expected_avail = brt_wall_to_utc(2025, 2, 28, 0, 0, 0)
    assert compute_monthly_reconciliation_available_utc(2025, 1) == expected_avail

    y_jan = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    p_jan = np.full(10, 0.03, dtype=np.float64)

    one_sec_before = expected_avail - timedelta(seconds=1)
    pending = reconcile_monthly_cohort_as_of(
        year=2025,
        month=1,
        as_of_utc=one_sec_before,
        policy=policy,
        ref_positives=30,
        ref_total=1_000,
        ref_cancellation_rate=0.02,
        scheduled_count=12,
        cancelled_count=2,
        y_sev60=y_jan,
        pred_probs=p_jan,
    )
    assert pending.status is ReconciliationStatus.PENDING_LABEL_LAG
    assert pending.days_until_reconciliation > 0.0
    assert pending.mean_predicted_prob == pytest.approx(0.03)
    assert pending.prior_shift_y_sev60 is None
    assert pending.calibration_bias is None
    assert pending.cancellation_rate is None
    assert pending.reconciled_severity is None

    reconciled = reconcile_monthly_cohort_as_of(
        year=2025,
        month=1,
        as_of_utc=expected_avail,
        policy=policy,
        ref_positives=30,
        ref_total=1_000,
        ref_cancellation_rate=0.02,
        scheduled_count=12,
        cancelled_count=2,
        y_sev60=y_jan,
        pred_probs=p_jan,
    )
    assert reconciled.status is ReconciliationStatus.RECONCILED
    assert reconciled.days_until_reconciliation == 0.0
    assert reconciled.prior_shift_y_sev60 is not None
    assert reconciled.prior_shift_y_sev60.cur_prevalence == pytest.approx(0.10)
    assert reconciled.cancellation_rate == pytest.approx(2.0 / 12.0)
    assert reconciled.calibration_bias == pytest.approx(-0.07)

    # 2. Rolling-flight boundary including a +48h severely delayed flight.
    dep_t0 = brt_wall_to_utc(2025, 3, 1, 10, 0, 0)
    arr_normal = dep_t0 + timedelta(hours=2)
    arr_delayed_48h = dep_t0 + timedelta(hours=48)

    assert compute_flight_reconciliation_available_utc(
        dep_sched_utc=dep_t0,
        arr_act_utc=arr_delayed_48h,
    ) == arr_delayed_48h + timedelta(days=27)

    flights = pl.DataFrame(
        {
            "dep_sched_utc": [dep_t0, dep_t0],
            "arr_act_utc": [arr_normal, arr_delayed_48h],
            "y_sev60": [0, 1],
            "calibrated_prob": [0.02, 0.40],
        },
        schema={
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "y_sev60": pl.Int8,
            "calibrated_prob": pl.Float64,
        },
    )
    as_of_mid = dep_t0 + timedelta(days=27, hours=12)
    roll = reconcile_flights_as_of(
        flights,
        as_of_utc=as_of_mid,
        policy=policy,
        ref_positives=30,
        ref_total=1_000,
        pred_col="calibrated_prob",
    )
    assert roll.observed_flights_count == 2
    assert roll.reconciled_flights_count == 1
    assert roll.pending_label_lag_count == 1
    assert roll.prior_shift_reconciled is not None
    assert roll.prior_shift_reconciled.cur_positives == 0


@pytest.mark.unit
def test_synthetic_sbpa_and_ptb_regime_shift_governance_reports() -> None:
    """Verify SBPA (May-Oct/2024) & PTB (Mar-Jun/2025) shock, spillover & decomposition math."""
    policy = build_default_drift_monitoring_policy()
    clean_rows: list[dict[str, Any]] = []
    sched_rows: list[dict[str, Any]] = []
    seq = 0

    for year in (2023, 2024, 2025):
        for month in range(1, 13):
            dep_utc = brt_wall_to_utc(year, month, 10, 12, 0, 0)

            # Major network baseline flights (SBSP <-> SBGR, AZU).
            for k in range(20):
                seq += 1
                fk = f"AZU_{year}_{month:02d}_{seq}"
                y60 = 1 if k == 0 else 0  # 5% steady base
                clean_rows.append(
                    {
                        "flight_key": fk,
                        "airline_icao": "AZU",
                        "origin_icao": "SBSP",
                        "dest_icao": "SBGR",
                        "equipment_model": "A320",
                        "dep_sched_utc": dep_utc,
                        "arr_act_utc": dep_utc + timedelta(hours=1),
                        "y_sev60": y60,
                        "metar_missing": 0,
                    }
                )
                sched_rows.append(
                    {
                        "flight_key": fk,
                        "airline_icao": "AZU",
                        "origin_icao": "SBSP",
                        "dest_icao": "SBGR",
                        "equipment_model": "A320",
                        "dep_sched_utc": dep_utc,
                        "is_cancelled": False,
                    }
                )

            # SBPA: 10 operated/mo normally; May-Oct 2024 closed (May cancelled, Jun-Oct 0).
            if year == 2024 and 5 <= month <= 10:
                if month == 5:
                    for _ in range(8):
                        seq += 1
                        sched_rows.append(
                            {
                                "flight_key": f"SBPA_CANC_{seq}",
                                "airline_icao": "AZU",
                                "origin_icao": "SBPA",
                                "dest_icao": "SBSP",
                                "equipment_model": "A320",
                                "dep_sched_utc": dep_utc,
                                "is_cancelled": True,
                            }
                        )
                # Spillover to SBCO (Canoas) during May-Oct 2024.
                for _ in range(6):
                    seq += 1
                    fk = f"SBCO_DIV_{seq}"
                    clean_rows.append(
                        {
                            "flight_key": fk,
                            "airline_icao": "AZU",
                            "origin_icao": "SBCO",
                            "dest_icao": "SBSP",
                            "equipment_model": "A320",
                            "dep_sched_utc": dep_utc,
                            "arr_act_utc": dep_utc + timedelta(hours=2),
                            "y_sev60": 0,
                            "metar_missing": 0,
                        }
                    )
                    sched_rows.append(
                        {
                            "flight_key": fk,
                            "airline_icao": "AZU",
                            "origin_icao": "SBCO",
                            "dest_icao": "SBSP",
                            "equipment_model": "A320",
                            "dep_sched_utc": dep_utc,
                            "is_cancelled": False,
                        }
                    )
            else:
                for _ in range(10):
                    seq += 1
                    fk = f"SBPA_OP_{seq}"
                    clean_rows.append(
                        {
                            "flight_key": fk,
                            "airline_icao": "AZU",
                            "origin_icao": "SBPA",
                            "dest_icao": "SBSP",
                            "equipment_model": "A320",
                            "dep_sched_utc": dep_utc,
                            "arr_act_utc": dep_utc + timedelta(hours=2),
                            "y_sev60": 0,
                            "metar_missing": 0,
                        }
                    )
                    sched_rows.append(
                        {
                            "flight_key": fk,
                            "airline_icao": "AZU",
                            "origin_icao": "SBPA",
                            "dest_icao": "SBSP",
                            "equipment_model": "A320",
                            "dep_sched_utc": dep_utc,
                            "is_cancelled": False,
                        }
                    )

            # PTB: 5/mo (20% y_sev60) until Feb 2025; Mar 2025 cancelled; Apr-Dec 2025 = 0.
            if year < 2025 or month <= 2:
                for k in range(5):
                    seq += 1
                    fk = f"PTB_OP_{seq}"
                    clean_rows.append(
                        {
                            "flight_key": fk,
                            "airline_icao": "PTB",
                            "origin_icao": "SBRP",
                            "dest_icao": "SBSP",
                            "equipment_model": "AT76",
                            "dep_sched_utc": dep_utc,
                            "arr_act_utc": dep_utc + timedelta(hours=1),
                            "y_sev60": 1 if k == 0 else 0,
                            "metar_missing": 0,
                        }
                    )
                    sched_rows.append(
                        {
                            "flight_key": fk,
                            "airline_icao": "PTB",
                            "origin_icao": "SBRP",
                            "dest_icao": "SBSP",
                            "equipment_model": "AT76",
                            "dep_sched_utc": dep_utc,
                            "is_cancelled": False,
                        }
                    )
            elif year == 2025 and month == 3:
                for _ in range(5):
                    seq += 1
                    sched_rows.append(
                        {
                            "flight_key": f"PTB_CANC_{seq}",
                            "airline_icao": "PTB",
                            "origin_icao": "SBRP",
                            "dest_icao": "SBSP",
                            "equipment_model": "AT76",
                            "dep_sched_utc": dep_utc,
                            "is_cancelled": True,
                        }
                    )

    clean_df = pl.DataFrame(
        clean_rows,
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "equipment_model": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "arr_act_utc": pl.Datetime("us", "UTC"),
            "y_sev60": pl.Int8,
            "metar_missing": pl.Int8,
        },
    )
    sched_df = pl.DataFrame(
        sched_rows,
        schema={
            "flight_key": pl.String,
            "airline_icao": pl.String,
            "origin_icao": pl.String,
            "dest_icao": pl.String,
            "equipment_model": pl.String,
            "dep_sched_utc": pl.Datetime("us", "UTC"),
            "is_cancelled": pl.Boolean,
        },
    )

    sbpa = analyze_sbpa_closure_2024(clean_df, sched_df, policy=policy)
    assert sbpa["governance_report_only"] is True
    assert sbpa["excluded_from_replay_simulator"] is True
    assert sbpa["event_summary"]["baseline_operated_flights"] == 60
    assert sbpa["event_summary"]["event_operated_flights"] == 0
    assert sbpa["event_summary"]["operated_volume_change_pct"] == pytest.approx(-1.0)
    assert sbpa["event_summary"]["event_cancellation_rate"] == pytest.approx(1.0)
    assert sbpa["event_summary"]["shock_severity"] == "critical"
    assert sbpa["diversion_airports"]["SBCO"]["event_2024_may_oct_operated"] == 36
    assert sbpa["diversion_airports"]["SBCO"]["baseline_2023_may_oct_operated"] == 0

    ptb = analyze_ptb_suspension_2025(clean_df, sched_df, policy=policy)
    assert ptb["governance_report_only"] is True
    assert ptb["excluded_from_replay_simulator"] is True
    assert ptb["event_summary"]["baseline_operated_flights"] == 20
    assert ptb["event_summary"]["event_operated_flights"] == 0
    assert ptb["event_summary"]["h2_2025_post_revocation_operated_flights"] == 0
    assert ptb["event_summary"]["shock_severity"] == "critical"
    decomp = ptb["prior_shift_decomposition_2023_2024_vs_2025"]
    assert decomp["total_national_shift_pp"] == pytest.approx(
        decomp["ex_ptb_shift_pp"] + decomp["ptb_composition_contribution_pp"],
        abs=1e-12,
    )
    assert decomp["ptb_composition_contribution_pp"] < 0.0
