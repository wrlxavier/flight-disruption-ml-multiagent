# Model Evaluation Protocol, Metrics & Experimental Evidence

This document establishes the frozen evaluation protocol, metric definitions, and MLflow 3 tracking contract used to train, measure, calibrate, and validate models in `flight-disruption-ml-multiagent`, followed by empirical results recorded across Milestone 1 (`M1-08` through `M1-15`).

All metric definitions and governance mappings in **Section 1** are written and frozen **before** comparing candidate models (`M1-09`), fitting post-hoc calibrators (`M1-10`), tuning criticality thresholds (`M1-13`), or touching the blind 2026 holdout (`M1-14`), in strict compliance with [`MILESTONES.md`](../MILESTONES.md).

---

## 1. Evaluation Protocol, Metric Definitions & MLflow 3 Tracking Standard (`M1-08`)

### 1.1 Temporal Validation Protocol & Zero-Holdout Firewall

All offline model selection, ablation comparisons, hyperparameter choices, calibration fitting, and threshold calibration execute **exclusively** on the `2023–2025` development population (`2,270,990` clean operated flights; **`0` 2026 holdout rows accessed**), loaded strictly from the holdout-free matrices materialized by `make features` (`data/processed/`):

| Partition | BRT Scheduled Window (`dep_sched_utc`) | Role |
| --- | --- | --- |
| Initial Training | `2023-01-01 00:00` .. `2024-12-29 23:59` BRT (`1,497,642` rows) | Dual-purged Fold 1 training set and champion booster training window (`M1-12`). |
| 2024/2025 Bridge Purge | `2024-12-30 00:00` .. `2024-12-31 23:59` BRT (`3,919` rows) | Excluded from Fold 1 and the champion booster; becomes causally eligible for Folds `2..12` once cleared by each fold's dual purge. |
| Rolling-Origin Validation (`2025`) | `2025-01-01 00:00` .. `2025-12-31 23:59` BRT (`769,429` rows) | 12 expanding monthly BRT folds (`2025-01` .. `2025-12`) for model evaluation, ablation (`M1-09`), post-hoc calibration (`M1-10`), and threshold selection (`M1-13`). |
| Blind Holdout (`2026`) | `2026-01-01 00:00` .. `2026-10-31 23:59` BRT (`646,115` rows) | **Strictly inaccessible** to training and rolling-origin code (enforced by static AST rules, runtime `sys._getframe()` Holdout Firewall, and fail-closed `SplitLeakageError` checks). Evaluated exactly once in `M1-14`. |

#### Expanding Rolling-Origin Fold Invariants (`Folds 01..12`)
For each monthly validation fold $f \in \{1, \dots, 12\}$ with BRT start boundary $B_f$ (`2025-f-01 00:00 BRT`) and end boundary $E_f$:

1. **Dual-Condition Training Purge (`M1-04`):** A flight is eligible for Fold $f$'s training set if and only if **both**:
   - `TRAIN_START_UTC <= dep_sched_utc < B_f - 48h` (48-hour scheduled-departure buffer), **and**
   - `arr_act_utc <= B_f - 2h` (actual arrival completed at or before the earliest $T-2\text{ h}$ decision cutoff in Fold $f$, eliminating extreme `+2,880 min` arrival-delay tail leakage).
2. **Hindsight-Free Validation Membership:** Fold $f$'s validation set is assigned strictly by `B_f <= dep_sched_utc < E_f` (never filtered on `arr_act_utc`). The 12 folds exhaustively partition all `769,429` clean 2025 flights with zero overlap.
3. **Fold-Scoped Categorical Encoding:** Categorical vocabularies (`airline_icao`, `origin_icao`, `dest_icao`, `equipment_model`) are fitted strictly on Fold $f$'s dual-purged training split; unseen categories in Fold $f$'s validation split map deterministically to `NaN` (LightGBM native missing-category handling).
4. **Zero Validation Peeking & Fixed-Seed CPU Determinism:** CPU LightGBM (`device_type="cpu"`, `deterministic=True`, `force_col_wise=True`, fixed `num_threads > 0`, fixed `seed` propagated to `data_random_seed`, `feature_fraction_seed`, `bagging_seed`, and `drop_seed`) trains for a fixed `num_boost_round` with **no** `valid_sets` early stopping on validation folds.

---

### 1.2 Canonical Metric Definitions

All metrics are implemented in pure NumPy ([`metrics.py`](../src/flight_ml/infrastructure/evaluation/metrics.py)) and unit-tested against hand-computed values ([`test_evaluation_metrics.py`](../tests/unit/test_evaluation_metrics.py)).

#### A. Ranking & Discrimination
- **ROC-AUC (`roc_auc`):** Exact Wilcoxon–Mann–Whitney rank-sum statistic assigning average mid-ranks to tied scores. Raises `ValueError` on single-class slices.
- **PR-AUC (`pr_auc`):** Exact step-function Average Precision:
  $$\text{AP} = \sum_{k=1}^{M} (R_k - R_{k-1}) \, P_k, \qquad R_0 = 0$$
  where $k = 1, \dots, M$ indexes strictly decreasing **distinct** predicted score levels, collapsing tied scores into a single step simultaneously so constant or cold-start predictions are order-invariant and free of optimistic trapezoidal interpolation artifacts.
- **PR-AUC Lift (`pr_auc_lift`):** $\text{PR-AUC} / \bar{y}$, measuring top-of-list enrichment over the evaluation slice's positive prevalence $\bar{y}$.

#### B. Operational Triage Capacity — Precision@5% (Pooled & Per-Day Views)
At $T-2\text{ h}$, the B2B Corporate Travel Concierge operates under finite triage capacity. Both pooled and per-day views are reported on every run using `top_fraction = 0.05` (`DEFAULT_PRECISION_AT_K_FRACTION = 0.05`):

1. **Pooled Precision@5% (`precision_at_5pct_pooled`):**
   - Over an evaluation set of $N$ flights (one monthly fold or all `769,429` pooled 2025 predictions), select the top $K = \max(1, \lfloor 0.05 \cdot N \rfloor)$ flights ranked by descending predicted probability $\hat{p}_i$.
   - Exact score ties are broken deterministically in ascending lexical order of `flight_key`.
   - $\text{Precision@5\%}_{\text{pooled}} = \frac{1}{K} \sum_{i \in \text{Top-}K} y_i$.
   - Companion diagnostic: `recall_at_5pct_pooled` $= \frac{1}{N_{\text{pos}}} \sum_{i \in \text{Top-}K} y_i$ (requires $N_{\text{pos}} > 0$) and `top_k_count` $= K$.
2. **Per-Day Queue Capacity View (`precision_at_5pct_daily_*`):**
   - Flights are grouped strictly by **BRT scheduled departure calendar date** (`dep_date_brt = date(dep_sched_utc - 3h)`), a pre-cutoff operational date keeping late-evening Brazilian flights (`21:00–23:59 BRT`) on their local shift date rather than splitting them across UTC midnight.
   - For each active BRT calendar day $d \in \{1, \dots, D\}$ with $N_d \ge 1$ flights, the daily triage queue selects $K_d = \max(1, \lfloor 0.05 \cdot N_d \rfloor)$ flights (same deterministic ascending `flight_key` tie-breaking), yielding daily hit count $\text{TP}_d$ and daily precision $P@5\%_d = \text{TP}_d / K_d$.
   - **Primary per-day headline (`precision_at_5pct_daily_mean`):** unweighted mean across active BRT days, $\frac{1}{D} \sum_{d=1}^{D} P@5\%_d$ (weights each daily Concierge shift equally).
   - **Companion queue-capacity metrics:**
     - `precision_at_5pct_daily_weighted` $= \frac{\sum_{d=1}^{D} \text{TP}_d}{\sum_{d=1}^{D} K_d}$ (overall true-positive rate across all flights routed into the daily 5% queue),
     - Daily distribution quantiles and spread: `median`, `std` (population `ddof=0`), `p10`, `p90`, `min`, `max`,
     - Capacity volume diagnostics: `daily_day_count` ($D$), `daily_queue_size_mean` ($\frac{1}{D}\sum_d K_d$), `daily_total_alerts` ($\sum_d K_d$), `daily_total_hits` ($\sum_d \text{TP}_d$).
   - **Why both views are required:** Pooled Precision@5% can concentrate alerts heavily onto extreme disruption days (higher precision, bursty volume), whereas Per-Day Precision@5% enforces a fixed 5% daily triage budget across quiet and crisis days alike, measuring real daily queue quality.

#### C. Proper Scoring Rules & Brier Skill Score (BSS) Reference Forecast
- **Binary Log-Loss (`log_loss`):**
  $$\text{LogLoss} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \ln(\tilde{p}_i) + (1 - y_i) \ln(1 - \tilde{p}_i) \right], \qquad \tilde{p}_i = \operatorname{clip}(\hat{p}_i, \epsilon, 1 - \epsilon),\; \epsilon = 10^{-15}$$
- **Brier Score (`brier`):**
  $$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2$$
- **Brier Skill Score (`bss`):**
  $$\text{BSS} = 1 - \frac{\text{Brier}(\hat{p}, y)}{\text{Brier}(p_{\text{ref}}, y)}$$
  Because Brazilian aviation exhibits real prior shift (`y_sev60` dropped from `3.12%` in `2023–2024` to `2.79%` in `2025`), two explicitly distinguished reference forecasts are logged on every run:
  1. **Primary BSS — Strictly Causal Prior Training Prevalence (`bss_causal_prior`):**
     - *Within rolling-origin fold $f$ (`2025-01`..`2025-12`):* constant $p_{\text{ref}} = \bar{y}_{\text{train}, f}$, the empirical positive rate on Fold $f$'s dual-purged training set (known strictly before Fold $f$ starts; zero future information).
     - *Pooled 2025 out-of-fold evaluation:* per-row vector $p_{\text{ref}, i} = \bar{y}_{\text{train}, f(i)}$, so $\text{Brier}_{\text{ref}} = \frac{1}{N}\sum_{i=1}^{N} (\bar{y}_{\text{train}, f(i)} - y_i)^2$.
     - *Blind 2026 Holdout (`M1-14`) pre-specified causal reference:* constant $p_{\text{ref}} = \bar{y}_{\text{train}, 2023\text{–}2024}$, the empirical positive rate of the champion booster's dual-purged `2023–2024` training window (`M1-12` keeps the champion booster on `2023–2024` so `2025` stays untouched for `FrozenEstimator` calibration). In `M1-14`, the purged 2025 calibration-window prevalence $\bar{y}_{\text{cal}, 2025}$ will also be reported as a diagnostic reference alongside realized 2026 climatology.
  2. **Companion BSS — Realized Evaluation Climatology (`bss_realized`):**
     - Constant $p_{\text{ref}} = \bar{y}_{\text{eval}}$ over the evaluated slice ($\text{Brier}_{\text{ref}} = \bar{y}_{\text{eval}}(1 - \bar{y}_{\text{eval}})$). Always logged alongside `bss_causal_prior` as the strictest retrospective climatology variance baseline and for apples-to-apples comparison against `SCOPE.md` (`0.02596` / `+0.0418`).

#### D. Calibration — ECE Bin Count, Strategy, MCE & Pre-Measurement Governance (`MILESTONES.md`)
Sample-weighted Expected Calibration Error (ECE) and Maximum Calibration Error (MCE) are computed over $B$ bins from a single shared `compute_calibration_curve()` engine so scalar ECE and logged raw calibration curves never diverge:

$$\text{ECE} = \sum_{b:\, n_b > 0} \frac{n_b}{N} \, \left| \bar{p}_b - \bar{y}_b \right|, \qquad \text{MCE} = \max_{b:\, n_b > 0} \left| \bar{p}_b - \bar{y}_b \right|$$

- **Bin Count:** **`n_bins = 10`** (`DEFAULT_ECE_N_BINS = 10`; ~6,400 flights/bin per monthly fold and ~76,943 flights/bin pooled in 2025).
- **Primary Strategy (`ece_quantile_10` / `mce_quantile_10`):** `strategy = "quantile"` (equal-frequency / adaptive bins built from empirical quantiles `np.quantile(probs, np.linspace(0.0, 1.0, 11))` with duplicate quantile edges collapsed deterministically via `np.unique`; bin `0` is closed `[e_0, e_1]` and bins `b > 0` are half-open `(e_b, e_{b+1}]`).
- **Companion Strategy (`ece_uniform_10` / `mce_uniform_10`):** `strategy = "uniform"` (10 equal-width bins over `[0.0, 1.0]`: `[0.0, 0.1], (0.1, 0.2], ..., (0.9, 1.0]`).

> **Pre-Measurement Governance Mapping (`MILESTONES.md`):**
> - **`ece_quantile_10`** is designated **before any model comparison** as the **primary calibration diagnostic and calibrator-selection metric (`M1-10`)**, because at `2.79%` severe-delay prevalence equal-width `uniform` bins concentrate `>90%` of flights into the single `[0.0, 0.1]` bin and can conceal local miscalibration around operational decision thresholds $t^*$.
> - **`ece_uniform_10`** is designated **before any model comparison** as the **apples-to-apples counterpart** to the `SCOPE.md` Step 3 reference (`ECE = 0.00064`) and the `MILESTONES.md` M1 exit gate (`ECE <= 0.002`).
> - Both scalar metrics and both full bin-by-bin raw calibration curves are logged on every run.

---

### 1.3 MLflow 3 Local SQLite Tracking & Lineage Contract (No DVC)

Experiment tracking and artifact lineage use **MLflow 3** (`mlflow>=3.0,<4`) with a **local SQLite backend** (`MLFLOW_TRACKING_URI=sqlite:///mlflow.db`, aligned with `src/common/settings.py` and `.env.example`) and local file artifact root (`mlartifacts/`). **DVC is explicitly excluded** and disallowed by architectural dependency tests.

Every rolling-origin run logged via [`mlflow_tracking.py`](../src/flight_ml/infrastructure/mlops/mlflow_tracking.py) records:

| Category | Logged Keys / Artifacts |
| --- | --- |
| **Parameters** | `target_column`, `feature_step`, `feature_count`, `categorical_feature_count`, `numeric_feature_count`, `feature_registry_version`, `feature_registry_schema_hash`, `fold_count` (`12`), `departure_purge_hours` (`48`), `arrival_cutoff_hours` (`2`), `seed`, `num_threads`, `num_boost_round`, `lgbm.*` hyperparameters (when LightGBM), `metric_precision_top_fraction` (`0.05`), `metric_bss_primary_reference`, `metric_ece_n_bins` (`10`), `metric_ece_primary_strategy` (`quantile`), `metric_ece_companion_strategy` (`uniform`), `holdout_rows_accessed` (`0`). |
| **Per-Fold Metrics (`step = 1..12`)** | `fold/roc_auc`, `fold/pr_auc`, `fold/pr_auc_lift`, `fold/log_loss`, `fold/brier`, `fold/bss_causal_prior`, `fold/bss_realized`, `fold/ece_quantile_10`, `fold/mce_quantile_10`, `fold/ece_uniform_10`, `fold/mce_uniform_10`, `fold/precision_at_5pct_pooled`, `fold/recall_at_5pct_pooled`, `fold/precision_at_5pct_daily_mean`, `fold/precision_at_5pct_daily_weighted`, `fold/precision_at_5pct_daily_median`, `fold/train_rows`, `fold/val_rows`, `fold/purged_by_departure`, `fold/purged_by_arrival_tail`, `fold/train_prevalence`, `fold/val_prevalence`, `fold/train_seconds`. |
| **Pooled & Fold-Dispersion Metrics** | `pooled/*` for every metric above plus daily queue stats (`daily_std`, `daily_p10`, `daily_p90`, `daily_queue_size_mean`, `daily_day_count`, `val_rows`, `val_positives`, `val_prevalence`, `holdout_rows_accessed=0.0`), and `fold_summary/{metric}_{mean,std,min,max}`. |
| **Raw Calibration Curves (Artifacts)** | `calibration/raw_calibration_curve_pooled_quantile.json`, `calibration/raw_calibration_curve_pooled_uniform.json`, `calibration/raw_calibration_curves_per_fold.json`. |
| **Structured Evaluation Artifacts** | `evaluation/per_fold_metrics.json`, `evaluation/pooled_summary.json`. |
| **Feature List (Artifact + Tags)** | `lineage/feature_list.json` (ordered feature list, categorical/numeric breakdown, registry metadata, SHA-256) plus searchable tags `lineage.feature_registry_version`, `lineage.feature_registry_schema_hash`, `lineage.feature_list_sha256`. |
| **`data/manifest.json` Hashes (Tags + Zero-Truncation Artifact)** | Searchable tags `lineage.data_manifest_sha256`, `lineage.data_manifest_files_count`, `lineage.data_manifest_vra_sha256`, `lineage.data_manifest_metar_sha256`, `lineage.data_manifest_ourairports_sha256`, `lineage.holiday_calendar_version`, `lineage.feature_matrix_manifest_sha256`, `lineage.git_commit`, `lineage.git_dirty`, **plus** verbatim zero-truncation artifact `lineage/data_manifest_hashes.json` containing 100% of file hashes and `holiday_calendar` metadata. |

---

## 2. Ablation Ladder & Target Comparison (`M1-09` — Planned)

*To be populated in `M1-09` (`Step 0 -> Step 3` ablation ladder and `y_del15` / `y_sev45` / `y_sev60` comparison on 2025 rolling-origin validation).*

---

## 3. Probability Calibration (`M1-10` — Planned)

*To be populated in `M1-10` (raw vs. Platt vs. isotonic calibration on 2025 out-of-fold predictions using `FrozenEstimator`, evaluated strictly forward in time).*

---

## 4. Champion Training Window & Registration (`M1-12` — Planned)

*To be populated in `M1-12` (atomic model + calibrator packaging under `@challenger` / `@champion` MLflow 3 aliases, preserving the `2023–2024` booster training window so `2025` remains untouched for calibration).*

---

## 5. Criticality Decision Thresholds (`M1-13` — Planned)

*To be populated in `M1-13` ($t^* = C_{FP} / (C_{FP} + C_{FN})$ sensitivity and operational alert rates on 2025 calibrated out-of-fold predictions).*

---

## 6. Blind 2026 Holdout Evaluation (`M1-14` — Planned)

*To be populated in `M1-14` (one-shot blind evaluation of the frozen `@champion` on `Jan–Oct/2026`, with overall, monthly, airport-group, calibration-curve, and cancellation-censoring diagnostics).*

---

## 7. Historical Drift & Regime-Shift Governance (`M1-15` — Planned)

*To be populated in `M1-15` (PSI/KS, prior shift, 27-day ANAC label-lag reconciliation, `SBPA` May–Oct/2024 closure, and `PTB` Mar–Jun/2025 exit).*
