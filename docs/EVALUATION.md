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

## 2. Ablation Ladder, Target Comparison & Step 3 Selection (`M1-09`)

All candidate comparisons, target evaluations, hyperparameter checks, and feature-selection decisions below were pre-registered **before** executing `M1-09` training runs and executed **strictly on the `2023–2025` development population (`769,429` clean 2025 flights; `0` 2026 holdout rows accessed)** under the frozen Section 1 protocol.

- **Reproducible command:** `make train` (`uv run python -m flight_ml.infrastructure.evaluation.cli train`) reads the frozen selection config [`config/step3_model_config.json`](../config/step3_model_config.json), re-runs the complete `Step 0 -> Step 3` ablation ladder and `y_del15`/`y_sev45`/`y_sev60` target comparison into MLflow 3 SQLite (`experiment = "m1-09-ablation-ladder"`), and persists the deterministic aggregated governance artifact [`docs/reports/ablation_ladder_2025.json`](reports/ablation_ladder_2025.json) (zero row-level data; ready for `M4-07`'s `GET /v1/governance/summary`).

### 2.1 Ablation Ladder (`Step 0` $\to$ `Step 3`, `y_sev60`, 2025 Rolling-Origin)

Every rung is evaluated on the exact same 12 expanding monthly 2025 rolling-origin folds (`2025-01` .. `2025-12` BRT, `769,429` rows, `21,447` `y_sev60` positives = `2.7874%` prevalence) using the frozen selected Step 3 CPU LightGBM hyperparameters (`H6_high_cap_deep_conv__F0_full_77`, `seed=20261226`, `num_threads=8`, `deterministic=True`, `force_col_wise=True`, zero `valid_sets` early stopping) across Steps 1–3 so every rung delta isolates pure feature or lag-regime lift:

- **Step 0 (Non-ML Causal Baseline):** Causal route/airline historical rate without ML (`0.5 * route_sev60_rate_30d + 0.5 * airline_sev60_rate_30d`), reporting both `history_lag = 27d` (ANAC VRA publication lag) and `history_lag = 0d` (live-feed reference), logged across all 12 folds to MLflow 3 SQLite.
- **Step 1a (`step1_checkout_lag27d` — Static Checkout / VRA `27d` Lag):** The `38` Step 1 schedule, calendar, and historical features materialized honoring the 27-day ANAC VRA publication lag (`27d` history + `27d + 48h` dual-purged fold training window; no live operational feed). Persisted alongside Step 1b in [`docs/reports/ablation_ladder_2025.json`](reports/ablation_ladder_2025.json) for [`docs/SCOPE.md`](SCOPE.md) reconciliation and the `M4-07` Governance tab.
- **Step 1b (`step1_live_lag0d` — $T-2\text{ h}$ Schedule + Live History `0d` Lag):** The same `38` Step 1 features materialized with `history_lag = 0d` (`48h` dual-purged fold training window), serving as the apples-to-apples live-feed baseline for Steps 2 and 3.
- **Step 2 (`step2_network_cascade` — + $T-2\text{ h}$ Network Cascade):** `Step 1b` (`38`) + `20` strict-actual-timestamp network-cascade features (`58` features total), isolating the marginal lift from live operational propagation.
- **Step 3 (`step3_weather_metar` — + $T-2\text{ h}$ METAR Weather):** `Step 2` (`58`) + `19` backward as-of (`tolerance="2h"`) METAR weather features (`77` features total, `FEATURE_REGISTRY_V1` `v1.0.0`), isolating the marginal lift from local aviation weather.

#### Pooled 2025 Out-of-Fold Ablation Ladder (`y_sev60`, `769,429` Flights, `2.7874%` Prevalence)

| Rung (`rung_id`) | Features / Lag Regime | ROC-AUC | PR-AUC (`Lift`) | Log-Loss | Brier | BSS (`causal_prior` / `realized`) | ECE-10 (`quantile` / `uniform`) | P@5% (`pooled` / `daily BRT`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Step 0 (`27d`)** (`step0_route_airline_30d_lag27d`) | `2` rates (`27d` VRA lag, non-ML) | `0.5858` | `0.0392` (`1.41x`) | `0.12573` | `0.02706` | `+0.0019` / `+0.0014` | `0.00538` / `0.00155` | `4.77%` / `4.96%` |
| **Step 0 (`0d`)** (`step0_route_airline_30d_lag0d`) | `2` rates (`0d` live lag, non-ML) | `0.6243` | `0.0491` (`1.76x`) | `0.12377` | `0.02692` | `+0.0069` / `+0.0065` | `0.00255` / `0.00062` | `5.92%` / `5.88%` |
| **Step 1a (`27d`)** (`step1_checkout_lag27d`) | `38` Step 1 (`27d` hist + `27d+48h` purge) | `0.6532` | `0.0478` (`1.71x`) | `0.12321` | `0.02702` | `+0.0035` / `+0.0030` | `0.00415` / `0.00224` | `6.23%` / `6.08%` |
| **Step 1b (`0d`)** (`step1_live_lag0d`) | `38` Step 1 (`0d` live + `48h` purge) | `0.6758` | `0.0643` (`2.31x`) | `0.12082` | `0.02670` | `+0.0151` / `+0.0146` | `0.00196` / `0.00143` | `8.49%` / `6.73%` |
| **Step 2 (`0d`)** (`step2_network_cascade`) | `58` features (`Step 1b` + `20` network) | `0.7304` | `0.1271` (`4.56x`) | `0.11517` | `0.02580` | `+0.0481` / `+0.0477` | `0.00166` / `0.00153` | `14.29%` / `8.28%` |
| **Step 3 (`0d`)** (`step3_weather_metar`) | `77` features (`Step 2` + `19` METAR `2h`) | **`0.7441`** | **`0.1391` (`4.99x`)** | **`0.11355`** | **`0.02560`** | **`+0.0556` / `+0.0552`** | **`0.00177` / `0.00165`** | **`15.26%` / `9.15%`** |

#### Marginal Rung-to-Rung Gains (`y_sev60`, Pooled 2025)

| Transition | $\Delta\text{ROC-AUC}$ | $\Delta\text{PR-AUC}$ | $\Delta\text{Brier}$ | $\Delta\text{BSS (prior)}$ | $\Delta\text{P@5\% (pooled)}$ | $\Delta\text{P@5\% (daily BRT)}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Step 0 (0d)` vs. `Step 0 (27d)` | `+0.0386` | `+0.0099` | `-0.00014` | `+0.0051` | `+1.15 pp` | `+0.91 pp` |
| `Step 1b (live 0d)` vs. `Step 1a (checkout 27d)` | `+0.0226` | `+0.0165` | `-0.00032` | `+0.0116` | `+2.26 pp` | `+0.65 pp` |
| **`Step 2 (network cascade)` vs. `Step 1b (live 0d)`** | **`+0.0546`** | **`+0.0628`** | **`-0.00090`** | **`+0.0331`** | **`+5.79 pp`** | **`+1.55 pp`** |
| **`Step 3 (METAR weather)` vs. `Step 2 (network)`** | **`+0.0137`** | **`+0.0120`** | **`-0.00020`** | **`+0.0075`** | **`+0.97 pp`** | **`+0.87 pp`** |
| **`Step 3 (T-2h)` vs. `Step 1a (checkout 27d)`** | **`+0.0909`** | **`+0.0913`** | **`-0.00141`** | **`+0.0521`** | **`+9.03 pp`** | **`+3.07 pp`** |

#### Reconciliation of Step 1 Against [`docs/SCOPE.md`](SCOPE.md) (`ROC-AUC 0.6387`, `P@5% 5.92%`, `BSS -0.0082`)
- **Untuned Step 1 under full 27-day ANAC VRA lag (`M1-05` `step1_regime_c_full_vra_lag27d`, `lr=0.05, r=200, L=31, min_leaf=50, lambda_l2=0.0`):** measured **`ROC-AUC = 0.6504`**, **`Precision@5% (pooled) = 5.94%`**, and **`BSS (causal_prior) = -0.0061`** (**`BSS (realized) = -0.0066`**) — directly reproducing `SCOPE.md`'s static-checkout `BSS < 0` failure (`-0.0082`) and near-6% top-ventile precision (`5.92%`). The modest `+0.0117` ROC-AUC edge over v1 (`0.6387`) stems from v2.2's enriched Step 1 features (sub-hour cyclical `dep_tod`, leap-year `doy`, Brazilian holiday/bridge features, 48h-buffered cancellation rates, stationary 30d counts, and Empirical-Bayes smoothing).
- **Regularized Step 1a under the apples-to-apples `H6` ladder config (`step1_checkout_lag27d`, `lambda_l2=15.0`, `min_data_in_leaf=200`, `bagging_fraction=0.8`):** heavy L2/bagging regularization trims leave-variance across the 2024$\to$2025 prior shift (`3.12%` $\to$ `2.79%`), moving pooled `BSS` from `-0.0061` to a near-zero **`+0.0035`** (`+0.0030` realized), while **`3/12` monthly folds remain negative under causal-prior BSS** (`2025-01`: `-0.0492`, `2025-07`: `-0.0070`, `2025-08`: `-0.0024`) and **`4/12` months remain negative under realized-climatology BSS** (adding `2025-12`: `-0.0039`). Even with heavy regularization, `step1_checkout_lag27d` delivers `PR-AUC = 0.0478` (below non-ML `Step 0 (0d)` at `0.0491`), fails M1 raw calibration (`ECE uniform-10 = 0.00224 > 0.002`), and trails Step 3 by **`-0.0909` ROC-AUC**, **`-9.03 pp` Precision@5%**, and **`15.9x` lower BSS** — confirming why static Checkout prediction is discarded in favor of $T-2\text{ h}$ inference.

#### Comparison of Selected Step 3 Against [`docs/SCOPE.md`](SCOPE.md) & [`MILESTONES.md`](../MILESTONES.md)

| Metric (`y_sev60`, Pooled 2025 OOF) | `SCOPE.md` v1 Reference (`55` feat.) | `MILESTONES.md` M1 Gate | `M1-09` Selected Step 3 (`H6`, `77` feat.) | Delta vs. `SCOPE.md` | Gate Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| **ROC-AUC** | `0.7213` | `>= 0.715` | **`0.7441`** | `+0.0228` | **PASS** |
| **PR-AUC** | `0.1149` | `>= 0.110` | **`0.1391`** | `+0.0242` | **PASS** |
| **PR-AUC Lift** (over `2.7874%` prevalence) | `4.12x` *(over `2.79%`)* | — | **`4.99x`** | `+0.87x` | — |
| **Brier Score** | `0.02596` | `<= 0.0262` | **`0.02560`** | `-0.00036` | **PASS** |
| **BSS (`causal_prior` / `realized`)** | `+0.0418` | `>= +0.035` | **`+0.0556`** / **`+0.0552`** | `+0.0138` / `+0.0134` | **PASS** |
| **ECE-10 (`uniform` — M1 gate counterpart)** | `0.00064` | `<= 0.002` | **`0.00165`** | `+0.00101` | **PASS** |
| **ECE-10 (`quantile` — primary diagnostic)** | — | *Primary for `M1-10`* | **`0.00177`** | — | — |
| **Precision@5% (`pooled` — M1 gate counterpart)** | `13.59%` | `>= 13.0%` | **`15.26%`** (`Recall@5% = 27.37%`) | `+1.67 pp` | **PASS** |
| **Precision@5% (`daily BRT` mean / weighted)** | — | *Queue-capacity view* | **`9.15%`** / **`9.22%`** | — | — |

- **Source of the v2.2 gain over the `55`-feature v1 reference:** Decomposed cleanly by our ablation ladder and Stage 2 subset checks: (1) audited METAR fixes (`'VV '` whitespace strip + cloud layers `1..4` + WMO thunderstorm/precip regexes) plus symmetric **destination METAR** (`+0.0040` ROC-AUC / `+0.0027` PR-AUC isolated directly by `F0_full_77` vs. `F1_origin_weather_only`), (2) five-channel actual-timestamp network propagation (`Step 1b -> Step 2`: `+0.0546` ROC-AUC, `+0.0628` PR-AUC, `+5.79 pp` P@5%), (3) live `0d` rolling historical rates (`Step 1a -> Step 1b`: `+0.0226` ROC-AUC), and (4) regularized shrinkage (`H6` vs. `H0`: `+0.0032` ROC-AUC, `+0.0028` PR-AUC, `-0.00036` LogLoss).
- **Honest ECE disclosure:** Selected Step 3 passes the M1 raw-calibration gate (`ECE uniform-10 = 0.00165 <= 0.002`), while sitting higher than the v1 reference (`0.00064`) primarily because strong `H6` L2/bagging regularization leaves a `-0.00919` conservative under-prediction gap in the highest-risk quantile decile (`mean_p = 0.09784` vs. empirical `0.10703`, Deciles 0–8 all within `|gap| <= 0.00212`). Post-hoc walk-forward calibration (`M1-10`) directly targets this top-decile gap.

#### Per-Fold Dispersion Across the Ablation Ladder (`12` Monthly 2025 Folds: `mean ± std [min .. max]`)

| Rung | Fold ROC-AUC | Fold PR-AUC | Fold BSS (`causal_prior`) | Fold P@5% (`pooled`) | Fold P@5% (`daily BRT`) |
| --- | --- | --- | --- | --- | --- |
| `step0_route_airline_30d_lag27d` | `0.5867 ± 0.0329 [0.5291 .. 0.6426]` | `0.0408 ± 0.0120 [0.0238 .. 0.0665]` | `+0.0029 ± 0.0058 [-0.0127 .. +0.0087]` | `4.94% ± 1.35%` | `4.95% ± 1.39%` |
| `step0_route_airline_30d_lag0d` | `0.5849 ± 0.0536 [0.4424 .. 0.6578]` | `0.0446 ± 0.0159 [0.0277 .. 0.0930]` | `+0.0072 ± 0.0049 [+0.0027 .. +0.0209]` | `5.43% ± 2.07%` | `5.86% ± 2.13%` |
| `step1_checkout_lag27d` | `0.6456 ± 0.0272 [0.5924 .. 0.6911]` | `0.0497 ± 0.0234 [0.0260 .. 0.1123]` | `+0.0021 ± 0.0170 [-0.0492 .. +0.0197]` | `6.41% ± 3.28%` | `6.07% ± 2.91%` |
| `step1_live_lag0d` | `0.6545 ± 0.0235 [0.6115 .. 0.6961]` | `0.0570 ± 0.0270 [0.0351 .. 0.1177]` | `+0.0123 ± 0.0093 [+0.0035 .. +0.0318]` | `7.05% ± 3.41%` | `6.72% ± 3.09%` |
| `step2_network_cascade` | `0.7078 ± 0.0316 [0.6714 .. 0.7902]` | `0.0991 ± 0.0690 [0.0486 .. 0.2981]` | `+0.0359 ± 0.0342 [+0.0151 .. +0.1354]` | `12.32% ± 8.13%` | `8.26% ± 3.87%` |
| **`step3_weather_metar`** | **`0.7219 ± 0.0296 [0.6795 .. 0.7971]`** | **`0.1094 ± 0.0693 [0.0494 .. 0.3061]`** | **`+0.0428 ± 0.0362 [+0.0206 .. +0.1464]`** | **`13.43% ± 8.43%`** | **`9.14% ± 4.02%`** |

#### Selected Step 3 Per-Fold Breakdown (`2025-01` .. `2025-12` BRT, `y_sev60`)

| Fold | Train Rows | Val Rows | Val Prev. | ROC-AUC | PR-AUC (`Lift`) | Brier | BSS (`prior` / `real.`) | ECE-10 (`Q` / `U`) | P@5% (`pooled` / `daily`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2025-01` | `1,497,642` | `67,480` | `2.74%` | `0.7183` | `0.0791` (`2.89x`) | `0.02608` | `+0.0231` / `+0.0226` | `0.00190` / `0.00238` | `10.49%` / `9.03%` |
| `2025-02` | `1,564,590` | `58,973` | `3.85%` | `0.7312` | `0.1458` (`3.79x`) | `0.03524` | `+0.0494` / `+0.0480` | `0.00696` / `0.00695` | `18.15%` / `15.59%` |
| `2025-03` | `1,623,558` | `62,760` | `2.22%` | `0.7023` | `0.0659` (`2.97x`) | `0.02135` | `+0.0206` / `+0.0169` | `0.00156` / `0.00185` | `8.60%` / `7.37%` |
| `2025-04` | `1,686,616` | `62,208` | `2.71%` | `0.7108` | `0.0757` (`2.79x`) | `0.02582` | `+0.0212` / `+0.0207` | `0.00362` / `0.00245` | `10.26%` / `8.16%` |
| `2025-05` | `1,748,578` | `64,591` | `2.25%` | `0.7245` | `0.0718` (`3.20x`) | `0.02148` | `+0.0250` / `+0.0219` | `0.00288` / `0.00258` | `9.01%` / `7.06%` |
| `2025-06` | `1,813,564` | `63,000` | `2.20%` | `0.7053` | `0.0836` (`3.79x`) | `0.02096` | `+0.0313` / `+0.0280` | `0.00293` / `0.00241` | `11.11%` / `8.30%` |
| `2025-07` | `1,876,233` | `66,591` | `2.42%` | `0.7340` | `0.1053` (`4.35x`) | `0.02266` | `+0.0416` / `+0.0401` | `0.00166` / `0.00099` | `13.52%` / `9.40%` |
| `2025-08` | `1,942,795` | `65,296` | `1.66%` | `0.6795` | `0.0494` (`2.97x`) | `0.01613` | `+0.0229` / `+0.0121` | `0.00200` / `0.00163` | `6.34%` / `5.27%` |
| `2025-09` | `2,008,611` | `63,938` | `2.25%` | `0.7566` | `0.1829` (`8.13x`) | `0.02012` | `+0.0868` / `+0.0847` | `0.00307` / `0.00195` | `15.86%` / `6.43%` |
| `2025-10` | `2,072,129` | `66,131` | `2.26%` | `0.6985` | `0.0730` (`3.22x`) | `0.02165` | `+0.0233` / `+0.0213` | `0.00196` / `0.00129` | `9.07%` / `6.62%` |
| `2025-11` | `2,138,224` | `62,134` | `2.53%` | `0.7050` | `0.0744` (`2.94x`) | `0.02417` | `+0.0222` / `+0.0216` | `0.00133` / `0.00114` | `9.43%` / `7.56%` |
| `2025-12` | `2,200,623` | `66,327` | `6.33%` | `0.7971` | `0.3061` (`4.83x`) | `0.05164` | `+0.1464` / `+0.1295` | `0.00894` / `0.00871` | `39.35%` / `19.46%` |

### 2.2 Target Comparison (`y_del15`, `y_sev45`, `y_sev60`)

Evaluated under the identical 12-fold 2025 rolling-origin protocol using the selected Step 3 configuration (`H6_high_cap_deep_conv__F0_full_77`, `77` features, `769,429` clean 2025 flights; `0` 2026 holdout rows):

#### Target Comparison Results (Step 3 Selected Config, 2025 Rolling-Origin)

| Target | Definition | 2025 Prevalence (`Positives`) | $P(\text{arr\_delay\_min} \ge 120 \mid y = 1)$ | ROC-AUC (`Fold Mean ± Std`) | PR-AUC (`Lift`) | Brier | BSS (`causal_prior` / `realized`) | ECE-10 (`quantile` / `uniform`) | P@5% (`pooled` / `daily BRT`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `y_del15` | `arr_delay_min > 15` | `14.17%` (`109,042`) | `6.29%` (`6,864`) | `0.7349` (`0.7222 ± 0.0178`) | `0.3617` (`2.55x`) | `0.10777` | `+0.1174` / `+0.1140` | `0.00481` / `0.00484` | `51.19%` / `36.75%` |
| `y_sev45` | `arr_delay_min > 45` | `4.22%` (`32,486`) | `21.13%` (`6,864`) | `0.7428` (`0.7216 ± 0.0253`) | `0.1813` (`4.29x`) | `0.03765` | `+0.0697` / `+0.0689` | `0.00215` / `0.00199` | `21.71%` / `12.94%` |
| **`y_sev60`** | **`arr_delay_min > 60`** *(primary)* | **`2.79%` (`21,447`)** | **`32.00%` (`6,864`)** | **`0.7441` (`0.7219 ± 0.0296`)** | **`0.1391` (`4.99x`)** | **`0.02560`** | **`+0.0556` / `+0.0552`** | **`0.00177` / `0.00165`** | **`15.26%` / `9.15%`** |

- **Empirical rationale confirmed (`docs/SCOPE.md` Section 1):** In clean 2025 operated flights, **`51.49%`** of `y_del15` positives (`56,147 / 109,042`; `51.79%` over 2023–2025) land in `[16, 31]` min — operational noise with zero ANAC Resolution 400/813 trigger and only a `6.29%` chance of reaching $\ge 120\text{ min}$. By contrast, `y_sev60` exactly reproduces `SCOPE.md`'s **`2.79%`** prevalence and **`32.00%`** conditional $\ge 120\text{ min}$ escalation rate (vs. **`21.13%`** for `y_sev45`), while achieving the highest discrimination (`ROC-AUC = 0.7441`), strongest top-of-list concentration (**`4.99x` PR-AUC lift** vs. `4.29x` and `2.55x`), and lowest raw calibration error (`ECE Q10 = 0.00177`, `U10 = 0.00165`).

### 2.3 Lean, Hypothesis-Driven Tuning & Feature-Selection Results (2025 Only)

1. **Pre-registered hyperparameter budget (`7` CPU LightGBM configs, `m1-09-step3-selection`, `seed=20261226`, `num_threads=8`, zero `valid_sets` early stopping):**
   - Evaluated `H0_default` (`M1-08` reference) through `H6_high_cap_deep_conv` on full `FEATURE_REGISTRY_V1` (`77` features, `2025` OOF `y_sev60`).
2. **Pre-registered feature-subset contract (`4` candidates strictly via `RollingOriginConfig.feature_columns`):**
   - Evaluated `F0_full_77`, `F1_origin_weather_only` (dropping `9` `dest_*` METAR cols), `F2_no_cancel_history` (dropping `4` `*_cancel_rate_*` cols), and `F3_pruned_low_gain` (dropping `12` features with mean normalized in-fold gain `< 0.1%`, preserving `ContextSnapshot` columns `metar_missing` and `route_cancel_rate_30d`) on winning hyperparameters `H6_high_cap_deep_conv` without touching `point_in_time.py` serving fast paths.
3. **Pre-registered 2025 selection rule:**
   - Hard eligibility filter: all `MILESTONES.md` M1 Step 3 gates (`PR-AUC >= 0.110`, `ROC-AUC >= 0.715`, `Brier <= 0.0262`, `BSS >= +0.035`, `ECE uniform-10 <= 0.002`, `Precision@5% pooled >= 0.130`).
   - Primary objective (`H0`–`H6`): lowest pooled 2025 `log_loss` subject to non-inferior `brier` (`<= best + 1e-5`) and `pr_auc` (`>= H0_default`), tie-breaking on `brier` then `ece_quantile_10`.
   - Parsimony rule (`F0`–`F3`): retain `F0_full_77` (`v1.0.0`) unless a pruned subset strictly improves `log_loss` without degrading `brier`, `pr_auc`, or `ece_quantile_10`, or achieves parity (`delta_log_loss <= +5e-5`, `delta_brier <= +1e-5`, `delta_pr_auc >= -5e-4`) with $\ge 10\%$ fewer features.

#### Candidate Tuning & Feature-Selection Summary (`2025` OOF `y_sev60`, `0` Holdout Rows)

| Candidate ID | Feature Set / Registry | Key Hyperparameters (`lr`, `rounds`, `leaves`, `min_leaf`, reg.) | ROC-AUC | PR-AUC | Log-Loss | Brier | BSS (`prior`) | ECE-10 (`Q` / `U`) | P@5% (`pooled` / `daily`) | Selection Decision |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `H0_default` | `77` (`v1.0.0`) | `0.05`, `200`, `31`, `50`, `l2=0`, `ff=1.0` | `0.7409` | `0.1363` | `0.11391` | `0.02564` | `+0.0543` | `0.00181` / `0.00135` | `15.05%` / `8.92%` | Baseline (PASS) |
| `H1_more_rounds` | `77` (`v1.0.0`) | `0.05`, `400`, `31`, `50`, `l2=0`, `ff=1.0` | `0.7397` | `0.1363` | `0.11392` | `0.02563` | `+0.0547` | `0.00129` / `0.00108` | `15.05%` / `8.93%` | Rejected (unreg. overfit) |
| `H2_slow_shrinkage` | `77` (`v1.0.0`) | `0.03`, `500`, `31`, `100`, `l2=5`, `ff=0.8` | `0.7425` | `0.1386` | `0.11369` | `0.02561` | `+0.0553` | `0.00180` / `0.00144` | `15.31%` / `9.05%` | Runner-up (PASS) |
| `H3_higher_capacity_reg` | `77` (`v1.0.0`) | `0.04`, `350`, `63`, `150`, `l2=10`, `ff=0.8` | `0.7424` | `0.1375` | `0.11372` | `0.02562` | `+0.0548` | `0.00168` / `0.00150` | `15.22%` / `9.17%` | Rejected (higher LL) |
| `H4_conservative_reg` | `77` (`v1.0.0`) | `0.04`, `350`, `31`, `200`, `l2=20`, `ff=0.7`, `bf=0.8` | `0.7430` | `0.1381` | `0.11367` | `0.02562` | `+0.0550` | `0.00171` / `0.00147` | `15.22%` / `9.12%` | Rejected (higher LL) |
| `H5_compact_shallow` | `77` (`v1.0.0`) | `0.05`, `400`, `15`, `100`, `l2=5`, `ff=0.8` | `0.7411` | `0.1360` | `0.11391` | `0.02564` | `+0.0541` | `0.00185` / `0.00136` | `15.09%` / `8.98%` | Rejected (lower cap.) |
| **`H6_high_cap_deep_conv`** | **`77` (`v1.0.0`)** | **`0.03`, `500`, `63`, `200`, `l2=15`, `ff=0.75`, `bf=0.8`** | **`0.7441`** | **`0.1391`** | **`0.11355`** | **`0.02560`** | **`+0.0556`** | **`0.00177` / `0.00165`** | **`15.26%` / `9.15%`** | **SELECTED (Stage 1)** |
| `F1_origin_weather_only` | `68` (no `dest_*` METAR) | `H6` hyperparams | `0.7401` | `0.1364` | `0.11397` | `0.02565` | `+0.0538` | `0.00175` / `0.00162` | `15.03%` / `9.02%` | Rejected (`-0.0040` ROC) |
| `F2_no_cancel_history` | `73` (no cancel rates) | `H6` hyperparams | `0.7442` | `0.1390` | `0.11356` | `0.02561` | `+0.0554` | `0.00200` / `0.00181` | `15.24%` / `9.09%` | Rejected (worse ECE/LL) |
| `F3_pruned_low_gain` | `65` (gain `>= 0.1%`) | `H6` hyperparams | `0.7440` | `0.1387` | `0.11360` | `0.02562` | `+0.0551` | `0.00197` / `0.00183` | `15.26%` / `9.11%` | Rejected (worse Brier/LL) |

- **Final `M1-09` Selection Outcome:** Frozen in [`config/step3_model_config.json`](../config/step3_model_config.json) as **`H6_high_cap_deep_conv__F0_full_77`** retaining full **`FEATURE_REGISTRY_V1` (`v1.0.0`, `77` features)** — no registry version bump (`v1.1.0`) was required. Dropping destination METAR (`F1`) caused a sharp `-0.0040` ROC-AUC / `-0.0027` PR-AUC / `+0.00042` Log-Loss regression, empirically validating v2.2's symmetric origin + destination weather design.

---

## 3. Probability Calibration Protocol & Selection Rule (`M1-10` — Pre-Registered)

All calibration comparisons are pre-registered **before** inspecting calibrated 2025 metrics and execute strictly on the 2025 out-of-fold predictions of the `M1-09` selected model (`0` 2026 holdout rows accessed).

### 3.1 Strictly Forward-in-Time Walk-Forward Protocol within 2025

Candidate calibration methods — **raw (identity)**, **Platt scaling (sigmoid)**, and **isotonic regression** (wrapped in `FrozenEstimator` whenever scikit-learn is used; `cv="prefit"` is strictly forbidden) — are evaluated via an **expanding monthly walk-forward protocol within 2025**:

- For each evaluated 2025 month $f$ with BRT start boundary $B_f$, each calibrator is fitted **strictly on earlier dual-purged 2025 OOF predictions** (`dep_sched_utc < B_f - 48h` and `arr_act_utc <= B_f - 2h`, strictly from folds `< f`) and evaluated out-of-sample on Fold $f$.
- Both **pooled forward-evaluated metrics** across all evaluated 2025 folds and **per-fold dispersion** (`mean`, `std`, `min`, `max`) are logged so that a single high-prevalence seasonal month (`2025-12` at `6.33%`, vs. `1.66%–3.85%` in `2025-01..11`) cannot dominate a single static split.

### 3.2 Frozen Pre-Comparison Selection Rule

1. **Hard eligibility gates (mandatory):**
   - Calibrated probabilities MUST lie strictly within `[0.0, 1.0]` with zero `NaN`/`±inf` values.
   - The calibration map MUST be **monotonic non-decreasing** in raw model score ($\hat{s}_i \le \hat{s}_j \implies \hat{p}_{\text{cal}, i} \le \hat{p}_{\text{cal}, j}$).
2. **Primary metric & tie-breakers:**
   - **Primary selection metric:** forward-evaluated **`ece_quantile_10`** (lowest wins).
   - **Tie-breakers:** forward-evaluated **`brier`** first, then **`log_loss`**.
   - **Companion diagnostics (always logged):** forward-evaluated **`ece_uniform_10`**, `mce_quantile_10`, `mce_uniform_10`, and full reliability curves (pooled and per-fold).
3. **Honest fallback rule:** If neither Platt (sigmoid) nor isotonic improves forward-evaluated **`ece_quantile_10`** over raw scores without degrading **`brier`**, the result is documented honestly below and an **identity calibrator** is selected so the atomic `model + calibrator` serving contract (`M1-12`) holds unchanged.

#### Walk-Forward 2025 Calibration Comparison (`2025-02` .. `2025-12` BRT, `11` Folds, `701,949` Flights, `334` Active BRT Days, `0` Holdout Rows)

- **Reproducible command:** `make calibrate` (`uv run python -m flight_ml.infrastructure.evaluation.cli calibrate`) evaluates Raw (Identity), Platt (Sigmoid), and Isotonic via `CalibratedClassifierCV(FrozenEstimator(RawScorePassthroughClassifier()), cv=2)` directly on `raw_score` (log-odds margin via `decision_function`, zero `cv="prefit"`), logs all 3 runs across Folds `02..12` to MLflow 3 SQLite (`experiment = "m1-10-calibration"`), persists the deterministic governance report [`docs/reports/calibration_2025.json`](reports/calibration_2025.json) (zero row-level data), freezes [`config/calibration_config.json`](../config/calibration_config.json) for `M1-12`, and writes strictly forward-evaluated Folds `02..12` calibrated OOF predictions (`data/processed/oof_step3_calibrated_2025.parquet`) for `M1-13`.
- **Fold `01` (`2025-01`, `67,480` rows):** serves exclusively as the initial dual-purged calibration fit window (`63,029` rows after 48 h purge) for Fold `02` (`2025-02`) and is never mixed into evaluated metrics or `M1-13` handoff predictions.

| Method | Forward `ece_quantile_10` (Pooled / Fold Mean ± Std) | Forward `ece_uniform_10` (Pooled) | Forward `brier` | Forward `log_loss` | Hard Gates (`[0, 1]` & Monotonic) | Selection Outcome |
| --- | ---: | ---: | ---: | ---: | :---: | --- |
| **Raw (Identity)** | `0.00181` (`0.00336 ± 0.00231`) | `0.00169` | `0.02556` (`0.025557`) | `0.11321` | **PASS** | Baseline (Raw) |
| **Platt (Sigmoid)** | **`0.00110`** (`0.00340 ± 0.00187`) | **`0.00129`** | **`0.02555` (`0.025554`)** | `0.11322` | **PASS** | **SELECTED** |
| **Isotonic** | `0.00139` (`0.00367 ± 0.00190`) | `0.00124` | `0.02557` (`0.025572`) | `0.11353` | **PASS** | Rejected (Degraded Brier) |

#### Companion Ranking, Ex-December (`2025-02..2025-11`), and Tail/Discretization Diagnostics

| Method | `BSS (causal_prior / realized)` | `ROC-AUC` | `PR-AUC (Lift)` | `P@5% (pooled / daily BRT)` | Ex-Dec `ECE(Q10)` / `Brier` (`10` Folds, `635,622` rows) | Unique Probs (`zeros` / `ones`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw (Identity)** | `+0.0586` / `+0.0582` | `0.7464` | `0.1445` (`5.18x`) | `15.73%` / `9.16%` | `0.00110` / `0.02284` | `701,907` (`0` / `0`) |
| **Platt (Sigmoid)** | **`+0.0588`** / **`+0.0584`** | `0.7462` | `0.1436` (`5.15x`) | **`15.76%`** / `9.16%` | **`0.00086`** / `0.02285` | `701,907` (`0` / `0`) |
| **Isotonic** | `+0.0581` / `+0.0577` | `0.7454` | `0.1410` (`5.05x`) | `15.63%` / `9.12%` | `0.00093` / `0.02287` | `1,029` (`745` / `10`) |

#### Side-by-Side Pooled Forward Quantile-10 Reliability Curves (`701,949` Flights)

| Decile | Raw (`mean_p` / `emp_y` / `gap`) | Platt (`mean_p` / `emp_y` / `gap`) | Isotonic (`mean_p` / `emp_y` / `gap`) |
| ---: | ---: | ---: | ---: |
| `0` | `0.00575` / `0.00513` (`+0.00062`) | `0.00634` / `0.00499` (`+0.00136`) | `0.00534` / `0.00553` (`-0.00019`) |
| `1` | `0.00845` / `0.00859` (`-0.00014`) | `0.00926` / `0.00845` (`+0.00082`) | `0.00824` / `0.00867` (`-0.00043`) |
| `2` | `0.01066` / `0.01101` (`-0.00035`) | `0.01165` / `0.01174` (`-0.00009`) | `0.01118` / `0.01088` (`+0.00030`) |
| `3` | `0.01292` / `0.01405` (`-0.00113`) | `0.01406` / `0.01346` (`+0.00060`) | `0.01405` / `0.01417` (`-0.00012`) |
| `4` | `0.01549` / `0.01617` (`-0.00068`) | `0.01681` / `0.01657` (`+0.00024`) | `0.01664` / `0.01608` (`+0.00056`) |
| `5` | `0.01863` / `0.01972` (`-0.00108`) | `0.02017` / `0.01930` (`+0.00087`) | `0.02080` / `0.02006` (`+0.00074`) |
| `6` | `0.02273` / `0.02382` (`-0.00108`) | `0.02455` / `0.02418` (`+0.00037`) | `0.02550` / `0.02462` (`+0.00088`) |
| `7` | `0.02874` / `0.03096` (`-0.00221`) | `0.03095` / `0.03087` (`+0.00008`) | `0.03159` / `0.02990` (`+0.00169`) |
| `8` | `0.03974` / `0.04046` (`-0.00071`) | `0.04256` / `0.04069` (`+0.00188`) | `0.04419` / `0.04092` (`+0.00328`) |
| **`9`** | **`0.09916` / `0.10927` (`-0.01011`)** | **`0.10420` / `0.10893` (`-0.00472`)** | **`0.10389` / `0.10966` (`-0.00576`)** |

- **Selection Decision (`M1-10`):** Under the pre-registered Section 3.2 rule, **Platt scaling (`platt`) is selected** and frozen in [`config/calibration_config.json`](../config/calibration_config.json) (`fallback_to_identity = false`):
  - **Primary & Brier non-degradation:** Platt passed every `[0, 1]` and monotonicity hard gate across all 11 forward folds (analytical `platt_a <= 0` and dense-grid verification; max `sklearn` parity diff `1.11e-16`), reduced pooled forward `ece_quantile_10` by **`-0.00071` (`-39.2%`, `0.00181 -> 0.00110`)** and `ece_uniform_10` (`0.00169 -> 0.00129`), cut the top-decile `H6` under-prediction gap more than in half (`-0.01011 -> -0.00472`; `MCE quantile-10` `0.01011 -> 0.00472`), and improved pooled `brier` (`0.025557 -> 0.025554`, `BSS causal_prior` `+0.0586 -> +0.0588`).
  - **Why Isotonic was rejected:** Isotonic reduced `ece_quantile_10` (`0.00139`) less than Platt, **degraded `brier`** (`0.025572 > 0.025557`, failing the Section 3.2 non-degradation gate), degraded `log_loss` (`0.11353` vs. `0.11321`), and collapsed continuous probabilities into `1,029` discrete steps with **`745` exact `0.0`s and `10` exact `1.0`s** (undesirable for cost-threshold gating $t^*$).
  - **Honest per-fold dispersion & ex-December disclosure:** On the 10-month ex-December slice (`2025-02..2025-11`, `635,622` flights), Platt still outperforms both Raw (`0.00086` vs. `0.00110`) and Isotonic (`0.00093`), confirming the calibration gain is not an artifact of `2025-12`'s `6.33%` surge. Across individual months, Platt lowers worst-month error (`max ECE_Q10`: `0.00894 -> 0.00711`) and tightens fold spread (`std`: `0.00231 -> 0.00187`), while unweighted fold-mean `ECE_Q10` stays flat (`0.00340` vs. Raw `0.00336`) because expanding-window Platt slightly over-predicts during temporary low-prevalence troughs (`2025-06` at `2.20%`, `2025-08` at `1.66%`). Per Section 4, `M1-12` will fit the `@champion` Platt calibrator via `FrozenEstimator` specifically on the `2023–2024` champion booster's OOS predictions over the boundary-purged 2025 split (`765,274` rows; `0` arrivals in 2026).

### 3.3 Local Explainability (Native C++ TreeSHAP) & Interpretability Semantics (`M1-11`)

Every tactical prediction is explained locally with its **top-3 drivers** computed via LightGBM's native C++ TreeSHAP engine (`booster.predict(..., pred_contrib=True, num_threads=1)` in [`src/flight_ml/infrastructure/ml/treeshap.py`](../src/flight_ml/infrastructure/ml/treeshap.py)). No external `shap` library is installed or imported in the serving path (enforced by AST and lockfile architectural tests).

- **Driver contract:** Each driver returns `feature_name`, original domain `feature_value` (never internal integer category codes or `NaN`), signed `direction` (`increases_risk`, `decreases_risk`, or `neutral`), log-odds `contribution`, and human-readable `label` from `FEATURE_REGISTRY_V1.treeshap_label()`. Drivers are ranked deterministically by `(-abs(contribution), -contribution, feature_name)`.
- **Exact additivity:** Across every flight $i$, $\text{base\_value}_i + \sum_{j=1}^{77} \phi_{i, j} = \text{raw\_score}_i$. Verified across `1,000` sampled 2025 flights on the `H6` Step 3 booster (`max_abs_error = 1.954e-14`, `mean_abs_error = 5.051e-15`, tolerance `1.0e-09`).
- **Mandatory interpretation limits (uncalibrated log-odds & non-causality):**
  1. **Uncalibrated log-odds, not calibrated probability:** TreeSHAP contributions decompose the tree ensemble's **uncalibrated log-odds score** (`raw_score`), **not** the post-hoc Platt-calibrated probability $P_{\text{calibrated}} = \sigma(-(a \cdot \text{raw\_score} + b))$. Individual feature contributions cannot be summed to equal $P_{\text{calibrated}}$ or interpreted as additive percentage-point probability deltas.
  2. **Associations, not causes:** Contributions measure statistical associations learned by the LightGBM trees from historical flight patterns, **not** proven physical causation. Downstream Layer 3 agents (`Operational Triage Agent`) and UI copy must frame drivers as associated risk indicators rather than confirmed physical root causes.
- **1-thread CPU latency evidence:** Measured on `AMD Ryzen 5 5600H` (`num_threads=1`, `N = 1,000` flights, `0` holdout rows): `0.116 ms` P95 without contributions vs. `8.337 ms` P95 with `pred_contrib=True` (`8.950 ms` P95 end-to-end with encoding, top-3 driver assembly, and Platt calibration), passing the `< 25 ms` SLO. Full percentile tables and hardware metadata are recorded in [`docs/PERFORMANCE.md`](PERFORMANCE.md#1-native-lightgbm-c-treeshap-1-thread-latency-benchmark-m1-11) and [`docs/reports/treeshap_benchmark_m1_11.json`](reports/treeshap_benchmark_m1_11.json).

---

## 4. Champion Training Window, Calibrator Boundary & MLflow 3 Registration (`M1-12`)

To eliminate both distribution mismatch and `2025/2026` boundary leakage before the one-shot blind 2026 holdout evaluation (`M1-14`), `M1-12` enforces a strict separation between the **`M1-10` calibration-method selection study** and the **`@champion` calibrator fit**:

1. **Method selection (`M1-10`) vs. Champion fitting (`M1-12`):** `M1-10` uses the 12-fold rolling-origin 2025 OOF predictions (generated by 12 progressively larger expanding boosters) solely to choose **which calibration method** (identity, Platt/sigmoid, or isotonic) generalizes best forward in time. That rolling-origin calibrator is **never** reused in the `@champion` artifact.
2. **Recorded Decision — Keep Champion Booster on `2023–2024` (`48 h` + arrival dual-purged) so `2025` Remains Untouched for `FrozenEstimator` Calibration:**
   - Rather than retraining the champion LightGBM booster on `2023–2025` (which would contaminate `2025` with in-sample tree fits and leave no clean out-of-sample post-2024 window to fit `FrozenEstimator` without touching the blind `2026` holdout), the `@champion` LightGBM booster (`H6_high_cap_deep_conv__F0_full_77`, `500` trees, `63` leaves, `77` features) and its `CategoricalVocabEncoder` are deliberately kept on the dual-purged **`2023–2024` initial training window** (`1,497,642` clean flights; `dep_sched_utc` in `[2023-01-01 00:00 BRT, 2024-12-30 00:00 BRT)` with `arr_act_utc <= 2024-12-31 22:00 BRT`; `3,919` rows purged by 48 h departure window; **`0` arrivals in 2025+**).
   - Keeping `2025` 100% untouched by booster training guarantees that the single `2023–2024` booster's predictions across `2025` are strictly out-of-sample for fitting `FrozenEstimator` and matches the pre-specified causal prior prevalence (`3.1181%`) for `M1-14`'s blind `2026` evaluation.
3. **Champion calibrator fitting window (`2025` with `2025/2026` boundary purge):** Using the method selected in `M1-10` (`platt`), the `@champion` calibrator is fitted by wrapping the fitted `2023–2024` LightGBM booster directly inside `sklearn.frozen.FrozenEstimator` (`BoosterRawScoreAdapter`, zero `cv="prefit"`) over the **`2025` split purged by `build_2025_2026_boundary_purge_spec()`** (`765,274` clean flights; `4,155` flights on `2025-12-30..31` BRT purged; **`0` arrivals in 2026+** and `0` arrivals after `2025-12-31 22:00 BRT`).
4. **Atomic MLflow 3 packaging, alias-only promotion & tested rollback:** The `2023–2024` booster (`booster.txt`), serialized `CategoricalVocabEncoder` (`encoder.json`), `FrozenEstimator`-derived Platt calibrator (`calibrator.json`), feature-registry metadata (`metadata.json`, `feature_list.json`), and zero-truncation `data/manifest.json` hashes (`data_manifest_hashes.json`) are packaged pickle-free via MLflow 3 `pyfunc` (`loader_module="flight_ml.infrastructure.ml.champion_bundle"`, `name="atomic_champion"`) into **one registered model version**. Every candidate receives `@challenger`; `@champion` is reassigned only after all four automated promotion checks pass (leakage suite, metric floors, 1-thread latency + TreeSHAP additivity, and schema/round-trip compatibility). Rollback reassigns `@champion` to the previous version via `set_registered_model_alias()`; deprecated MLflow stages are never used.
- **Reproducible commands:** `OMP_NUM_THREADS=1 make register-champion` (`uv run python -m flight_ml.infrastructure.evaluation.cli register-champion`) and `make rollback-champion`, persisting [`docs/reports/champion_registration_m1_12.json`](reports/champion_registration_m1_12.json) (zero row-level data).

#### Champion Artifact & Lineage Record (`M1-12` Registered)

| Field | Pre-Registered Contract | Measured / Recorded Value |
| --- | --- | --- |
| Registered Model / Alias | `models:/<model-name>@champion` (promoted from `@challenger`) | `models:/flight-disruption-t2h@champion` -> **`v1`** (`@challenger=v1`, `@champion=v1`, `current_stage="None"`, aliases only) |
| Packaging Mode | Atomic single registered version (booster + encoder + calibrator + registry) | Pickle-free MLflow 3 `pyfunc` `loader_module` (`booster.txt`, `encoder.json`, `calibrator.json`, `metadata.json`, `feature_list.json`, `data_manifest_hashes.json`) |
| Booster Training Window | Dual-purged `2023–2024` (`1,497,642` rows; `0` arrivals in 2025) | `2023-01-01..2024-12-29 BRT` (`1,497,642` rows; `3,919` departure-purged; `0` arrivals in 2025+; prevalence `3.1181%`) |
| Calibrator Fitting Window | Single `2023–2024` booster OOS predictions on `2025` purged via `build_2025_2026_boundary_purge_spec()` (`765,274` rows; `0` arrivals in 2026) | `2025-01-01..2025-12-29 BRT` (`765,274` rows; `4,155` departure-purged; `0` arrivals in 2026+; prevalence `2.7921%`; `0` holdout rows accessed) |
| Calibrator Method & Params | Selected in `M1-10` via `FrozenEstimator` (no `cv="prefit"`) | **`platt`** (`platt_a = -1.019956`, `platt_b = -0.126046`; analytically & grid-monotonic across `765,448` points; `sklearn` parity `1.11e-16`) |
| Feature Registry Version & Hash | Committed `config/feature_registry_v1.json` | **`v1.0.0`** (`0d245b732d42b8897a4bb43d189f8f220d6e3f7ea460622669af01be5a854314`, `77` features / `4` categorical) |
| Lineage Version Tags | `data/manifest.json` SHA-256 hashes, Git commit, windows | `data_manifest_sha256 = 8cd1d4b6159f5197...`, VRA/METAR/OurAirports aggregate SHA-256s, `holidays==0.111`, `feature_matrix_manifest_sha256 = 1f21db07d294657a...`, Git commit & dirty flag, training/calibration windows |
| Rollback Verification | Automated integration test reassigning `@champion` to prior version | **PASS** — [`tests/integration/test_champion_registry_and_rollback.py`](../tests/integration/test_champion_registry_and_rollback.py) verifies `@challenger` registration, failed-gate blocking, promotion `v1 -> v3`, rollback `v3 -> v1` with `< 1e-12` prediction & calibrator restoration, and `current_stage="None"` across all versions |

#### Automated Promotion Gate Evidence (`models:/flight-disruption-t2h@challenger` `v1` -> `@champion`)

| Promotion Gate | Threshold / Contract | Measured Result (`v1`) | Status |
| --- | --- | --- | :---: |
| `leakage_suite` | `0` holdout rows, `0` train arrivals in `2025+`, `0` cal arrivals in `2026+`, `pytest -m leakage` exits `0` | All runtime causal invariants `0`; `pytest -m leakage` passed (`85 passed`) | **PASS** |
| `metric_floors` | `ROC >= 0.715`, `PR >= 0.110`, `Brier <= 0.0262`, `BSS >= +0.035`, `ECE U10 <= 0.002`, `P@5% >= 13.0%`, `[0, 1]` & monotonic | `ROC = 0.7395`, `PR = 0.1354`, `Brier = 0.02568`, `BSS = +0.0542`, `ECE U10 = 0.00034`, `P@5% = 14.99%`, monotonic = `True` | **PASS** |
| `latency` | Reloaded `@challenger` 1-thread TreeSHAP `P95 < 25.0 ms` & additivity `<= 1e-9` | `P50 = 8.501 ms`, **`P95 = 8.669 ms`** (`N = 300`, `50` warmup, `num_threads = 1`), additivity `max_err = 1.87e-14` | **PASS** |
| `schema_compatibility` | `FEATURE_REGISTRY_V1` version/hash, `77` features, required lineage tags, `pyfunc` round-trip parity `<= 1e-12`, `stages = None` | `v1.0.0` exact match, `0` schema/tag issues, `pyfunc` round-trip `max_abs_diff = 0.00e+00`, top-3 drivers verified, `current_stage = "None"` | **PASS** |

#### Single `2023–2024` Champion Booster Metrics on Boundary-Purged `2025` (`765,274` Flights, `363` BRT Days, `0` Holdout Rows)

| Evaluation View | ROC-AUC | PR-AUC (`Lift`) | Log-Loss | Brier | BSS (`causal_prior` / `realized`) | ECE-10 (`quantile` / `uniform`) | P@5% (`pooled` / `daily BRT`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw OOS** *(100% out-of-sample for `2023–2024` booster)* | `0.7395` | `0.1354` (`4.85x`) | `0.11419` | `0.02569` | `+0.0538` / `+0.0534` | `0.00164` / `0.00155` | `14.99%` / `8.79%` |
| **Calibrated (`Platt`)** *(in-sample for 2-param Platt fit; OOS for booster)* | `0.7395` | `0.1354` (`4.85x`) | `0.11414` | `0.02568` | `+0.0542` / `+0.0539` | `0.00065` / `0.00034` | `14.99%` / `8.79%` |

> **Honest Calibration Scope Disclosure:** The **Raw OOS** row above is 100% out-of-sample for the single `2023–2024` booster and already clears every `MILESTONES.md` M1 floor (`ROC-AUC = 0.7395 >= 0.715`, `PR-AUC = 0.1354 >= 0.110`, `Brier = 0.02569 <= 0.0262`, `BSS = +0.0538 >= +0.035`, `ECE U10 = 0.00155 <= 0.002`, `P@5% = 14.99% >= 13.0%`). The **Calibrated (`Platt`)** ECE/Brier figures on the `765,274`-row `2025` calibration fit window are in-sample with respect to the 2-parameter Platt sigmoid (`platt_a`, `platt_b`); strictly forward-in-time out-of-sample Platt generalization was established independently in Section 3 (`ECE Q10 = 0.00110`, `ECE U10 = 0.00129`), and final out-of-time calibration of the frozen `@champion` is measured once on the blind `2026` holdout in `M1-14`.

---

## 5. Criticality Decision Thresholds (`M1-13`)

Under Bayes decision theory for asymmetric false-positive cost $C_{FP} > 0$ and false-negative cost $C_{FN} > 0$, the optimal probability gate for triggering proactive Duty of Care intervention at $T-2\text{ h}$ is:

$$t^*(\text{criticality}) = \frac{C_{FP}}{C_{FP} + C_{FN}} = \frac{1}{1 + C_{FN} / C_{FP}}$$

Flights with $P_{\text{calibrated}} < t^*$ are terminated immediately at **zero LLM cost** (`discarded`), while flights with $P_{\text{calibrated}} \ge t^*$ proceed into the Layer 3 operational triage workflow (`alerted`).

- **Versioned configuration:** Frozen in [`config/decision_thresholds.json`](../config/decision_thresholds.json) (`policy_version = "v1.0.0"`, `schema_version = 1`, canonical SHA-256 `6e15b4024d6f9af43927b13cf42fe13a0b3be2616acf393c0b1e18952622cbec`), validated by framework-free domain invariants (`VersionedThresholdPolicy` / `CriticalityThresholdPolicy` in [`src/flight_ml/domain/criticality.py`](../src/flight_ml/domain/criticality.py)) and loaded on the serving path via [`src/flight_ml/infrastructure/ml/threshold_policy.py`](../src/flight_ml/infrastructure/ml/threshold_policy.py).
- **2025 calibrated OOF provenance only (`0` 2026 holdout rows):** All threshold operating points and sensitivity tables are measured **exclusively** on the strictly forward-calibrated 2025 out-of-fold predictions produced by `M1-10` (`data/processed/oof_step3_calibrated_2025.parquet`, Folds `02..12`, `2025-02` .. `2025-12` BRT, **`701,949` flights**, **`19,596` `y_sev60` positives = `2.7917%` prevalence**, **`334` active BRT days**, `calibrator = platt`). Fold `01` (`2025-01`, initial calibration fit window) and the entire `2026` blind holdout are structurally excluded and fail-closed rejected by `threshold_tuning.py` and the Holdout Firewall.
- **Compliance disclosure (dimensionless relative cost units):** Because `t*` depends only on the relative ratio $C_{FN} / C_{FP}$ (and per [`docs/SCOPE.md`](SCOPE.md) / [`NOTICE.md`](../NOTICE.md), the platform does not claim audited financial savings in BRL), $C_{FP}$ is normalized to **`1.0` dimensionless relative cost unit** of false-alarm triage and notification friction, and $C_{FN}$ represents the relative operational multiple of missing a severe `> 60 min` arrival delay.
- **Reproducible command:** `make evaluate-thresholds` (`uv run python -m flight_ml.infrastructure.evaluation.cli thresholds`), persisting the deterministic aggregated report [`docs/reports/decision_thresholds_2025.json`](reports/decision_thresholds_2025.json) (zero row-level data) and logging parameters, metrics, and lineage artifacts to local MLflow 3 SQLite (`experiment = "m1-13-decision-thresholds"`).

### 5.1 Selected Cost Ratios & Written Operational Rationale (`v1.0.0`)

Higher trip criticality monotonically increases $C_{FN} / C_{FP}$ (`4:1` $\to$ `9:1` $\to$ `19:1`) and strictly lowers $t^*$ (**`0.2000 > 0.1000 > 0.0500`**, asserted by both domain invariants and unit tests):

| Criticality Level (`rank`) | `C_FP` | `C_FN` | Ratio (`C_FN:C_FP`) | Optimal `t*` | Written Operational Rationale |
| --- | ---: | ---: | ---: | ---: | --- |
| **`routine`** (`1`) | `1.0` | `4.0` | `4:1` | **`0.2000`** | Routine corporate trips have flexible schedules or postponable meetings. False alarms cause traveler alert fatigue and unnecessary Concierge/LLM spend; a conservative `4x` relative miss penalty discards `>99%` of flights at zero LLM cost while keeping alert precision at `34.81%` (`12.47x` lift over base rate). |
| **`tight_connection`** (`2`) | `1.0` | `9.0` | `9:1` | **`0.1000`** | Itineraries with a tight onward connection risk missed downstream legs, forced re-accommodation, or unplanned overnight stays when arrival delay exceeds `60 min`. A `9x` relative miss penalty more than doubles recall vs. routine trips (`22.44%`) while discarding `96.80%` at zero LLM cost and keeping alert volume (`3.20%`) within the 5% triage queue regime. |
| **`non_postponable_commitment`** (`3`) | `1.0` | `19.0` | `19:1` | **`0.0500`** | Board meetings, contract closings, keynotes, and legal/regulatory deadlines cannot be rescheduled. A `19x` relative miss penalty justifies early proactive contingency planning (`t* = 0.05`), capturing `40.83%` of severe delays at $T-2\text{ h}$ while still discarding `89.02%` at zero LLM cost and maintaining `10.38%` precision (`>2x` the `5.0%` Bayes break-even rate). |

### 5.2 2025 Out-of-Fold Operational Performance by Criticality Level (`701,949` Flights, `334` BRT Days)

| Criticality Level | `t*` | Share Discarded (Zero LLM) | Precision (`Lift`) | Recall | F1 | Alerts / Day (Mean · Med · P90 · Max) | Alerts / 1k Flights | Bayes Cost Reduction vs. Trivial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`routine`** | `0.2000` | **`99.17%`** | **`34.81%`** (`12.47x`) | **`10.34%`** | `15.94%` | **`17.4`** (`3.0` · `19.0` · `973`) | `8.3` | **`+5.50%`** *(vs. never-alert)* |
| **`tight_connection`** | `0.1000` | **`96.80%`** | **`19.59%`** (`7.02x`) | **`22.44%`** | `20.92%` | **`67.2`** (`19.5` · `144.8` · `1,485`) | `32.0` | **`+12.20%`** *(vs. never-alert)* |
| **`non_postponable_commitment`** | `0.0500` | **`89.02%`** | **`10.38%`** (`3.72x`) | **`40.83%`** | `16.55%` | **`230.8`** (`125.5` · `518.2` · `1,803`) | `109.8` | **`+22.27%`** *(vs. never-alert)* |

- **National VRA volume vs. corporate portfolio scaling:** `Alerts / Day` measures applying a single criticality level across the **entire Brazilian domestic commercial network** (`2,101.6` operated flights/day mean, `58.7` severe delays/day). `Alerts / 1k Flights` (`8.3`, `32.0`, `109.8`) scales directly to any B2B corporate TMC portfolio size.
- **Quiet-day vs. crisis-day behavior (`ex-December` vs. `2025-12`):** Daily alert volume is strongly right-skewed (median `3.0`, `19.5`, `125.5` vs. mean `17.4`, `67.2`, `230.8`). Across the 10-month ex-December window (`2025-02..2025-11`, `635,622` flights, `303` BRT days, `2.42%` base rate), the gate discards **`99.58%`** / **`97.89%`** / **`91.29%`** while still reducing Bayes expected cost across every level (`+1.92%` / `+6.21%` / `+14.46%`; precision `28.95%` / `16.41%` / `8.82%`, recall `4.98%` / `14.31%` / `31.72%`, alerts/day `8.7` / `44.3` / `182.8`). During the `2025-12` disruption surge (`6.33%` base rate), calibrated probabilities automatically expand proactive recall to **`29.99%`** / **`52.23%`** / **`74.20%`** (precision `39.69%` / `24.32%` / `14.36%`) without manual threshold intervention.

### 5.3 Cost-Ratio Sensitivity Tables (`4` Ratios per Level, 2025 Calibrated OOF)

Selected operating points are marked with **`*`**. All ratios are evaluated on the identical `701,949`-flight, `334`-day 2025 calibrated OOF dataset (`0` 2026 rows):

#### `routine` Sensitivity Table

| `C_FP : C_FN` | `t*` | Share Discarded | Precision (`Lift`) | Recall | Alerts / Day (Mean · Med · P90) | Alerts / 1k Flights | Bayes Cost Reduction vs. Trivial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1 : 3` | `0.2500` | `99.50%` | `41.40%` (`14.83x`) | `7.36%` | `10.4` (`1.0` · `11.0`) | `5.0` | `+3.89%` |
| **`1 : 4` `*`** | **`0.2000`** | **`99.17%`** | **`34.81%` (`12.47x`)** | **`10.34%`** | **`17.4` (`3.0` · `19.0`)** | **`8.3`** | **`+5.50%`** |
| `1 : 5` | `0.1667` | `98.79%` | `30.21%` (`10.82x`) | `13.11%` | `25.5` (`4.0` · `32.7`) | `12.1` | `+7.06%` |
| `1 : 7` | `0.1250` | `97.87%` | `23.62%` (`8.46x`) | `17.98%` | `44.7` (`10.0` · `82.7`) | `21.3` | `+9.68%` |

#### `tight_connection` Sensitivity Table

| `C_FP : C_FN` | `t*` | Share Discarded | Precision (`Lift`) | Recall | Alerts / Day (Mean · Med · P90) | Alerts / 1k Flights | Bayes Cost Reduction vs. Trivial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1 : 7` | `0.1250` | `97.87%` | `23.62%` (`8.46x`) | `17.98%` | `44.7` (`10.0` · `82.7`) | `21.3` | `+9.68%` |
| **`1 : 9` `*`** | **`0.1000`** | **`96.80%`** | **`19.59%` (`7.02x`)** | **`22.44%`** | **`67.2` (`19.5` · `144.8`)** | **`32.0`** | **`+12.20%`** |
| `1 : 12` | `0.0769` | `94.90%` | `15.57%` (`5.58x`) | `28.42%` | `107.1` (`37.0` · `250.3`) | `51.0` | `+15.58%` |
| `1 : 15` | `0.0625` | `92.63%` | `12.81%` (`4.59x`) | `33.80%` | `154.9` (`70.0` · `355.7`) | `73.7` | `+18.46%` |

#### `non_postponable_commitment` Sensitivity Table

| `C_FP : C_FN` | `t*` | Share Discarded | Precision (`Lift`) | Recall | Alerts / Day (Mean · Med · P90) | Alerts / 1k Flights | Bayes Cost Reduction vs. Trivial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1 : 14` | `0.0667` | `93.43%` | `13.64%` (`4.89x`) | `32.08%` | `138.0` (`57.5` · `318.4`) | `65.7` | `+17.57%` |
| **`1 : 19` `*`** | **`0.0500`** | **`89.02%`** | **`10.38%` (`3.72x`)** | **`40.83%`** | **`230.8` (`125.5` · `518.2`)** | **`109.8`** | **`+22.27%`** |
| `1 : 24` | `0.0400` | `83.78%` | `8.38%` (`3.00x`) | `48.71%` | `340.9` (`229.5` · `725.0`) | `162.2` | `+26.53%` |
| `1 : 29` | `0.0333` | `77.99%` | `7.09%` (`2.54x`) | `55.92%` | `462.6` (`359.5` · `921.7`) | `220.1` | `+30.66%` |

---

## 6. Blind 2026 Holdout Evaluation (`M1-14` — Planned)

*To be populated in `M1-14` (one-shot blind evaluation of the frozen `@champion` on `Jan–Oct/2026`, with overall, monthly, airport-group, calibration-curve, and cancellation-censoring diagnostics).*

---

## 7. Historical Drift & Regime-Shift Governance (`M1-15`)

All drift alert thresholds, statistical binning rules, and 27-day ANAC label-lag reconciliation boundaries in **Sections 7.1–7.2** are written and frozen in [`config/drift_thresholds.json`](../config/drift_thresholds.json) (`policy_version = "v1.0.0"`, `holdout_rows_accessed = 0`) **before** running `make drift` over the `2023–2025` development population (`0` 2026 holdout rows accessed). Historical regime-shift case studies (`SBPA` closure in May–Oct/2024 and `PTB` suspension/revocation in Mar–Jun/2025) are documented **exclusively in governance reports and Tab 2 (`M4-07`)**, strictly outside the 2026 operational replay simulator.

- **Reproducible command:** `make drift` (`uv run python -m flight_ml.infrastructure.evaluation.cli drift`), persisting the deterministic aggregated report [`docs/reports/drift_governance_2024_2025.json`](reports/drift_governance_2024_2025.json) (zero row-level data; `0` 2026 holdout rows) and logging parameters, metrics, lineage tags, and artifacts to local MLflow 3 SQLite (`experiment = "m1-15-drift-governance"`).

### 7.1 Pre-Registered Drift Metrics & Alert Thresholds (`v1.0.0` — Written Before Run)

All statistical primitives live in pure NumPy ([`src/flight_ml/infrastructure/evaluation/drift.py`](../src/flight_ml/infrastructure/evaluation/drift.py)) with domain policy validation in [`src/flight_ml/domain/drift.py`](../src/flight_ml/domain/drift.py):

- **Population Stability Index (PSI):** $\text{PSI} = \sum_{b=1}^{B} (\tilde{q}_b - \tilde{p}_b) \ln(\tilde{q}_b / \tilde{p}_b)$ with symmetric floor clipping at $\epsilon = 10^{-6}$ followed by renormalization ($\sum_b \tilde{p}_b = \sum_b \tilde{q}_b = 1$), guaranteeing exact non-negativity ($\text{PSI} \ge 0$) and $\text{PSI}(P, P) = 0$ by Gibbs' inequality.
  - *Continuous numeric features:* `10` reference-anchored quantile bins (`(-inf, e_1], (e_1, e_2], ..., (e_{M-1}, +inf)`) plus an explicit `__MISSING__` bucket whenever either window contains nulls.
  - *Discrete / low-cardinality numeric features (`<= 10` distinct reference values, e.g., binary indicators `metar_missing`, `is_holiday_brt`, `origin_has_fog_mist`):* exact per-value discrete bins plus an explicit `__OUT_OF_SUPPORT__` bucket (preventing 1-bin quantile collapse).
  - *Categorical features (`airline_icao`, `origin_icao`, `dest_icao`, `equipment_model`):* exact reference-category support plus explicit `__UNSEEN__` and `__MISSING__` buckets.
- **Two-Sample Kolmogorov–Smirnov (KS) Statistic:** exact empirical CDF supremum $D_{n,m} = \sup_x |F_{\text{ref}}(x) - F_{\text{cur}}(x)|$ over finite non-null numeric values (with Stephens finite-sample asymptotic $p$-value logged strictly as a companion diagnostic). Because monthly sample sizes (`~65k` vs. `~750k–1.5M`) make microscopic shifts statistically significant ($p < 10^{-10}$), **KS alerting gates strictly on effect size $D$**, never $p$-value. KS is marked `N/A` (`null`) for unordered categorical features.
- **Label Prior Shift (`y_sev60`, reconciled after 27-day lag):** reports absolute prevalence shift $\Delta \pi = \hat{\pi}_{\text{cur}} - \hat{\pi}_{\text{ref}}$, relative change $\Delta \pi / \hat{\pi}_{\text{ref}}$, Bayes log-odds shift $\Delta \text{logit}(\pi)$, two-proportion $z$-statistic / $p$-value, and 95% Wilson score confidence intervals.

| Signal | Metric | `ok` | `warning` | `critical` | Availability / Lag |
| --- | --- | --- | --- | --- | --- |
| **Feature covariate drift** | Numeric / Categorical **PSI** (`n_bins=10`, `eps=1e-6`) | `< 0.10` | `[0.10, 0.25)` | `>= 0.25` | Immediate (`0 d`, $T-2\text{ h}$) |
| **Feature covariate drift** | Numeric **KS $D$** (effect size) | `< 0.10` | `[0.10, 0.20)` | `>= 0.20` | Immediate (`0 d`, $T-2\text{ h}$) |
| **Telemetry / METAR health** | `\|Δ missing_rate\|` | `< 0.02` (`2 pp`) | `[0.02, 0.05)` | `>= 0.05` (`5 pp`) | Immediate (`0 d`, $T-2\text{ h}$) |
| **Predicted score drift** | OOS `raw_prob` / `calibrated_prob` **PSI** | `< 0.10` | `[0.10, 0.25)` | `>= 0.25` | Immediate (`0 d`, $T-2\text{ h}$) |
| **Predicted score drift** | OOS `raw_prob` / `calibrated_prob` **KS $D$** | `< 0.05` | `[0.05, 0.10)` | `>= 0.10` | Immediate (`0 d`, $T-2\text{ h}$) |
| **Prior shift (`y_sev60`)** | `\|Δπ\|` / `\|Δπ / π_ref\|` | Otherwise | `\|Δπ\| >= 0.005` or (`\|rel\| >= 0.20` & `\|Δπ\| >= 0.003`) | `\|Δπ\| >= 0.010` or (`\|rel\| >= 0.35` & `\|Δπ\| >= 0.005`) | **Delayed (`+27 d` ANAC lag)** |
| **Reconciled calibration** | `\|mean(p_cal) - mean(y)\|` or monthly `ECE (Q10)` | `< 0.005` (both) | `>= 0.005` (either) | `>= 0.010` (either) | **Delayed (`+27 d` ANAC lag)** |
| **Cancellation censoring** | `\|Δ cancel_rate\|` (`vra_scheduled`) | `< 0.010` (`1 pp`) | `[0.010, 0.025)` | `>= 0.025` (`2.5 pp`) | **Delayed (`+27 d` ANAC lag)** |
| **Tracked entity shock** | Volume change / `Δ cancel_rate` (`SBPA`, `PTB`) | `> -25%` & `< +5 pp` | `(-50%, -25%]` or `[+5, +10) pp` | `<= -50%` or `>= +10 pp` | Schedule `0 d`; Outcomes `+27 d` |

### 7.2 Delayed Reconciliation Architecture (`~27-Day` ANAC VRA Label Lag)

Operational monitoring separates signals strictly by label-availability latency (`ANAC_VRA_PUBLICATION_LAG = 27 days`):

1. **Immediate Layer (`0-day` lag, available at $T-2\text{ h}$):** All `77` input features (PSI, KS, missingness delta, unseen/disappeared categories) and OOS predicted risk scores (`raw_prob`, `calibrated_prob`, gate alert volumes at frozen $t^* \in \{0.20, 0.10, 0.05\}$). Catches sudden network disruptions, METAR outages, airport closures (`SBPA`), and airline exits (`PTB`) immediately without waiting for ANAC labels.
2. **Delayed Reconciliation Layer (`+27-day` ANAC VRA label lag):** Authoritative binary outcomes (`y_sev60`, `y_sev45`, `y_del15`), realized prior shift, realized calibration bias / `ECE (Q10)` / Brier / BSS, and scheduled cancellation censoring rates become reconcilable strictly after ANAC publishes the monthly VRA archive:
   - **Monthly-batch mode (`monthly_batch`, canonical ANAC cadence):** BRT cohort `YYYY-MM` closes at `next_month_start_brt` (`00:00 BRT` on day `1` of `M + 1`) and matures at `reconciliation_available_brt = next_month_start_brt + 27 days` (e.g., `2025-01` reconciles `2025-02-28 BRT`; `2025-03` reconciles `2025-04-28 BRT`; `2025-11` reconciles `2025-12-28 BRT`; `2025-12` reconciles `2026-01-28 BRT`).
   - **Rolling-flight mode (`rolling_flight`, daily ledger):** Individual flight outcomes mature at `max(dep_sched_utc, arr_act_utc) + 27 days`, preventing severely delayed (`+48 h`) arrivals from reconciling prematurely.
   - **Fail-closed pending state:** For any review instant `as_of_utc < reconciliation_available_utc`, the window is explicitly tagged `status = "pending_label_lag"` with `realized_metrics = null` — unmatured flights are never imputed as `y = 0` and never peeked early.

### 7.3 Empirical 2024–2025 Population & Champion Monitoring Results

Measured strictly over the `2023–2025` development population (`2,270,990` clean operated flights; `2,332,651` scheduled flights; **`0` 2026 holdout rows accessed**) by `make drift` against the pre-registered Section 7.1 thresholds (`config/drift_thresholds.json` `v1.0.0`, SHA-256 `18b9617f1bba2ad645dd932871dce0d70acec95291f1d685c91fdf716ece4f84`), persisted in [`docs/reports/drift_governance_2024_2025.json`](reports/drift_governance_2024_2025.json) and logged to MLflow 3 SQLite (`experiment = "m1-15-drift-governance"`):

#### A. Period-Level Covariate, Prior-Shift & Cancellation-Censoring Summary (`77` Features)

| Comparison | Operated Rows (`Ref -> Cur`) | Features (`OK / Warn / Crit`) | Max Feature PSI (`Feature`) | Max Feature KS (`Feature`) | `y_sev60` Prior Shift (`Ref -> Cur`, $\Delta$ / $\Delta\text{logit}$) | Cancellation Censoring (`Ref -> Cur`, $\Delta$) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| **2024 vs. 2023** *(pre-event baseline)* | `751,478 -> 750,083` | `69 / 4 / 4` | `3.9070` (`airline_cancel_rate_expanding`) | `0.3532` (`airline_sev60_rate_expanding`) | `3.05% -> 3.18%` (`+0.14 pp`, `+0.045`, `ok`) | `3.09% -> 3.01%` (`-0.08 pp`, `ok`) |
| **2025 vs. 2023** *(pre-event baseline)* | `751,478 -> 769,429` | `59 / 11 / 7` | `6.5022` (`airline_sev60_rate_expanding`) | `0.5096` (`airline_cancel_rate_30d`) | `3.05% -> 2.79%` (`-0.26 pp`, `-0.093`, `ok`) | `3.09% -> 1.72%` (`-1.37 pp`, `warning`) |
| **2025 vs. 2023–2024 Champion Train** | `1,497,642 -> 769,429` | **`65 / 7 / 5`** | `4.3014` (`airline_sev60_rate_expanding`) | `0.4536` (`airline_cancel_rate_30d`) | `3.12% -> 2.79%` (`-0.33 pp`, `-0.116`, `ok`) | `3.05% -> 1.72%` (`-1.33 pp`, `warning`) |

- **Mechanistic link to `M1-09` (why Step 1 checkout failed while Step 3 held):** In `2025 vs. 2023–2024 Champion Train`, **`65 / 77` (`84.4%`) features remained `ok`**, including **`19 / 19` (`100%`) Step 3 METAR weather features** and **`17 / 20` Step 2 network-cascade features** (the only `3` Step 2 warnings were borderline `orig_arr_mean_delay_4h` KS `= 0.1010` and a `-2.58 pp` *reduction* in missingness on `airline_orig_arr_*_3h` due to higher 2025 flight density). Conversely, **`5 / 5` (`100%`) of the `critical` feature shifts** concentrated strictly inside **Step 1 airline historical-rate & volume features** (`airline_sev60_rate_expanding` PSI `4.30`, `airline_cancel_rate_expanding` PSI `3.10` / KS `0.333`, `airline_cancel_rate_30d` PSI `1.12` / KS `0.454`, `airline_clean_count_30d` PSI `1.09` / KS `0.302`, `airline_sev60_rate_30d` PSI `0.34`), driven by (1) a national halving of domestic cancellations (`3.05% -> 1.72%`, `-1.33 pp` `warning`), (2) cumulative variance narrowing of expanding rates from early-2023 cold-start into mature 2025, and (3) `PTB`'s permanent exit. This empirically explains why the static Step 1 checkout model suffered negative BSS (`-0.0082` / `-0.0061`) under 2024$\to$2025 regime shift while $T-2\text{ h}$ Step 2/3 features stayed stable.
- **Seasonal calendar note:** In single-month monitoring windows against a full-year reference, cyclic day-of-year features (`dep_doy_sin`, `dep_doy_cos`, `days_to_nearest_holiday_brt`) deterministically span only 1/12 of the annual distribution (`PSI ~ 9.1–10.6`). The committed JSON report therefore exposes `non_calendar_*` counts alongside total feature counts so operational alerts focus on non-calendar operational shifts.

#### B. Monthly 2025 Champion Monitoring, OOS Score Drift & 27-Day Delayed Reconciliation

Every 2025 month is evaluated against the `2023–2024` champion training baseline (`3.1181%` `y_sev60`, `3.0475%` cancellation rate); score drift compares strictly out-of-sample calibrated probabilities (`oof_step3_calibrated_2025.parquet`) against expanding prior OOS months (`folds < m`):

| Month (`BRT`) | Operated Rows | `airline_icao` PSI (`0 d`) | OOS Cal. Score PSI / KS (`0 d`) | Reconciled `y_sev60` (`+27 d`) | Prior Shift vs. Train (`Sev.`) | Cal. Bias (`+27 d`) | `ECE (Q10)` (`+27 d`) | Cancel Rate (`+27 d`) | ANAC Labels Available (`BRT`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `2025-01` | `67,480` | `0.0061` (`ok`) | — *(raw fold 1)* | `2.74%` | `-0.38 pp` (`ok`) | `-0.13 pp` | `0.00190` | `2.56%` | `2025-02-28` |
| `2025-02` | `58,973` | `0.0046` (`ok`) | — *(cal. ref start)* | `3.85%` | `+0.73 pp` (`warning`) | `-0.64 pp` | `0.00661` | `2.56%` | `2025-03-28` |
| `2025-03` | `62,760` | `0.0272` (`ok`) | `0.1345` / `0.1406` (`crit`) | `2.22%` | `-0.90 pp` (`warning`) | `+0.18 pp` | `0.00220` | `1.29%` | `2025-04-28` |
| `2025-04` | `62,208` | **`0.2186`** (`warn`) | `0.0043` / `0.0173` (`ok`) | `2.71%` | `-0.41 pp` (`ok`) | `+0.18 pp` | `0.00342` | `1.75%` | `2025-05-28` |
| `2025-05` | `64,591` | **`0.2188`** (`warn`) | `0.0682` / `0.1067` (`crit`) | `2.25%` | `-0.87 pp` (`warning`) | `-0.03 pp` | `0.00186` | `1.07%` | `2025-06-28` |
| `2025-06` | `63,000` | **`0.2200`** (`warn`) | `0.0010` / `0.0105` (`ok`) | `2.20%` | `-0.91 pp` (`warning`) | `+0.44 pp` | `0.00474` | `1.56%` | `2025-07-28` |
| `2025-07` | `66,591` | **`0.2232`** (`warn`) | `0.0264` / `0.0710` (`warn`) | `2.42%` | `-0.70 pp` (`warning`) | `+0.09 pp` | `0.00144` | `1.70%` | `2025-08-28` |
| `2025-08` | `65,296` | **`0.2225`** (`warn`) | `0.1831` / `0.1677` (`crit`) | **`1.66%`** | **`-1.46 pp` (`critical`)** | `+0.30 pp` | `0.00309` | `1.20%` | `2025-09-28` |
| `2025-09` | `63,938` | **`0.2303`** (`warn`) | `0.0705` / `0.1133` (`crit`) | `2.25%` | `-0.87 pp` (`warning`) | `-0.05 pp` | `0.00292` | `1.51%` | `2025-10-28` |
| `2025-10` | `66,131` | **`0.2248`** (`warn`) | `0.0095` / `0.0391` (`ok`) | `2.26%` | `-0.85 pp` (`warning`) | `+0.25 pp` | `0.00265` | `1.38%` | `2025-11-28` |
| `2025-11` | `62,134` | **`0.2275`** (`warn`) | `0.0068` / `0.0356` (`ok`) | `2.53%` | `-0.58 pp` (`warning`) | `+0.04 pp` | `0.00135` | `1.20%` | `2025-12-28` |
| **`2025-12`** | `66,327` | **`0.2354`** (`warn`) | **`0.5965` / `0.3224` (`crit`)** | **`6.33%`** | **`+3.22 pp` (`critical`)** | `-0.63 pp` | `0.00711` | `2.82%` | **`2026-01-28`** |

- **27-day label-lag operational snapshots (proven in `as_of_reconciliation_snapshots`):**
  - **`2025-03-31 23:59:59 BRT` (close of `PTB` suspension month):** `2025-01..02` reconciled (`2/3` months); **`2025-03` strictly `pending_label_lag`** until `2025-04-28 BRT` (rolling-flight mode: `65,622` reconciled vs. `56,111` pending = `46.09%`).
  - **`2025-12-31 23:59:59 BRT` (year-end):** `2025-01..11` reconciled (`11/12` months, `2025-11` matured `2025-12-28 BRT`), while **`2025-12` (`66,327` flights, `6.33%` disruption surge) remains strictly `pending_label_lag` until `2026-01-28 BRT`** (rolling-flight mode: `644,312` reconciled vs. `57,637` pending = `8.21%`). Crucially, the immediate `0-day` OOS score drift (`PSI = 0.5965`, `KS = 0.3224`, `critical`) flags the December surge **27 days before** ANAC publishes authoritative labels.

### 7.4 Regime-Shift Governance Case Studies (`SBPA` 2024 & `PTB` 2025 — Governance Reports Only)

> **Governance-Only Boundary:** Both case studies below are stamped `governance_report_only = true` and `excluded_from_replay_simulator = true`. They live exclusively in [`docs/reports/drift_governance_2024_2025.json`](reports/drift_governance_2024_2025.json), this section, and the `M4-07` MLOps Governance & Drift Lab tab — never in the 2026 operational replay simulator or hard-coded feature filters.

#### A. Salgado Filho International Airport (`SBPA`, Porto Alegre) Flood Closure (`May–Oct/2024`)

Comparing the May–Oct/2024 closure window against the identical seasonal May–Oct/2023 baseline:
- **Aggregate `SBPA` collapse (`critical`):** operated flights dropped **`-95.4%`** (`28,329 -> 1,293`), scheduled flights fell **`-93.2%`** (`29,169 -> 1,994`), and the cancellation rate spiked **`+32.28 pp`** (`2.88% -> 35.16%`; `701` cancellations, concentrated in **`2024-05`** at **`64.92%`**, `681 / 1,049`).
- **Four zero-operation months:** `2024-06`, `2024-07`, `2024-08`, and `2024-09` recorded **exact `0` scheduled and `0` operated flights (`-100.0%`)**, driving national `origin_icao` monthly PSI vs. `2023` from `0.060–0.082` (`ok`, Jan–Apr) to **`0.150` (`warning`, May)** and **`0.477–0.531` (`critical`, Jun–Sep)** before moderating to `0.175` (`warning`, Oct partial reopening) and `0.108–0.111` (Nov–Dec partial recovery at `-32.0%` / `-29.1%`). Seasonal May–Oct `origin_icao` / `dest_icao` PSI vs. May–Oct/2023 reached **`0.2233` / `0.2245` (`warning`)**.
- **Post-reopening METAR & cold-start impact:** Upon reopening in `2024-10` and `2024-11`, `SBPA` `metar_missing` rose to **`11.35%`** and **`12.67%`** (vs. `3.72%–5.48%` pre-flood), while `route_clean_count_30d` restarted from cold-start Empirical-Bayes priors until 30-day rolling windows refilled.
- **Regional diversion spillover (May–Oct/2024 vs. May–Oct/2023):**
  - **`SBCO` (Canoas Air Force Base):** jumped from **`0`** operated flights in May–Oct/2023 to **`2,533` operated (`2,616` scheduled, `3.17%` cancelled)** — an emergency unseen commercial node entering the domestic network.
  - **`SBCX` (Caxias do Sul):** surged **`+62.7%`** (`1,135 -> 1,847` operated; `13.80%` cancellation rate).
  - **`SBFL` (Florianópolis):** expanded **`+11.9%`** (`13,181 -> 14,754` operated, `+1,573` flights).

| Month (`2024`) | `SBPA` Scheduled | `SBPA` Cancelled (`Rate`) | `SBPA` Operated (`vs. 2023`) | National Operated Share | `SBPA` `metar_missing` | National `origin_icao` PSI (`vs. 2023`) | Shock Severity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `2024-01..04` *(pre-flood range)* | `4,234–4,869` | `146–198` (`3.45%–4.09%`) | `4,088–4,656` (`-2.4%..+6.2%`) | `6.88%–7.54%` | `3.72%–5.48%` | `0.0600–0.0817` (`ok`) | `ok` |
| **`2024-05`** *(flood onset)* | `1,049` | `681` (**`64.92%`**) | `368` (**`-92.3%`**) | `0.61%` | `1.09%` | `0.1502` (`warning`) | **`critical`** |
| **`2024-06..09`** *(full closure, 4 mo.)* | `0` | `0` (`N/A`) | `0` (**`-100.0%`**) | `0.00%` | `N/A` | **`0.4771–0.5310`** (`critical`) | **`critical`** |
| **`2024-10`** *(Oct 21 reopening)* | `945` | `20` (`2.12%`) | `925` (**`-79.3%`**) | `1.44%` | **`11.35%`** | `0.1746` (`warning`) | **`critical`** |
| `2024-11..12` *(partial recovery)* | `3,213–3,396` | `52–63` (`1.53%–1.96%`) | `3,150–3,344` (`-32.0%..-29.1%`) | `5.15%–5.16%` | `6.49%–12.67%` | `0.1076–0.1109` (`warning`) | `warning` |

#### B. Voepass Linhas Aéreas (`PTB`) Precautionary Suspension & AOC Revocation (`Mar–Jun/2025`)

Comparing the Mar–Jun/2025 suspension/revocation window against the identical seasonal Mar–Jun/2024 baseline:
- **Pre-suspension deterioration & total exit (`critical`):** `PTB` operated volume was already contracting `-25.6%` to `-42.4%` YoY (`warning`) from `2024-10` through `2025-02` while its severe-delay rate spiked to **`24.70%`** and cancellation rate climbed to **`12.50%`** in `2025-02`. Following ANAC's precautionary suspension on March 11, 2025, `2025-03` cancellations hit **`19.54%`** (`68 / 348`, operated `-78.5%` YoY), and **every month from `2025-04` through `2025-12` recorded exact `0` scheduled and `0` operated flights (`-100.0%`)** — a permanent structural exit (`Mar–Jun` operated `-94.9%`, `5,514 -> 280`; cancellation rate `+10.72 pp`, `8.82% -> 19.54%`).
- **Categorical & fleet footprint drift:** `100.0%` (`14,902 / 14,902`) of `PTB`'s 2024 operated flights used **`AT72`** turboprops. Immediately after exit, monthly `airline_icao` PSI vs. `2023–2024` jumped from `0.0046–0.0061` (`2025-01..02`) to **`0.2186–0.2354` (`warning`) across all nine months `2025-04..2025-12`**, while seasonal `equipment_model` PSI reached **`0.1174` (`warning`)**.
- **Prior-shift decomposition (`43.3%` of national 2025 shift explained by `PTB` exit):** Across `2023–2024`, `PTB` represented only `2.01%` of operated flights (`30,225 / 1,501,561`) yet carried an **`11.67%` `y_sev60` rate** (`3.97x` the ex-`PTB` market rate of `2.94%`, rising to `16.18%` in early 2025). Consequently, **`-0.143 pp` (`43.3%`)** of the entire `-0.330 pp` national `y_sev60` drop (`3.117% -> 2.787%`) is pure carrier-composition exit from `PTB` leaving the network, while the remaining `-0.187 pp` (`2.941% -> 2.754%`) reflects broader ex-`PTB` market improvement.
- **Monitoring & escalation playbook:** Immediate (`0 d`) triggers investigate feed/METAR health (`|Δ missing| >= 5 pp`) and flag regime-shift watches (`PSI >= 0.25`, `KS >= 0.20`, `score KS >= 0.10`) without retraining prematurely on single-month seasonal bursts. Delayed (`+27 d`) triggers initiate `FrozenEstimator` Platt recalibration when reconciled `|calibration_bias| >= 0.010` or `ECE (Q10) >= 0.010`, and full challenger booster retraining + `M1-12` promotion gates when persistent covariate PSI `>= 0.25` coincides with a permanent structural shift or reconciled BSS degradation.
