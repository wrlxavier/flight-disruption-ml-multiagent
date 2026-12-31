# Performance Benchmarks & Local CPU SLO Evidence

This document records measured CPU latency, throughput, and concurrency evidence across the platform against the local-CPU SLO targets defined in [`docs/SCOPE.md`](SCOPE.md) and [`MILESTONES.md`](../MILESTONES.md).

All numbers are measured directly on local hardware and stored in committed aggregated JSON reports (`docs/reports/`). Thresholds are never relaxed retroactively.

---

## 1. Native LightGBM C++ TreeSHAP 1-Thread Latency Benchmark (`M1-11`)

### 1.1 Implementation & Interpretability Contract

- **Engine:** LightGBM native C++ TreeSHAP (`booster.predict(..., pred_contrib=True, num_threads=1)`) implemented in [`src/flight_ml/infrastructure/ml/treeshap.py`](../src/flight_ml/infrastructure/ml/treeshap.py). **Zero external `shap` library** is installed or imported in the serving path (enforced in CI by `tests/architecture/test_forbidden_apis.py` and `tests/architecture/test_dependencies.py`).
- **Single-pass serving path:** `TreeShapExplainer.explain_row()` executes `pred_contrib=True` once per flight, extracts the top-3 `FeatureDriver` entries (feature name, original domain value, signed direction, log-odds contribution, and human-readable label from `FEATURE_REGISTRY_V1`), and reconstructs `raw_score = base_value + sum(contributions)` to feed `ScoreCalibrator` without a redundant second `predict()` call.
- **Interpretability & Non-Causality Disclosure:**
  > TreeSHAP contributions explain the model's **uncalibrated log-odds score**, **not** the post-hoc calibrated probability, and represent **statistical associations** learned by the tree ensemble, **not physical causes**. Post-hoc Platt scaling applies a monotonic sigmoid transform to the summed log-odds afterward.

### 1.2 Hardware, Runtime & Benchmark Protocol

- **Reproducible command:** `OMP_NUM_THREADS=1 make benchmark-treeshap`
- **Aggregated JSON artifact:** [`docs/reports/treeshap_benchmark_m1_11.json`](reports/treeshap_benchmark_m1_11.json) (zero row-level flight data)
- **Date (UTC):** `2026-12-30`

| Environment / Protocol Field | Measured Value |
| --- | --- |
| **CPU** | `AMD Ryzen 5 5600H with Radeon Graphics` (`6` physical cores / `12` logical CPUs, `x86_64`) |
| **Memory** | `14.96 GiB` RAM |
| **OS / Kernel** | `Linux-7.3.10-200.fc44.x86_64` (`glibc 2.43`) |
| **Python / Libraries** | Python `3.12.14` · LightGBM `4.7.0` · NumPy `2.6.0` · Polars `2.2.0` |
| **Inference Threads** | `num_threads = 1` (`OMP_NUM_THREADS=1`) |
| **Model Geometry** | `H6_high_cap_deep_conv__F0_full_77` (`500` trees, `63` leaves, `77` features, `FEATURE_REGISTRY_V1` `v1.0.0`, `platt` calibrator) |
| **Training & Calibration Data** | Dual-purged `2023–2024` train (`1,497,642` rows) + boundary-purged `2025` calibration (`765,274` rows); **`0` 2026 holdout rows accessed** |
| **Timed Sample** | `1,000` single flights deterministically sampled (`seed=20261230`) from `2025` validation (`769,429` pool) after `100` warmup runs |

### 1.3 Measured Single-Flight Latency on 1 CPU Thread (`N = 1,000`)

| Benchmark Mode (1 CPU Thread) | P50 (ms) | P90 (ms) | **P95 (ms)** | P99 (ms) | Mean (ms) | Min / Max (ms) | `SCOPE.md` v1 Ref. (P95) | SLO (`< 25 ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Booster without contributions** (`raw_score=True`) | `0.083` | `0.099` | **`0.116`** | `0.169` | `0.088` | `0.075` / `0.205` | `0.060 ms` | **PASS** |
| **Booster with contributions** (`pred_contrib=True`) | `7.961` | `8.228` | **`8.337`** | `8.639` | `8.010` | `7.739` / `9.077` | `4.600 ms` | **PASS** |
| **Full serving path without contributions** *(encode + `raw_score` + Platt)* | `0.128` | `0.151` | **`0.170`** | `0.219` | `0.135` | `0.119` / `0.292` | — | **PASS** |
| **Full serving path with TreeSHAP** *(encode + `pred_contrib` + top-3 drivers + Platt)* | `8.225` | `8.739` | **`8.950`** | `10.482` | `8.353` | `7.896` / `11.152` | — | **PASS** |

- **Additivity verification (`1,000` sampled 2025 flights):** `base_value + sum(contributions) == raw_score` passed with `max_abs_error = 1.954e-14` and `mean_abs_error = 5.051e-15` (tolerance `1.0e-09`).
- **Comparison against `docs/SCOPE.md` v1 reference (`4.60 ms` / `0.06 ms`):** Both `booster_with_contrib` (`8.337 ms` vs. `4.600 ms`, `1.81x`) and `booster_without_contrib` (`0.116 ms` vs. `0.060 ms`, `1.93x`) scale proportionally with the larger `M1-09`-selected `H6` tree ensemble (`500` trees × `63` leaves × `77` features vs. the `55`-feature v1 reference) and local laptop CPU characteristics. Even end-to-end with single-row categorical encoding, Platt calibration, and top-3 `FeatureDriver` assembly, **1-thread P95 is `8.950 ms` (`16.05 ms` / `2.79x` below the `25.0 ms` SLO)**, and Python wrapper overhead adds only `~0.61 ms` at P95 over raw C++ LightGBM.

---

## 2. FastAPI Service Latency Benchmark (`M2-07` — Planned)

*To be populated in `M2-07` (separate P50/P95 measurements for ML + TreeSHAP and end-to-end HTTP over `>= 1,000` requests).*

---

## 3. FastMCP Deterministic Tool Latency (`M3-05` — Planned)

*To be populated in `M3-05` (per-tool P95 against the `< 50 ms` local CPU SLO).*

---

## 4. Multi-Concurrency Load Test & Degradation Analysis (`M5-04` — Planned)

*To be populated in `M5-04` (`>= 5` concurrency levels with LLM mode explicitly stated, feeding `ADR-02` in [`docs/ARCHITECTURE.md`](ARCHITECTURE.md)).*
