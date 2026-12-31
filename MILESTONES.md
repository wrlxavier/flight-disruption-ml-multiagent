# Milestone Tracker & Exit Criteria

This document tracks progress against the six milestones defined for `flight-disruption-ml-multiagent` (against [`docs/SCOPE.md`](docs/SCOPE.md) v2.2, reference date 2026-12-26).

---

## Governance Rules

### How to Read Thresholds
* Numbers **without** a mark come directly from [`docs/SCOPE.md`](docs/SCOPE.md).
* Numbers marked ***(proposed)*** are tolerances or operational gates introduced by the milestone plan. They may be revised **before** the measurement they govern is taken, **never** after observing the result.

### Rule for Closing a Milestone with a Documented Miss
Exit criteria are measurable numbers, committed artifacts, or commands that exit zero.

1. A milestone may close with a metric that misses its target bar **only if**:
   * the metric is honestly measured without tuning on holdout data or hiding unfavorable slices,
   * the exact measured value is published in its committed report, and
   * its root cause and operational impact are documented in the **Documented Misses & Deferrals Log** at the bottom of this file.
2. Thresholds are **never** relaxed retroactively to turn a failing metric into a passing check.
3. **Zero-Tolerance Criteria (Cannot Be Waived):** A milestone may **never** close if any of the following fail:
   * **Causality / Anti-Leakage:** any T−2 h cutoff violation, post-cutoff feature or filter leakage, or unapproved tuning on the 2026 blind holdout.
   * **Guardrail Integrity:** any guardrail or ANAC compliance violation in a released payload.
   * **Data Licensing & Secrets:** any raw/derived ANAC or IEM dataset, secret, `.env` file, or real-data LLM recording tracked in Git or Git history.

### Canonical Historical Replay Statement (Reused by the UI)
> **Historical Replay Disclaimer:** This replay applies current regulatory rules (ANAC Resolution No. 400/2016 as amended by Resolution No. 813/2026) and simulated corporate travel policies to historical 2026 flights as a "what if this system were operating today" simulation.

---

## Status Overview

| Milestone | Title | Status | Scope Summary | Documented Misses |
| --- | --- | --- | --- | --- |
| **M0** | Foundations and data audit | Completed | Repo skeleton, quality gate, CI, config/logging, scope/notices, data manifest & raw audit, synthetic fixtures | None |
| **M1** | Causal model and MLOps | In Progress | Polars sanitization, T−2 h features, purge/firewall, LightGBM ablation, calibration, TreeSHAP, MLflow 3 champion, blind 2026 holdout, drift governance | None |
| **M2** | Inference and replay service | Not Started | Clean Architecture FastAPI ML service, tactical prediction, holdout replay firewall, real backup flights, OpenAPI contract & latency benchmark | None |
| **M3** | Tools, agents and evals | Not Started | Simulated B2B layer, ANAC/policy engines, FastMCP 4 tools, isolated `MCPAdapter`, LangGraph multi-agent flow, zero-LLM gate, guardrails, 60-scenario live evals vs. baseline | None |
| **M4** | Replay showcase | Not Started | React + TypeScript UI (starts only after M1–M3 criteria are met or gaps documented), 3 crisis replays, triage funnel, two-view drawer, governance tab | None |
| **M5** | Hardening and release | Not Started | Docker Compose (3 services), cross-service tracing, failure hardening, concurrency load test, Phase 3 ADR, evaluation-first README, `v0.1.0` tag | None |

---

## Milestone Exit Criteria

### M0 — Foundations and data audit
Set up the project skeleton, quality gates and CI, then acquire the source data and verify the empirical facts the scope depends on. Nothing is modeled in this milestone. It establishes that the data is traceable by hash, that the known defects in it are reproducible, and that CI can run without real data or API keys.

- [x] `make check` exits 0 on a clean clone and in CI, with no API key in the environment.
- [x] `data/manifest.json` is committed with a SHA-256 for 100% of consumed source files, including 46 monthly VRA files (Jan/2023–Oct/2026).
- [x] `make verify-data` exits 0.
- [x] `make audit` reproduces the raw-level findings directly from `data/raw/`, or records and explains each difference in `docs/DATA_SOURCES.md`.
- [x] 0 data files tracked in Git under `data/raw/`, `data/interim/`, or `data/processed/` (except `.gitkeep`). *(Zero-tolerance — cannot be waived.)*
- [x] Import-boundary and forbidden-API tests pass, and each has a negative test proving it can fail.

---

### M1 — Causal model and MLOps
Build the sanitization and T−2 h causal feature pipeline, the temporal splits with their 48-hour purge, and the LightGBM model with calibration and TreeSHAP. Register it in MLflow 3 with aliases and measure it on the blind 2026 holdout once. A good metric produced through leakage counts as a failure of this milestone.

- [x] Clean flight counts: 769,429 (2025) and 646,115 (Jan–Oct/2026), or each difference explained rule by rule.
- [x] Leakage suite passes: 0 training flights with actual arrival in 2025 or later; features unchanged when post-cutoff data is perturbed. *(Zero-tolerance — cannot be waived.)*
- [x] Step 3 raw scores on 2025 rolling-origin, `y_sev60`: PR-AUC ≥ 0.110, ROC-AUC ≥ 0.715, Brier ≤ 0.0262, BSS ≥ +0.035, ECE ≤ 0.002, Precision@5% ≥ 0.130 *(all proposed tolerances around the reference benchmark — verified in `M1-09`: `0.1391`, `0.7441`, `0.02560`, `+0.0556`/`+0.0552`, `0.00165` uniform-10, `15.26%`)*.
- [x] `models:/<model-name>@champion` loads model and calibrator as one version; rollback is covered by a test *(verified in `M1-12`: `models:/flight-disruption-t2h@champion` `v1` packages the dual-purged `2023–2024` booster, categorical encoder, `2025` boundary-purged `FrozenEstimator` Platt calibrator, `FEATURE_REGISTRY_V1` `v1.0.0`, and `data/manifest.json` + Git lineage tags in one pickle-free MLflow 3 `pyfunc` version; passed all 4 promotion gates with `0.00e+00` round-trip parity and `8.669 ms` 1-thread TreeSHAP P95; alias-only rollback covered by [`tests/integration/test_champion_registry_and_rollback.py`](tests/integration/test_champion_registry_and_rollback.py); see [`docs/EVALUATION.md`](docs/EVALUATION.md) Section 4)*.
- [x] TreeSHAP top-3 inference P95 < 25 ms on 1 CPU thread *(verified in `M1-11` on `AMD Ryzen 5 5600H`, `H6` 500 trees / 63 leaves / 77 features, `N = 1,000` 2025 flights: `8.337 ms` P95 booster `pred_contrib=True`, `8.950 ms` P95 full serving path vs. `0.116 ms` without contributions; additivity `max_abs_err = 1.954e-14`; see [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md))*.
- [ ] Holdout report and drift report committed; holdout evaluated exactly once for the released champion.

---

### M2 — Inference and replay service
Expose Layer 1 through a CPU-only FastAPI service that follows Clean Architecture: tactical prediction, replay scenarios and real backup flights. The replay firewall is enforced on the server, and nothing the service returns for a decision depends on what happened after the cutoff.

- [ ] `make test-integration` exits 0 using synthetic data and a synthetic model artifact.
- [ ] `domain` and `application` import only the standard library and inner-layer modules.
- [ ] `/ready` reports the resolved champion version and returns 503 when no champion can be loaded.
- [ ] ML + TreeSHAP P95 < 25 ms over ≥ 1,000 requests *(sample size proposed)*.
- [ ] 100% of non-holdout replay requests rejected. *(Zero-tolerance — cannot be waived.)*
- [ ] Backup-flight coverage reproduces 56.68% (same airport) and 70.78% (metropolitan), ±0.5 pp *(proposed tolerance)*.

---

### M3 — Tools, agents and evals
Bridge the ML engine to a LangGraph multi-agent orchestrator through five deterministic FastMCP 4 tools. A zero-LLM gate discards low-risk flights, pure-Python guardrails validate every decision, and a 60-scenario suite measures the result against a single-call baseline with live model calls. There is no vector database and no document retrieval.

- [ ] `make check` exits 0 with outbound network blocked and no API key.
- [ ] CI replays committed LLM fixtures built from synthetic flight data only.
- [ ] 0 LLM calls for flights below `t*`.
- [ ] Policy & ANAC compliance: 100% of final payloads *(zero-tolerance — cannot be waived)*; the pre-guardrail violation rate is published next to it.
- [ ] Tool numerical grounding ≥ 99% before guardrails; 0 numeric divergences in final payloads *(zero-tolerance — cannot be waived)*.
- [ ] MCP tool P95 < 50 ms. Agentic flow P95 measured against the provisional 2.2 s target.
- [ ] Multi-agent versus single-call baseline report and cost per 1,000 monitored flights committed, whatever the outcome.

---

### M4 — Replay showcase
Build the React showcase over the validated services: blind replay of three 2026 crisis days, the triage funnel, the two-view drawer and the governance tab. This milestone does not start until the M1–M3 exit criteria are met or their gaps are recorded, so that interface polish never precedes engineering evidence.

- [ ] `npm run build`, type check, lint and tests exit 0; the generated API client has no drift.
- [ ] All 3 scenarios play end to end with the LLM provider unreachable and 0 live LLM calls.
- [ ] 100% of cards and drawer views carry the simulation label and a "Recorded LLM response" or "Live" label, asserted by test.
- [ ] Recorded and live latency appear in separate metrics, asserted by test.
- [ ] End-to-end tests for play, drawer and "Run live" (success and failure) pass.

---

### M5 — Hardening and release
Containerize the three services, trace a request across them, load-test the system, write the Phase 3 production evolution ADR from measured evidence, and publish a release whose README leads with results.

- [ ] `docker compose up -d --build` on a clean machine brings every service to healthy.
- [ ] Load test with ≥ 5 concurrency levels *(proposed)* committed to `docs/PERFORMANCE.md`, with the LLM mode stated and the degradation point identified.
- [ ] `docs/ARCHITECTURE.md` contains the Phase 3 ADR citing those results.
- [ ] README numbers match the committed reports exactly.
- [ ] `v0.1.0` tagged; CI green on `main`; 0 licensed data, or recordings derived from it, anywhere in Git history. *(Zero-tolerance — cannot be waived.)*

---

## Documented Misses & Deferrals Log

| Milestone | Criterion | Target Bar | Measured Value | Root Cause & Follow-Up | Evidence Link |
| --- | --- | --- | --- | --- | --- |
| — | *No misses recorded yet.* | — | — | — | — |
