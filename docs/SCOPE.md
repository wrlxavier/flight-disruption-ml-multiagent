# Project Scope (v2.2): Predictive Aviation Risk & Duty of Care Orchestrator for Corporate Travel

**Status:** Ready for implementation (v2.2)  
**Reference Date:** December 26, 2026  
**Target Execution:** 100% local CPU for data, ML, and services (Python 3.12+ · `uv` · Polars · LightGBM + C++ TreeSHAP · MLflow 3 · FastAPI · FastMCP 4 · LangChain + LangGraph · React + TypeScript · Lightweight Docker Compose)

### Changes from v2.1
* MLflow Model Registry **stages** (`Staging`/`Production`), deprecated since MLflow 2.9, replaced by **aliases** (`@challenger`/`@champion`).
* Live demo now uses **recorded LLM responses** by default, with on-demand live execution for a single card.
* Agent-to-tool integration moved from the legacy `langchain-mcp-adapters` package to `langchain.mcp`, on FastMCP 4.
* ANAC rules corrected against the compiled text of Resolution 813/2026 (as amended by Resolution 819/2026).
* Technology baseline and version pinning rules added (Section 6).

---

## 1. Business Objective and Operational Decision

This project evolves the v1 predictive engine into a decoupled **Predictive Duty of Care platform for B2B Corporate Travel**, combining calibrated production tabular Machine Learning with a Multi-Agent Systems layer driven by deterministic tools and strict guardrails (without document RAG).

The system operates specifically within the **critical window of less than 48 hours before boarding ($T-2\text{ h}$)**: the interval where conventional online self-rebooking flows cease to operate and flight monitoring typically acts only reactively after the airline declares a delay. At 2 hours prior to scheduled departure, the ML engine estimates the calibrated probability of a **severe arrival delay exceeding 60 minutes**, conditioned on the flight being operated:

$$P(\text{arrival\_delay} > 60\text{ min} \mid \text{OPERATED},\; \mathcal{F}_{T-2\text{h}})$$

### Supported Operational Decisions at $T-2\text{ h}$
* **Proactive triage under finite capacity ($\text{Precision@}K$):** prioritize the most exposed corporate travelers before 24/7 support queues (Concierge) become saturated.
* **Parameterizable decision rule by trip criticality:** the calibrated probability triggers proportional intervention levels via an optimal asymmetric relative-cost threshold:
  $$t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$$
  differentiating routine trips from non-postponable executive commitments or tight connections.
* **Proactive contingency planning:** identify real alternative flights on the same-day schedule (including flexibility across airports within the same metropolitan area in SP and RJ) or trigger an overnight stay workflow for evening flights ($\ge 18\text{h}$ BRT).
* **Regulatory compliance and spend control:** compute current passenger rights under **ANAC Resolution No. 400/2016, as amended by Resolution No. 813/2026** (see rules below) and simulate temporary corporate card limit pre-authorization (Spend Control).

### ANAC Rules Implemented (in force on the Reference Date)
| Rule | Condition | In force since |
|---|---|---|
| Meals | Waiting time **over** 2 h | Unchanged condition |
| Accommodation + airport transfer | Waiting time **over** 4 h **and** an overnight stay is needed. Passengers residing in the origin city may receive home transfer instead | Unchanged condition |
| Re-accommodation, refund, or alternative transport | Delay over 4 h or cancellation | Unchanged condition |
| Reimbursement of receipts (Art. 27-B), paid within 7 days of proof | **Exceptional only:** when airport infrastructure limits, proven lack of local suppliers, or unforeseeable emergencies prevent material assistance | 2026-10-26 |
| Communication assistance after 1 h | **Repealed** | 2026-10-26 |
| Expanded duty to inform (status, updated departure estimate, alternatives, how to obtain assistance, timestamp of last update on digital channels) | Delay, cancellation, interruption, or denied boarding | 2026-11-25 |

* Rights depend on the **actual waiting time or event**, never on the model's predicted probability. Before a delay occurs, the system presents them as conditional entitlements.
* The replay applies **current rules to historical flights** (a "what if this system were operating today" simulation). The UI must state this.
* Special provisions for passengers with disabilities or reduced mobility must be covered or explicitly listed as a limitation.

#### Canonical Replay Statement (Reused by the UI)
> **Historical Replay Disclaimer:** This replay applies current regulatory rules (ANAC Resolution No. 400/2016 as amended by Resolution No. 813/2026) and simulated corporate travel policies to historical 2026 flights as a "what if this system were operating today" simulation.

### Scope Decisions Grounded in Empirical Validation (2023–2025)
* **Why `y_sev60` ($> 60\text{ min}$) replaces `y_del15` ($> 15\text{ min}$):** in the clean v1 population, 49.70% of `y_del15` positives fall between 16 and 31 minutes (operational noise with no impact on meetings or ANAC rights). In the 2025 validation, `y_sev60` showed a prevalence of **2.79%**, a conditional probability of **32.00%** of escalating to $\ge 120\text{ min}$ (vs. 21.13% for `y_sev45`), stronger top-of-list concentration (**4.12x** PR-AUC lift at Step 3), and superior raw calibration ($\text{ECE} = 0.00064$). `y_del15` and `y_sev45` remain logged in MLflow strictly as comparative benchmarks.
* **Why the static Checkout model (Step 1) was discarded as a product:** in the 2025 validation benchmark, Step 1 (schedule and historical features only) achieved $\text{ROC-AUC} = 0.6387$, $\text{Precision@5\%} = 5.92\%$, and a **negative Brier Skill Score ($-0.0082$)** under regime shift, whereas Step 3 at $T-2\text{ h}$ jumped to $\text{ROC-AUC} = 0.7213$, $\text{Precision@5\%} = 13.59\%$, and $\text{BSS} = +0.0418$. Step 1 is retained in the MLflow ablation ladder to empirically document why probabilistic inference was concentrated at $T-2\text{ h}$.
* **Handling of cancellations (`DI == '0'`):** an audit of the 46 raw CSVs and 60,697 cancelled flights (2023–2025) confirmed that `justificativa`, `sit_partida`, `sit_chegada`, `dep_act`, and `arr_act` are 100% null, with no metadata separating advance commercial cancellations from day-of-flight disruptions. Cancellations are **not** merged into the $T-2\text{ h}$ target; they remain monitored as a censoring rate and exposed as an auxiliary causal historical rate per route/airline.

### Explicit Boundary: Real Data vs. Simulated B2B Layer
* **100% Real (Empirical) Layer:** ANAC VRA flights (Jan/2023–Oct/2026), NOAA/IEM ASOS-METAR weather bulletins, OurAirports aerodromes, holidays calendar, current legal rules of ANAC Resolution 400/813, and candidate backup flights extracted directly from that day's real VRA schedule.
* **Simulated B2B Layer (explicitly labeled in code and UI):** corporate policies structured in JSON/YAML (caps by role, approval tiers, Spend Control rules), fictional executive traveler profiles (names, generic avatars, B2B company affiliations), traveler agenda criticality profiles, and fare classes (Light/Flex) for contingency simulation. The system does **not** claim audited financial savings in BRL (R$).

---

## 2. Data Sources, Sanitization, and Audited Fixes

All sources, licenses (prohibiting versioning of raw/derived ANAC and IEM CSVs in Git; traceability via `manifest.json` with SHA-256), and v1 sanitization rules are fully preserved (`Tipo Linha == 'N'`, `orig`/`dest` in BR via OurAirports, `Código DI == '0'`, `REALIZADO`, `arr_delay_min` and `dep_delay_min` in $[-120, +2880]$, `dur_act_min` in $[10, 720]$, uniform $\text{BRT} \to \text{UTC}$ conversion with $+3\text{ h}$, and deterministic deduplication). See [`NOTICE.md`](../NOTICE.md) for source attribution and licensing terms.

### Mandatory Fixes Revealed by the Empirical Audit
1. **Trailing whitespace in `skyc1 == 'VV '` in METAR:** all 12,843 vertical visibility records in `iem_metar_br.parquet` are stored with a trailing space (`'VV '`). Applying `.str.strip_chars()` before computing `ceiling_ft` is mandatory to avoid dropping dense fog records.
2. **Upper cloud layers in METAR:** the IEM ingestion parser must retain not only `skyc1`/`skyl1`, but also subsequent layers (`skyc2..4` / `skyl2..4`) to accurately compute the operational ceiling (`BKN`, `OVC`, `VV`) when layer 1 is `FEW`/`SCT`.
3. **Strict cutoff by `dep_sched` at the October/2026 boundary:** the file `VRA_2026_10.csv` contains 1 record (`GLO 7756`, `SBMO -> SBJP`) with `dep_sched` at `2026-11-01 01:00:00`. All splits must explicitly filter by the scheduled timestamp, never by the monthly filename.

---

## 3. Anti-Leakage Causal Boundary ($T-2\text{ h}$), Validation, and MLOps

### Temporal Split Protocol and Holdout Firewall
* **Initial training (2023-01-01 to 2024-12-29 BRT):** ~1.50M clean flights after a **48-hour purge** at the boundary (ensuring 0 training flights arrive in 2025).
* **Rolling-origin validation (Jan/2025–Dec/2025):** 769,429 clean flights, used exclusively for feature selection, hyperparameters, ablation ladder (Step 0 $\to$ 3), and post-hoc calibration (isotonic/Platt).
* **Blind holdout (out-of-time, Jan/2026–Oct/2026):** 646,115 clean flights, strictly reserved for final blind evaluation and the UI operational replay mode.

### Reference Benchmark Already Validated in 2025 (LightGBM, CPU)
* **Step 3 (`y_sev60`, 55 causal features + METAR `tolerance="2h"`):** $\text{PR-AUC} = 0.1149$ ($4.12\times$ over $2.79\%$ prevalence), $\text{ROC-AUC} = 0.7213$, $\text{Brier} = 0.02596$ ($\text{BSS} = +0.0418$), $\text{ECE} = 0.00064$, $\text{Precision@5\%} = 13.59\%$.
* **Native local explainability on CPU:** LightGBM with `pred_contrib=True` (C++ TreeSHAP) delivers the top-3 causal factors per flight in **4.60 ms (P95)** on 1 CPU thread (vs. **0.06 ms** without SHAP), enabling real-time quantitative justifications for the agents.

### Lean MLOps (Local MLflow 3, No DVC)
* **Tracking and registry:** MLflow 3 with a local SQLite backend logs the complete ablation ladder (Step 0 $\to$ 3), target comparison (`y_del15` vs. `y_sev45` vs. `y_sev60`), and calibration curves.
* **Promotion by alias (no stages):** each candidate version receives `@challenger`. After passing the promotion checks, `@champion` is reassigned to that version. Rollback reassigns `@champion` to the previous version. `transition_model_version_stage()` must not be used.
* **Atomic serving artifact:** the model and its calibrator are packaged in the same registered version, so one alias move promotes both. The API loads `models:/<model-name>@champion` and exposes the resolved version number in `/ready`.
* **Lineage:** version tags link each model to the SHA-256 hashes in `manifest.json`.
* **Calibration implementation:** if scikit-learn is used, wrap the fitted model in `FrozenEstimator`. `cv="prefit"` is deprecated and must not be used.
* **Drift & Regime Shift Monitoring (2024–2025):** PSI/KS routines, *prior shift*, and delayed reconciliation after *label lag* (~27 days from ANAC), using the Salgado Filho closure (`SBPA`, May–Oct/2024) and the Voepass suspension/revocation (`PTB`, Mar–Jun/2025) exclusively in the drift governance tab.

---

## 4. Decoupled Architecture: Clean Architecture + FastMCP + Multi-Agent Systems

The architecture enforces strict isolation between the deterministic predictive core and the generative agentic layer, with no vector database or document RAG.

### Layer 1: ML Engine (`src/flight_ml/`, Clean Architecture)
* `domain`: entities, $T-2\text{ h}$ causal cutoff invariants, and $t^*$ threshold computation. Zero framework imports.
* `application`: use cases and ports for context snapshot, predictor, and MLflow registry.
* `infrastructure`: Polars adapters, LightGBM + calibrator + C++ TreeSHAP pipeline, and atomic loading from the MLflow Registry by alias.
* `presentation`: CPU-based **FastAPI** API (`/health`, `/ready`, `POST /v1/predict/tactical`, `GET /v1/replay/scenarios`) with correlation ID and structured JSON logging. An automated test ensures that `domain` and `application` do not import external libraries.

### Layer 2: Deterministic Bridge (FastMCP 4)
A thin **FastMCP** server (`from fastmcp import FastMCP`), served over Streamable HTTP, consumes the FastAPI API and exposes 5 Pydantic-typed deterministic tools:
1. `predict_tactical_disruption`: returns $P_{\text{calibrated}}$, threshold $t^*$, `metar_missing` flag, top-3 TreeSHAP drivers, and the route's causal historical cancellation rate.
2. `evaluate_corporate_policy`: validates client JSON rules (agenda criticality, rebooking cap, approval tier, and Spend Control limits).
3. `compute_anac_400_813_rights`: deterministic calculator for the rules table in Section 1. Receives waiting time, event type, overnight need, and ruleset date as explicit inputs.
4. `find_real_backup_flights`: queries real subsequent flights in the same-day VRA schedule within $[\text{dep\_sched} + 1\text{ h},\; \text{dep\_sched} + 6\text{ h}]$ with **metropolitan flexibility** (`SBSP`/`SBGR`/`SBKP` and `SBRJ`/`SBGL`, which raises coverage from 56.68% to **70.78%**) and flags overnight stay requirements for evening flights ($\ge 18\text{h}$ BRT) with no same-day alternative.
5. `simulate_spend_control_preauth`: calculates temporary corporate card limit extensions per allowed category (meals/hotel/transfer).

### Layer 3: Multi-Agent Systems (`src/agentic_orchestrator/`, LangGraph Without RAG)
**Tool integration:** agents load the MCP tools through `langchain.mcp.MCPAdapter` (`langchain[mcp] >= 1.4.0`). This namespace is in beta, so the version is locked and the adapter is isolated behind a single internal module. Do not add the legacy `langchain-mcp-adapters` package. Where a prebuilt agent is needed, use `create_agent`, not the deprecated `create_react_agent`.

1. **Deterministic Probabilistic Gate (Zero LLM):** immediately terminates any flight below $t^*(\text{criticality})$, avoiding LLM cost and latency on events without actionable risk.
2. **Operational Triage Agent:** analyzes $P_{\text{calibrated}}$, `metar_missing`, and TreeSHAP drivers to classify the nature of the risk (local weather vs. network cascade effect) and query real alternatives via `find_real_backup_flights`.
3. **Contingency & Corporate Policy Agent:** cross-references the operational scenario with `evaluate_corporate_policy`, `compute_anac_400_813_rights`, and `simulate_spend_control_preauth` to structure a proportional action plan (preventive alert, metropolitan alternative, or overnight stay + ANAC assistance protocol).
4. **Deterministic Guardrail Barrier (Pure Python):** validates 100% of decisions before the final response. It blocks promises outside ANAC Resolution 400/813 (e.g., the repealed 1h communication assistance, or receipt reimbursement presented as a general right), vetoes online self-rebooking suggestions $< 48\text{ h}$, enforces Spend Control approval caps, and requires an explicit warning when `metar_missing == 1`.
5. **Structured Synthesizer:** generates two validated JSON payloads: a proactive alert structured for the **B2B Corporate Travel App** (including a `last_updated_at` timestamp) and a pre-filled operational dossier for escalation to the **24/7 Concierge**.

**LLM configuration:** provider and model identifier are set by configuration, never hardcoded, and are recorded with every response and evaluation run. The specific model is an open decision to be made through the eval suite.

### Systematic Evaluation (Evals), Latency, and Cost
Automated suite across **60 real scenarios from the 2026 holdout** measuring:
* **Mandatory Multi-Agent vs. Single-Agent Baseline comparison:** quantitative measurement of quality and policy-adherence differences against a simple single-LLM-call workflow, reported whatever the outcome.
* **Reliability metrics:** Policy & ANAC Compliance Rate (100% target enforced by the deterministic barrier), Tool Numerical Grounding ($\ge 99\%$ with zero numerical divergence from MCP tools), and LLM Gating Savings (% of flights filtered at zero cost).
* **Local CPU SLO targets:** P95 ML + TreeSHAP $< 25\text{ ms}$, P95 MCP Tools $< 50\text{ ms}$, P95 agentic flow $< 2.2\text{ s}$ (provisional until measured with the chosen model), and reported cost per 1,000 monitored flights.
* **Live calls only:** quality, latency, and cost evaluations call the LLM for real. Recorded responses are never used to report these numbers.

---

## 5. Frontend Showcase (React + TypeScript) and Blind Replay Firewall

Lightweight **Vite + React + TypeScript + Tailwind CSS v4** application with an OpenAPI-generated client (`@hey-api/openapi-ts`), acting as an operational showcase for live technical walkthroughs. The frontend enforces a **strict temporal firewall**: only flights from the blind holdout (Jan/2026–Oct/2026) can be loaded into the operational simulator.

**Implementation Sequencing Rule:** The frontend showcase is intentionally built **after** the core ML pipeline, FastAPI service, FastMCP bridge, LangGraph orchestrator/guardrails, and 60-scenario eval suite pass validation, ensuring engineering rigor precedes UI polish.

### Tab 1: Predictive Duty of Care (2026 Blind Replay & Live Triage Funnel)
Provides a deterministic **"Play" batch replay mode** over **3 validated real crisis scenarios** from 2026 (2026-07-17 was discarded during the audit for having only 35 delays $> 60\text{ min}$ and clear skies at the hubs):
1. **2026-04-09, São Paulo airspace closure (`APP-SP`):** 458 flights $> 60\text{ min}$ and 171 cancellations, with **68.3% (313 flights)** having `cutoff_utc > 13:00 UTC` (after the 09:30 BRT incident). Demonstrates the power of network cascade features on afternoon flights where purely weather-based models fail.
2. **2026-06-24 to 2026-06-26, severe fog at Viracopos (`SBKP`) and Congonhas (`SBSP`):** 318 flights $> 60\text{ min}$ and 245 cancellations, with 100% METAR coverage and visibility dropping to $0.06\text{ SM}$ (`SBSP`) and $0.19\text{ SM}$ (`SBKP`). Demonstrates sensitivity of `has_fog_mist`, `ceiling_ft` (fixed for `'VV '`), and TreeSHAP explainability.
3. **2026-09-26, fog in SP with severe cascade at Confins (`SBCF`):** 299 flights $> 60\text{ min}$, 141 $> 120\text{ min}$, and 203 cancellations. Confins led national impact (67.1% disruption) despite clear local skies ($6.21\text{ SM}$), demonstrating network propagation and metropolitan alternative recommendations across `SBSP`/`SBGR`/`SBKP`.

### Replay Execution Mode: Recorded LLM Responses + One Live Card
The demo must not depend on network availability or provider rate limits.

* **What runs live during "Play":** feature snapshot, ML inference, TreeSHAP, the probabilistic gate, and the guardrail barrier.
* **What is recorded:** LLM outputs, produced beforehand by the real agent pipeline (`make record`) and stored in a **local file cache** (JSON). No Redis.
* **Cache key:** hash of flight inputs, tool outputs, prompt version, policy version, and model identifier. A key mismatch is a visible cache miss, never a silent reuse of a stale response.
* **Honest labeling:** cards and drawer show **"Recorded LLM response"** with model and recording timestamp, or **"Live"**.
* **One live card on demand:** a **"Run live"** action re-executes the agent flow for the selected flight and shows its real latency. On timeout or provider error, the UI keeps the recorded response and says so.
* **Telemetry separation:** recorded and live latency are never mixed in the same metric.
* **Data licensing:** recordings contain data derived from ANAC/IEM sources, so they are git-ignored unless the source licenses are confirmed to allow versioning.

#### Operational Funnel & B2B Corporate App Showcase UX
* **Live Triage Funnel:** Replays a deterministic batch of real flights from the selected crisis day, displaying traveler cards (circular generic/AI-generated avatars, fictional executive names, simulated B2B company profiles, flight metadata) as they progress through three operational lanes: **Discarded (Zero LLM)**, **Alerted**, and **Escalated to 24/7 Concierge**.
* **Live Operational Telemetry Bar:** Tracks batch metrics during replay: LLM gating savings (% filtered at zero cost), P95 ML + TreeSHAP latency, active `metar_missing` warnings, and distribution of metropolitan vs. overnight recommendations.
* **Right-Side Interactive Drawer (Two-View Operational Inspector):** Clicking any traveler card opens a right-side drawer rendering the two validated JSON payloads from the Layer 3 Synthesizer:
  1. **Traveler View, B2B Corporate Travel App Preview:** Simulates the executive's corporate travel app notification screen displaying the proactive disruption alert, TreeSHAP-grounded root cause, real backup flight options (or overnight protocol), ANAC 400/813 rights summary, and pre-approved Spend Control limits. Includes a non-transactional **"Request Concierge Intervention"** button that switches to the Concierge view (explicitly no bidirectional chat and no $< 48\text{ h}$ online self-rebooking).
  2. **Operations View, 24/7 Concierge Pre-Filled Dossier:** For escalated cases, displays the complete structured operational dossier ready for immediate human resolution (risk score, causal drivers, validated backup flights, policy caps, ANAC rights checklist, and pre-auth parameters).
* **Honest Simulation Badge:** Every card and drawer carries a clear label indicating that traveler identities, avatars, and B2B corporate profiles are simulated on top of real 2026 ANAC VRA flight records.

### Tab 2: MLOps Governance & Drift Lab (2024–2026)
Displays the ablation ladder logged in MLflow (including the quantitative justification for discarding Step 1 for checkout), calibration curves on the 2026 holdout, and historical drift analysis (`SBPA` closure in 2024 and `PTB` exit in 2025, strictly outside the replay simulator).

---

## 6. Engineering Standards, Deliberate Simplifications, and Production Evolution Plan

### Included Standards
* `uv` (`pyproject.toml` + `uv.lock`, Python 3.12+), standardized `Makefile` (`install`, `check`, `lint`, `format`, `typecheck`, `test`, `record`), `ruff`, `mypy`, `pytest` (unit, architectural boundary, anti-leakage, and evals), `pre-commit`, and GitHub Actions CI.
* Lightweight CPU `compose.yaml` (`ml-api`, `agent-orchestrator`, `web-ui`).
* Evidence-driven documentation in `docs/` (`SCOPE.md`, `DATA_SOURCES.md`, `ARCHITECTURE.md`, `EVALUATION.md`, `API.md`, `PERFORMANCE.md`), `MILESTONES.md`, and `NOTICE.md`.
* CI tests run against recorded LLM fixtures (synthetic flight data only in Git), with no API key required.

### Technology Baseline and Pinning
| Component | Baseline | Note |
|---|---|---|
| Python | 3.12+ | Exact interpreter pinned in `.python-version` |
| MLflow | 3.x | Aliases, not stages |
| FastMCP | `>=4,<5` | Built on MCP Python SDK v2; do not import `mcp.server.fastmcp` |
| LangChain | `langchain[mcp] >= 1.4.0` | `langchain.mcp` is beta |
| LangGraph | 1.x | Graph orchestration |
| Node.js | 24 LTS | `@hey-api/openapi-ts` requires at least 22.13 |
| `@hey-api/openapi-ts` | Exact version | Pre-1.0, breaking changes between minor versions |
| Tailwind CSS | 4.x | |

Exact resolved versions live in `uv.lock` and the frontend lockfile. Upgrades are deliberate and validated by the test and eval suites.

### Deliberate Local-CPU Scope vs. Production Evolution Plan (Phase 3 ADR)
To keep v2.2 reproducible on a single local machine and avoid unmotivated infrastructure overhead (*over-engineering*), this version intentionally uses **local SQLite for MLflow**, a **file cache for recorded LLM responses**, and **synchronous/bounded-concurrency execution** without PostgreSQL, Redis, or distributed message brokers. This trade-off is viable because: (a) the workload is a deterministic local evaluation/replay showcase with no transactional state or real concurrent traffic, and (b) the zero-LLM probabilistic gate is designed to filter most flights before agentic invocation (to be confirmed by measurement).

To ensure production readiness is explicitly engineered rather than ignored, **`docs/ARCHITECTURE.md` must include a dedicated Production Evolution Plan (Phase 3 ADR)** mapping the exact technical triggers and target architecture for multi-tenant B2B scale:
* **SQLite $\to$ PostgreSQL:** triggered by concurrent write contention, multi-tenant corporate policy storage, transactional dossier auditing, webhook idempotency keys, and delayed ANAC label reconciliation (~27-day lag).
* **Addition of Redis & Async Worker Queues:** triggered by real-time $T-2\text{ h}$ traffic bursts (e.g., `APP-SP` airspace closures), asynchronous LLM/agentic callback processing with retries and dead-letter queues (DLQ), distributed rate limiting, and low-latency METAR/schedule caching.

**Evidence requirement:** after the core is validated, run a simple load test with increasing concurrent requests, record in `docs/PERFORMANCE.md` where latency degrades, and cite those results in the ADR. Because recorded or stubbed LLM calls do not reproduce provider latency and rate limits, the report must state which mode was used.

### Explicitly Out of Scope for v2.2
* **Checkout predictive model (Step 1 in production):** discarded based on empirical evidence ($\text{BSS} < 0$ in 2025 and excessive reliance on simulated fares).
* **Vector database and document RAG:** out of scope to avoid redundancy with the existing portfolio and maintain focus on probability-driven agents and deterministic tools.
* **Heavy runtime infrastructure and paid integrations:** DVC alongside MLflow, runtime PostgreSQL/Redis daemons, Kubernetes, Airflow/Kafka, JWT/multi-tenant authentication, bidirectional chat/self-rebooking execution, and paid GDS or card-issuer APIs. LLM API usage is the only external paid dependency that may be required.
