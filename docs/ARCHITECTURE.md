# System Architecture & Decision Records

This document records the structural and architectural decisions behind `flight-disruption-ml-multiagent`. It is maintained alongside the codebase so reviewers can verify that every deviation from a generic single-service backend template is deliberate, scoped, and enforced by automated tests.

For project objectives, empirical benchmarks, and the real-versus-simulated data boundary, see [`docs/SCOPE.md`](SCOPE.md). For raw data traceability and audit results, see [`docs/DATA_SOURCES.md`](DATA_SOURCES.md).

---

## System Topology Overview

The platform decouples deterministic tabular Machine Learning from generative multi-agent orchestration across three runtime layers, two shared pure/cross-cutting packages, and a TypeScript showcase frontend:

```text
+-------------------------------------------------------------------+
| web-ui/  (Vite + React + TypeScript + Tailwind CSS v4, M4)        |
| OpenAPI-generated client (@hey-api/openapi-ts)                    |
+---------------------------------+---------------------------------+
                                  | HTTP (JSON + X-Correlation-ID)
                                  v
+-------------------------------------------------------------------+
| Service: agent-orchestrator  (Layer 3 + mounted Layer 2)          |
|                                                                   |
|  src/agentic_orchestrator/  (Flat functional package, LangGraph)  |
|    - Zero-LLM probabilistic gate (P_cal < t*)                     |
|    - Operational Triage & Contingency/Policy agents (create_agent)|
|    - Isolated langchain.mcp.MCPAdapter (single internal module)   |
|    - Deterministic guardrail barrier & structured JSON synthesizer|
|                                                                   |
|  src/mcp_bridge/            (Flat functional package, FastMCP 4)  |
|    - 5 Pydantic-typed deterministic tools over Streamable HTTP    |
|    - Shares pure rules from src/duty_of_care/                     |
+---------------------------------+---------------------------------+
                                  | Async HTTP (JSON + X-Correlation-ID)
                                  v
+-------------------------------------------------------------------+
| Service: ml-api  (Layer 1 — Strict 4-Layer Clean Architecture)    |
|                                                                   |
|  src/flight_ml/                                                   |
|    presentation   -> FastAPI routes, schemas, OpenAPI, errors     |
|    infrastructure -> Polars, LightGBM + TreeSHAP, MLflow 3 alias  |
|    application    -> Use cases, ports, 2026 holdout firewall      |
|    domain         -> Entities, T-2 h cutoff, targets, t* (stdlib) |
+-------------------------------------------------------------------+

Shared packages:
  src/duty_of_care/ -> Pure ANAC 400/813/819, policy & Spend Control rules (stdlib + Pydantic, zero I/O)
  src/common/       -> Typed fail-fast settings, JSON logging, X-Correlation-ID (no domain logic)
```

---

## ADR-01: Selective Clean Architecture and `src/` Monorepo Layout

| Field | Value |
| --- | --- |
| **Status** | Accepted |
| **Date** | 2026-12-28 |
| **Milestone** | M0 (Pre-M1 Architectural Baseline) |
| **Enforced By** | `tests/architecture/` (`test_import_boundaries.py`, `test_forbidden_apis.py`, `test_dependencies.py`, `test_no_hardcoded_llm.py`, `test_network_isolation.py`) |

### Context

Many Python backend templates default to a single `app/src/` directory with uniform four-layer Clean Architecture (`domain`, `application`, `infrastructure`, `presentation`) applied identically to every subsystem. In `flight-disruption-ml-multiagent`, that uniform pattern would misallocate complexity:

1. **The highest-severity risks sit in the ML engine (`src/flight_ml/`):** silent future leakage past the $T-2\text{ h}$ causal cutoff, contamination of the 2026 blind holdout, train/serve feature drift, and miscalibrated decision thresholds ($t^*$). These invariants must be testable in pure Python without booting FastAPI, MLflow, Polars, or LightGBM.
2. **The MCP bridge (`src/mcp_bridge/`) and agentic orchestrator (`src/agentic_orchestrator/`) have a different risk profile:** they have no transactional database, no ORM, and no vector database / document RAG pipeline. Their primary risks are protocol churn (beta `langchain.mcp`), non-deterministic LLM outputs, numerical drift from tool results, and regulatory/policy hallucinations.
3. **The repository is a multi-package, polyglot monorepo:** it houses five distinct Python packages serving two backend services (`ml-api` and `agent-orchestrator`) alongside a standalone React/TypeScript frontend (`web-ui/`).

Applying four-layer Clean Architecture uniformly across all packages would create empty indirection in thin orchestration layers while obscuring where strict dependency inversion genuinely matters.

---

### Decision 1: Strict 4-Layer Clean Architecture in `src/flight_ml/`

`src/flight_ml/` strictly enforces a four-layer Clean Architecture with inward-only dependencies:

- **`src/flight_ml/domain/` (Python standard library only):** core entities, value objects, the $T-2\text{ h}$ causal cutoff invariant (`cutoff_utc = dep_sched_utc - 2h`), target definitions (`y_sev60` primary; `y_sev45` and `y_del15` benchmarks), trip criticality levels, and the asymmetric relative-cost threshold formula $t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$. Zero framework, ML, or I/O imports are permitted.
- **`src/flight_ml/application/` (Python standard library + `flight_ml.domain` only):** use cases (`PredictTactical`, `ListReplayScenarios`, `FindBackupFlights`), the server-side 2026 holdout firewall rule, and port interfaces for context snapshots, predictors, model registries, and schedule repositories.
- **`src/flight_ml/infrastructure/` (never imports `presentation`):** concrete adapters implementing application ports—Polars sanitization and point-in-time feature pipelines, LightGBM + `FrozenEstimator` calibrator + C++ TreeSHAP (`pred_contrib=True`), atomic MLflow 3 model loading via aliases (`@challenger`/`@champion`), and schedule/replay storage adapters.
- **`src/flight_ml/presentation/`:** CPU-only FastAPI application (`/health`, `/ready`, `POST /v1/predict/tactical`, `GET /v1/replay/scenarios`, `GET /v1/flights/{flight_key}/backups`), HTTP request/response schemas, OpenAPI export, and domain-to-HTTP error mapping.

**Rationale:**
- Protecting the $T-2\text{ h}$ causal boundary, the 2026 holdout firewall, and $t^*$ threshold computation from coupling to Polars, LightGBM, MLflow, and FastAPI ensures that domain and use-case tests run in milliseconds with in-memory fakes and zero external dependencies.
- Infrastructure swaps (e.g., upgrading MLflow 3, changing Polars execution details, or replacing local Parquet snapshots with a live operational feed in production) cannot alter causal invariants or decision rules.

**Automated Enforcement:**
These boundaries are not documentation-only conventions; they are enforced in CI by `tests/architecture/`:
- [`tests/architecture/test_import_boundaries.py`](../tests/architecture/test_import_boundaries.py) parses the AST of every module under `src/` to verify `domain` (stdlib only), `application` (stdlib + `domain` only), `infrastructure` (no `presentation` imports), `duty_of_care` (stdlib + Pydantic only, zero I/O), and isolation of `mcp_bridge`/`agentic_orchestrator` from `flight_ml` internals.
- [`tests/architecture/test_forbidden_apis.py`](../tests/architecture/test_forbidden_apis.py) blocks deprecated/forbidden APIs (`mcp.server.fastmcp`, `create_react_agent`, `transition_model_version_stage`, `cv="prefit"`, `langchain_mcp_adapters`).
- [`tests/architecture/test_dependencies.py`](../tests/architecture/test_dependencies.py) blocks direct dependencies on PostgreSQL drivers, Redis clients, ORMs, vector database clients, and `langchain-mcp-adapters`.
- Every architectural rule includes a negative fixture test proving the check fails when violated.

---

### Decision 2: Flat Functional Packages for `src/mcp_bridge/` and `src/agentic_orchestrator/`

`src/mcp_bridge/` and `src/agentic_orchestrator/` are intentionally structured as **flat, functional packages** rather than four-layer Clean Architecture modules.

**Rationale:**
1. **Pure regulatory and policy rules already live in `src/duty_of_care/`:** ANAC Resolution No. 400/2016 (as amended by Resolutions 813/2026 and 819/2026) passenger rights calculation, corporate travel policy evaluation, and Spend Control pre-authorization simulation are implemented as pure, zero-I/O functions in `src/duty_of_care/` (restricted to the Python standard library and Pydantic, enforced by `tests/architecture/test_import_boundaries.py`). Both `mcp_bridge` tools and `agentic_orchestrator` guardrails share this single source of truth without needing duplicate inner layers.
2. **Protocol/SDK churn is isolated in one module:** the beta `langchain.mcp.MCPAdapter` (`langchain[mcp] >= 1.4.0`) is wrapped behind a single internal module inside `src/agentic_orchestrator/` (enforced by test in M3-06), containing any upstream beta API changes without introducing repository/port boilerplate across every graph node.
3. **No RAG or transactional database exists in Layer 2 or Layer 3:** there are no vector stores, document retrievers, SQL schemas, or transactional aggregates in these packages. Introducing `domain`/`application`/`infrastructure` folders here would create pass-through wrappers with no independent domain invariants to protect.
4. **Strict decoupling from Layer 1 is preserved at the package boundary:** `tests/architecture/test_import_boundaries.py` forbids `src/mcp_bridge/` and `src/agentic_orchestrator/` from importing `flight_ml` internals. `mcp_bridge` consumes Layer 1 exclusively over typed HTTP contracts (FastAPI), and `agentic_orchestrator` consumes deterministic tools exclusively through FastMCP 4 / `MCPAdapter`.

---

### Decision 3: Accepted Trade-Off — LangGraph Coupling in `src/agentic_orchestrator/`

Orchestration wiring—graph state definitions, node transitions, conditional routing, and prebuilt agent construction (`create_agent`)—inside `src/agentic_orchestrator/` is **intentionally coupled to LangGraph 1.x**.

**Why we accept this trade-off:**
Building a bespoke framework-agnostic abstraction over stateful agent graphs adds high maintenance cost for low return when the orchestration layer is thin and deterministic safety lives outside the graph runtime.

**How the coupling is contained:**
1. **Typed MCP tool contracts:** every numerical fact, calibrated probability, TreeSHAP driver, backup flight, ANAC entitlement, policy rule, and Spend Control cap enters the orchestrator through Pydantic-typed FastMCP 4 tools.
2. **Pure-Python gate, guardrail barrier, and validated JSON outputs:** the zero-LLM probabilistic gate ($P_{\text{calibrated}} < t^*$) and the deterministic guardrail barrier run as plain Python functions using `src/duty_of_care/`. Final outputs (the B2B Corporate Travel App proactive alert and the 24/7 Concierge operational dossier) are strictly schema-validated JSON payloads whose numeric and regulatory fields are populated by code from tool outputs rather than free-form LLM text.
3. **60-scenario evaluation suite (`M3-02` / `M3-14`):** agent quality, 100% post-barrier Policy & ANAC compliance, $\ge 99\%$ tool numerical grounding, latency, cost per 1,000 monitored flights, and the mandatory multi-agent vs. single-agent baseline comparison are verified empirically on 60 frozen 2026 holdout scenarios. If LangGraph is ever replaced, the replacement is validated against the exact same typed tool contracts, JSON output schemas, and 60-scenario behavioral benchmark.

---

### Decision 4: Root `src/` Monorepo Layout vs. Single `app/src/` Backend Wrapper

The repository uses a **root `src/` layout** separating five Python packages alongside a sibling `web-ui/` directory:

```text
flight-disruption-ml-multiagent/
├── src/
│   ├── flight_ml/                 # Layer 1: ML Engine (4-layer Clean Architecture)
│   │   ├── domain/
│   │   ├── application/
│   │   ├── infrastructure/
│   │   └── presentation/
│   ├── mcp_bridge/                # Layer 2: FastMCP 4 deterministic tools (flat)
│   ├── agentic_orchestrator/      # Layer 3: LangGraph agents & guardrails (flat)
│   ├── duty_of_care/              # Pure ANAC/policy/Spend Control rules (zero I/O)
│   └── common/                    # Shared settings, JSON logging, correlation IDs
├── web-ui/                        # Standalone Vite + React + TypeScript showcase (M4)
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── architecture/              # Automated boundary, API & compliance enforcement
│   ├── leakage/                   # T-2 h causal & holdout firewall tests
│   └── evals/                     # 60-scenario agent evaluation suite
├── config/                        # Versioned policy, threshold & scenario configs
├── scripts/                       # Reproducible CLI helpers
├── docs/                          # Scope, data sources, ADRs, evals, API, performance
└── data/                          # manifest.json tracked; raw/interim/processed git-ignored
```

**Rationale over a single `app/src/` wrapper:**
- **Polyglot monorepo clarity:** `web-ui/` is a first-class TypeScript/Node.js project consuming the backend OpenAPI contract, while `src/` holds multiple cooperating Python packages deployed as two separate services (`ml-api` and `agent-orchestrator`). Wrapping all Python packages inside `app/src/` implies a single monolithic backend app and adds an unnecessary directory level for multi-package discovery.
- **Standard Python packaging and import hygiene:** a root `src/` layout is the PyPA-recommended structure for preventing accidental imports from the repository working directory during `pytest` runs, works natively with `uv`, `ruff`, and `mypy --strict`, and makes cross-package boundary rules in `tests/architecture/test_import_boundaries.py` explicit and readable.

---

### Package Boundary & Enforcement Matrix

| Package | Architectural Style | Allowed Dependencies | Enforced By |
| --- | --- | --- | --- |
| `src/flight_ml/domain` | Clean Architecture (Layer 1) | Python stdlib only | `test_import_boundaries.py` |
| `src/flight_ml/application` | Clean Architecture (Layer 1) | Python stdlib + `flight_ml.domain` | `test_import_boundaries.py` |
| `src/flight_ml/infrastructure` | Clean Architecture (Layer 1) | Stdlib, `domain`, `application`, `common`, approved ML/data libs; **never** `presentation` | `test_import_boundaries.py`, `test_forbidden_apis.py`, `test_dependencies.py` |
| `src/flight_ml/presentation` | Clean Architecture (Layer 1) | Stdlib, `flight_ml.*`, `common`, FastAPI/Pydantic | `test_forbidden_apis.py`, `test_dependencies.py` |
| `src/duty_of_care` | Pure rules library | Python stdlib (non-I/O) + Pydantic only; **zero I/O** | `test_import_boundaries.py` |
| `src/common` | Cross-cutting utilities | Stdlib + Pydantic settings; no domain/ML/agent logic | `test_no_hardcoded_llm.py` |
| `src/mcp_bridge` | Flat functional package | FastMCP 4 (`>=4,<5`), HTTP client, `duty_of_care`, `common`; **never** `flight_ml` internals | `test_import_boundaries.py`, `test_forbidden_apis.py` |
| `src/agentic_orchestrator` | Flat functional package | LangGraph 1.x, isolated `langchain.mcp.MCPAdapter`, `duty_of_care`, `common`; **never** `flight_ml` internals | `test_import_boundaries.py`, `test_forbidden_apis.py`, `test_no_hardcoded_llm.py` |

---

## Operational Data Availability Assumption: Live Status Feed vs. ANAC VRA Publication Lag

ANAC publishes monthly `Voo Regular Ativo` (VRA) CSV archives retrospectively with an approximate **27-day publication lag** (`ANAC_VRA_PUBLICATION_LAG = 27 days`), and `CANCELADO` rows in VRA carry 100% null actual timestamps (`dep_act_utc`, `arr_act_utc`, `justification`, `dep_status`, `arr_status`).

Consequently, computing point-in-time historical rates (`M1-05`) and $T-2\text{ h}$ network-cascade state (`M1-06`) up to `cutoff_utc = dep_sched_utc - 2h` (`history_lag = 0 days`) relies on an explicit architectural assumption:

1. **Production Serving Assumption (Live Status Feed):** In a live B2B deployment, `ml-api` consumes a real-time flight-status feed (airline operational movement / OOOI telemetry or commercial aviation status stream) delivering actual landing timestamps (`arr_act_utc <= cutoff_utc`) as flights complete, while monthly ANAC VRA releases are used ~27 days later for authoritative delayed label reconciliation and drift governance (`M1-15`, `ADR-02`).
2. **Historical VRA Replay & Cancellation Buffer:** In the local v2.2 showcase over historical ANAC VRA snapshots, operated-flight delay history uses `arr_act_utc <= cutoff_utc - history_lag`, whereas scheduled cancellation history (`vra_scheduled.parquet`) enforces a mandatory **48-hour minimum causal resolution buffer** (`sched_completed_utc <= cutoff_utc - max(history_lag, 48h)`, matching the `+2,880 min` maximum sanitized delay bound) so unresolved same-day flights and late gate cancellations never leak into pre-cutoff cancellation rates.
3. **Empirical Sensitivity Evidence (`M1-05`):** Controlled 12-fold 2025 rolling-origin measurements comparing `history_lag = 0d` against `history_lag = 27d` (recorded in [`docs/DATA_SOURCES.md` Section 10](DATA_SOURCES.md#10-step-1-schedule-calendar--causal-historical-rate-features-and-27-day-lag-sensitivity-m1-05)) show that honoring the 27-day VRA lag without a live feed degrades Step 1 `ROC-AUC` by `-0.0273` (`0.6777 -> 0.6504`), `PR-AUC` by `-0.0173` (`-27.2%` relative), and pooled `Precision@5%` by `-2.28 pp` (`8.22% -> 5.94%`), while flipping the Brier Skill Score negative (`+0.0146 -> -0.0061`).

---

## ADR-02: Phase 3 Production Evolution Plan (Placeholder — M5-05)

| Field | Value |
| --- | --- |
| **Status** | Planned — to be completed in **M5-05** after concurrency load testing (`M5-04`) and 60-scenario evaluations (`M3-14`) |
| **Target Scope** | Multi-tenant B2B production evolution beyond the local-CPU v2.2 baseline |

### Deliberate v2.2 Local-CPU Scope

To remain 100% reproducible on a single local CPU machine without unmotivated operational overhead, v2.2 intentionally uses:
- Local SQLite for MLflow tracking/registry,
- A local JSON file cache for recorded LLM responses,
- Synchronous / bounded-concurrency service execution with three Compose services (`ml-api`, `agent-orchestrator`, `web-ui`), and
- Historical ANAC VRA + NOAA/IEM ASOS-METAR snapshots (no runtime PostgreSQL, Redis, message brokers, or paid live feeds).

None of the Phase 3 target infrastructure is implemented in v2.2.

### Planned ADR-02 Sections (Populated in M5-05)

Once `M3-14` (measured zero-LLM gate filter rate) and `M5-04` (multi-concurrency `grafana/k6` load test in `docs/PERFORMANCE.md`) are completed, this section will be finalized with measured evidence covering:

1. **SQLite $\to$ PostgreSQL Migration Triggers:** concurrent write contention, multi-tenant corporate policy storage, transactional dossier auditing, webhook idempotency keys, and delayed ANAC label reconciliation (~27-day label lag).
2. **Redis & Async Worker Queue Triggers:** real-time $T-2\text{ h}$ traffic bursts (e.g., `APP-SP` airspace closures), asynchronous LLM/agentic callback processing with retries and dead-letter queues (DLQ), distributed rate limiting, and low-latency METAR/schedule caching.
3. **Empirical Capacity Evidence:** exact concurrency degradation point cited from `docs/PERFORMANCE.md` (with LLM execution mode explicitly stated) and the measured zero-LLM gate filter rate from `docs/EVALUATION.md` (revising the "gate filters most flights" assumption if measurements do not support it).
4. **Live Operational-Status Feed Requirement:** specification of the real-time flight-status feed required in production to replace historical ANAC VRA for $T-2\text{ h}$ network-cascade features (cross-referenced with `M1-06`).
