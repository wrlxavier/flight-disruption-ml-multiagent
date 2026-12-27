# flight-disruption-ml-multiagent

Pre-flight severe delay risk prediction (T-2h) and proactive corporate travel triage over Brazilian ANAC VRA and METAR data. Calibrated LightGBM with TreeSHAP and MLflow exposed via FastAPI and FastMCP to deterministic LangGraph agents, plus a React TypeScript replay UI.

## Development Setup

Prerequisites: [uv](https://docs.astral.sh/uv/) and Python pinned via `.python-version`.

```bash
# Install project and development dependencies
make install

# Install git pre-commit hooks (Ruff lint/format, mypy, standard file hygiene)
uv run pre-commit install

# Run the full quality gate (lint, format-check, strict mypy, offline test suites)
make check
```

Run `make help` to list all available targets.
