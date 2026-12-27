## Summary

<!-- Briefly describe what this pull request changes and why. -->

- Related issue(s): <!-- e.g. Closes #12 / [M0-04] -->

## Changes

-

## Verification Checklist

### Tests
- [ ] `make check` exits 0 locally (Ruff lint, format check, strict mypy, and offline `unit`, `architecture`, and `leakage` suites).
- [ ] New or updated behavior is covered by tests; outbound network remains blocked in `unit`, `architecture`, and `leakage` tests.
- [ ] Integration tests (`make test-integration`) pass (or not applicable to this change).

### Docs
- [ ] Relevant documentation (`README.md`, `CONTRIBUTING.md`, `docs/*`, `MILESTONES.md`, or OpenAPI schema) is updated, or no documentation change is needed.
- [ ] Any simulated data, assumption, or limitation introduced is explicitly labeled.

### Leakage Impact
- [ ] Confirmed the T-2 h causal boundary (`cutoff_utc = dep_sched_utc - 2h`) is preserved; no post-cutoff fields or outcomes are read for features, splits, replay selection, or backup filtering.
- [ ] Confirmed 2026 blind holdout data was not used to tune features, hyperparameters, prompts, or thresholds.
- [ ] Anti-leakage tests were added or updated (or confirmed this change has no leakage surface).

### Evaluation Impact
- [ ] Model metrics, calibration, guardrail compliance, or agent evaluation reports were updated with honest measurements (or confirmed this change has no evaluation impact).
- [ ] No quality gate, metric floor, or guardrail rule was relaxed to make a check pass.
- [ ] No secrets, raw/derived ANAC/IEM data, MLflow artifacts, or real-data LLM recordings are included in this PR.
