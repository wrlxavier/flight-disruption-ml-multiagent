# Contributing to `flight-disruption-ml-multiagent`

Thank you for contributing. This document defines the local setup, branching model, merge flow, and manual GitHub branch-protection settings for this repository.

## Local Setup and Quality Gate

Prerequisites: [uv](https://docs.astral.sh/uv/) (exact version pinned in CI) and Python pinned in `.python-version`.

```bash
make install
uv run pre-commit install
make check
```

Every pull request must pass `make check` (Ruff lint, Ruff format check, strict `mypy`, and offline `unit`, `architecture`, and `leakage` test suites) plus the dependency vulnerability audit (`pip-audit`) in GitHub Actions. CI runs without any LLM provider secret and without real ANAC/IEM datasets.

## Branching Model

This repository maintains three long-lived branches and short-lived topic branches:

| Branch | Purpose | Receives Merges From |
| --- | --- | --- |
| `dev` | Active integration branch for milestone work | Topic branches via pull request |
| `staging` | Pre-release verification and milestone stabilization | `dev` via pull request |
| `main` | Release branch (tagged releases such as `v0.1.0`) | `staging` via pull request (or urgent hotfixes back-merged to `staging` and `dev`) |

### Branch Naming

Create topic branches from `dev` using a lowercase `<type>/<scope-slug>` format:

- `feat/<milestone>-<short-slug>` — new features (e.g., `feat/m1-vra-sanitization`)
- `fix/<milestone>-<short-slug>` — bug fixes (e.g., `fix/m1-metar-vv-strip`)
- `chore/<milestone>-<short-slug>` — tooling, CI, dependencies, housekeeping (e.g., `chore/m0-project-bootstrap-and-ci`)
- `docs/<milestone>-<short-slug>` — documentation updates (e.g., `docs/m0-data-sources`)
- `test/<milestone>-<short-slug>` — test-only additions or hardening (e.g., `test/m1-leakage-suite`)
- `refactor/<milestone>-<short-slug>` — non-functional code restructuring

## Commit and Merge Flow

1. **Branch from `dev`**: pull the latest `dev` and create a topic branch following the naming convention above.
2. **Make atomic commits**: use [Conventional Commits](https://www.conventionalcommits.org/) in English and reference the issue ID in brackets, for example:
   - `feat(api): add tactical prediction endpoint [M2-04]`
   - `test(architecture): enforce import boundaries and forbidden APIs [M0-03]`
   - `ci(github): add secretless quality workflow and branching guide [M0-04]`
3. **Run the quality gate locally**: verify `make check` exits 0 and confirm via `git status` that no raw/derived ANAC/IEM data, MLflow stores, `.env` files, or real-data LLM recordings are staged.
4. **Open a pull request into `dev`**: fill out every section of `.github/PULL_REQUEST_TEMPLATE.md` (Tests, Docs, Leakage Impact, Evaluation Impact).
5. **Pass CI and review**: wait for the `CI` workflow to turn green before merging into `dev`.
6. **Promote across environments**: once milestone exit criteria are satisfied on `dev`, open a promotion PR from `dev` to `staging`, verify end-to-end checks, and then open a release PR from `staging` to `main`.

## Branch Protection (Manual GitHub Setting)

Branch protection is **not** managed by workflow code; repository maintainers must configure it manually in GitHub under **Settings -> Branches** (or **Settings -> Rules -> Rulesets**) for `main`, `staging`, and `dev`:

1. **Require a pull request before merging**: disallow direct pushes to `main` and `staging` (and `dev` once team collaboration begins).
2. **Require status checks to pass before merging**:
   - Enable **Require branches to be up to date before merging**.
   - Add the required check: `Lint, typecheck, audit, and offline tests` (from `.github/workflows/ci.yml`).
3. **Block destructive history changes**: disallow force pushes and branch deletions on `main`, `staging`, and `dev`.
4. **Require conversation resolution** before merging PRs into `staging` and `main`.

## Non-Negotiable Repository Rules

- **Clean Architecture & Forbidden APIs**: verified automatically by `tests/architecture/`.
- **Causal Integrity (T-2 h)**: never use post-cutoff fields or 2026 blind holdout data for feature selection, hyperparameters, prompts, or threshold tuning.
- **No Secrets or Licensed Data in Git**: never commit `.env`, API keys, raw/interim/processed ANAC/IEM datasets, MLflow databases/artifacts, or LLM recordings derived from real data.
