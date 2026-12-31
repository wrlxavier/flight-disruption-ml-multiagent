"""Tests verifying CI workflow, branching documentation, and PR template invariants."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
PR_TEMPLATE_PATH = REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"
CONTRIBUTING_PATH = REPO_ROOT / "CONTRIBUTING.md"


@pytest.mark.architecture
def test_ci_workflow_runs_required_quality_gates_without_secrets() -> None:
    content = CI_WORKFLOW_PATH.read_text(encoding="utf-8")

    # Required quality checks
    assert "ruff check" in content
    assert "ruff format --check" in content
    assert "mypy" in content
    assert "pip-audit" in content
    assert 'pytest -m "unit or architecture or leakage"' in content

    # Pinned uv version and dependency cache enabled
    assert "astral-sh/setup-uv@" in content
    assert re.search(r'version:\s*"\d+\.\d+\.\d+"', content) is not None
    assert "enable-cache: true" in content

    # Zero secrets referenced in CI workflow (no LLM provider API keys)
    assert "secrets." not in content


@pytest.mark.architecture
def test_makefile_exposes_features_target_and_ci_runs_leakage_suite() -> None:
    makefile_content = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "features:" in makefile_content
    assert "flight_ml.infrastructure.features.cli build" in makefile_content
    assert (REPO_ROOT / "tests" / "leakage" / "test_feature_registry_and_anti_leakage.py").is_file()
    assert (REPO_ROOT / "config" / "feature_registry_v1.json").is_file()


@pytest.mark.architecture
def test_pr_template_has_required_checkbox_sections() -> None:
    content = PR_TEMPLATE_PATH.read_text(encoding="utf-8")
    lower = content.lower()

    assert "- [ ]" in content
    assert "tests" in lower
    assert "docs" in lower
    assert "leakage impact" in lower
    assert "evaluation impact" in lower


@pytest.mark.architecture
def test_contributing_documents_branching_merge_flow_and_manual_protection() -> None:
    content = CONTRIBUTING_PATH.read_text(encoding="utf-8")
    lower = content.lower()

    assert "branch naming" in lower
    assert "merge flow" in lower
    assert "branch protection" in lower
    assert "manual" in lower
