"""Compliance tests verifying scope, data notices, and milestone tracker invariants."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCOPE_PATH = REPO_ROOT / "docs" / "SCOPE.md"
NOTICE_PATH = REPO_ROOT / "NOTICE.md"
MILESTONES_PATH = REPO_ROOT / "MILESTONES.md"


@pytest.mark.architecture
def test_scope_document_commits_out_of_scope_boundary_and_replay_statement() -> None:
    assert SCOPE_PATH.exists(), "docs/SCOPE.md must be committed."
    content = SCOPE_PATH.read_text(encoding="utf-8")
    lower = content.lower()

    assert "explicitly out of scope" in lower
    assert "real data vs. simulated b2b layer" in lower
    assert "agenda criticality" in lower
    assert "fare classes" in lower
    assert "brl" in lower
    assert "what if this system were operating today" in lower
    assert "current rules to historical flights" in lower


@pytest.mark.architecture
def test_notice_covers_all_required_sources_and_non_claims() -> None:
    assert NOTICE_PATH.exists(), "NOTICE.md must exist at repository root."
    content = NOTICE_PATH.read_text(encoding="utf-8")
    lower = content.lower()

    for required_term in (
        "anac vra",
        "anac resolutions",
        "400/2016",
        "813/2026",
        "noaa",
        "iem",
        "asos-metar",
        "ourairports",
        "holiday",
        "simulated",
        "agenda criticality",
        "fare classes",
        "brl",
        "what if this system were operating today",
    ):
        assert required_term in lower, f"NOTICE.md missing required disclosure: {required_term!r}"


@pytest.mark.architecture
def test_milestones_tracker_contains_status_table_exit_criteria_and_miss_rule() -> None:
    assert MILESTONES_PATH.exists(), "MILESTONES.md must exist at repository root."
    content = MILESTONES_PATH.read_text(encoding="utf-8")
    lower = content.lower()

    for milestone_heading in (
        "### m0 —",
        "### m1 —",
        "### m2 —",
        "### m3 —",
        "### m4 —",
        "### m5 —",
    ):
        assert milestone_heading in lower, f"Missing milestone section {milestone_heading!r}"

    assert "status overview" in lower
    assert "closing a milestone with a documented miss" in lower
    assert "zero-tolerance" in lower
    assert "what if this system were operating today" in lower
