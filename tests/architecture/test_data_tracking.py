"""Compliance tests for data Git-tracking boundaries, committed manifest, and data docs.

Enforced rules:
1. Zero files under ``data/raw/``, ``data/interim/``, or ``data/processed/``
   (except ``.gitkeep``) are tracked by Git.
2. ``data/manifest.json`` is committed, conforms to the expected schema, covers
   all 46 monthly ANAC VRA files (Jan/2023-Oct/2026), ``ourairports/airports.csv``,
   and Brazilian-only IEM ASOS-METAR stations, and matches the installed pinned
   ``holidays`` package version.
3. ``docs/DATA_SOURCES.md`` documents source URLs, expected folder layout,
   availability failures, and manual placement instructions.
"""

from __future__ import annotations

import importlib.metadata
import re
import subprocess
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import pytest

from flight_ml.infrastructure.data.manifest import (
    DEFAULT_MANIFEST_REL_PATH,
    EXPECTED_VRA_MONTHS,
    MANIFEST_SCHEMA_VERSION,
    OURAIRPORTS_REL_PATH,
    SOURCE_ANAC_VRA,
    SOURCE_IEM_ASOS_METAR,
    SOURCE_OURAIRPORTS,
    read_manifest,
    vra_relative_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / DEFAULT_MANIFEST_REL_PATH
DATA_SOURCES_DOC = REPO_ROOT / "docs" / "DATA_SOURCES.md"

PROTECTED_DATA_PREFIXES: tuple[str, ...] = (
    "data/raw/",
    "data/interim/",
    "data/processed/",
)
# Brazilian ICAO location indicator prefixes assigned by ICAO (Doc 7910).
BRAZILIAN_ICAO_PREFIXES: tuple[str, ...] = ("SB", "SD", "SI", "SJ", "SN", "SS", "SW")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def find_tracked_data_files(tracked_paths: Iterable[str]) -> list[str]:
    """Return any tracked path under protected data directories other than ``.gitkeep``."""
    violations: list[str] = []
    for raw_path in tracked_paths:
        normalized = raw_path.replace("\\", "/").strip()
        if not normalized:
            continue
        if not normalized.startswith(PROTECTED_DATA_PREFIXES):
            continue
        if Path(normalized).name == ".gitkeep":
            continue
        violations.append(normalized)
    return sorted(violations)


def _list_git_tracked_paths(repo_root: Path) -> list[str]:
    completed = subprocess.run(
        ["git", "ls-files", "-z", "--", "data/raw", "data/interim", "data/processed"],
        cwd=repo_root,
        check=True,
        capture_output=True,
    )
    raw = completed.stdout.decode("utf-8")
    return [entry for entry in raw.split("\0") if entry]


@pytest.mark.architecture
def test_no_raw_interim_or_processed_data_tracked_by_git() -> None:
    tracked = _list_git_tracked_paths(REPO_ROOT)
    violations = find_tracked_data_files(tracked)
    assert violations == [], (
        "Data files under data/raw/, data/interim/, or data/processed/ must never be "
        f"tracked by Git (except .gitkeep). Found: {violations}"
    )


@pytest.mark.architecture
def test_tracked_data_detector_catches_violations_and_allows_gitkeep_and_manifest() -> None:
    sample_tracked = [
        "data/manifest.json",
        "data/raw/.gitkeep",
        "data/raw/vra/.gitkeep",
        "data/raw/vra/2023/VRA_2023_01.csv",
        "data/raw/iem_asos_metar/.gitkeep",
        "data/raw/iem_asos_metar/SBGR.csv",
        "data/raw/ourairports/.gitkeep",
        "data/interim/.gitkeep",
        "data/interim/clean_flights.parquet",
        "data/processed/.gitkeep",
        "data/processed/features_2025.parquet",
    ]
    assert find_tracked_data_files(sample_tracked) == [
        "data/interim/clean_flights.parquet",
        "data/processed/features_2025.parquet",
        "data/raw/iem_asos_metar/SBGR.csv",
        "data/raw/vra/2023/VRA_2023_01.csv",
    ]


@pytest.mark.architecture
def test_committed_manifest_schema_completeness_and_brazilian_scope() -> None:
    assert MANIFEST_PATH.is_file(), "data/manifest.json must be committed in the repository."
    manifest = read_manifest(MANIFEST_PATH)

    assert manifest.schema_version == MANIFEST_SCHEMA_VERSION
    assert manifest.holiday_calendar.source_type == "python_package"
    assert manifest.holiday_calendar.package == "holidays"
    assert manifest.holiday_calendar.country == "BR"
    assert manifest.holiday_calendar.version == importlib.metadata.version("holidays")

    seen_paths: set[str] = set()
    vra_paths: set[str] = set()
    metar_paths: set[str] = set()
    ourairports_paths: set[str] = set()

    for entry in manifest.files:
        assert entry.relative_path not in seen_paths, f"Duplicate path: {entry.relative_path}"
        seen_paths.add(entry.relative_path)

        assert entry.source_url.startswith("https://"), f"Non-HTTPS URL: {entry.source_url}"
        assert entry.size_bytes > 0, f"Non-positive size for {entry.relative_path}"
        assert _SHA256_RE.match(entry.sha256), f"Invalid SHA-256 for {entry.relative_path}"
        parsed_ts = datetime.fromisoformat(entry.retrieved_at)
        assert parsed_ts.tzinfo is not None, f"Timezone-naive timestamp for {entry.relative_path}"

        if entry.source == SOURCE_ANAC_VRA:
            vra_paths.add(entry.relative_path)
        elif entry.source == SOURCE_IEM_ASOS_METAR:
            station = Path(entry.relative_path).stem.upper()
            assert station.startswith(BRAZILIAN_ICAO_PREFIXES), (
                f"Non-Brazilian METAR station must not appear in manifest: {entry.relative_path}"
            )
            metar_paths.add(entry.relative_path)
        elif entry.source == SOURCE_OURAIRPORTS:
            ourairports_paths.add(entry.relative_path)
        else:
            pytest.fail(f"Unexpected source category {entry.source!r} for {entry.relative_path}")

    expected_vra = {vra_relative_path(y, m) for y, m in EXPECTED_VRA_MONTHS}
    assert len(expected_vra) == 46
    assert vra_paths == expected_vra
    assert ourairports_paths == {OURAIRPORTS_REL_PATH}
    assert len(metar_paths) >= 1


@pytest.mark.architecture
def test_data_sources_documentation_covers_required_sections() -> None:
    assert DATA_SOURCES_DOC.is_file(), "docs/DATA_SOURCES.md must exist."
    content = DATA_SOURCES_DOC.read_text(encoding="utf-8")
    lower = content.lower()

    for required_term in (
        "siros.anac.gov.br",
        "mesonet.agron.iastate.edu",
        "davidmegginson.github.io/ourairports-data/airports.csv",
        "holidays",
        "data/raw/vra/",
        "data/raw/iem_asos_metar/",
        "data/raw/ourairports/",
        "data/manifest.json",
        "sem_registros",
        "make data",
        "make manifest",
        "make verify-data",
        "make audit",
        "manual placement",
        "empirical raw-data audit",
        "12,843",
        "glo 7756",
        "60,697",
    ):
        assert required_term in lower, (
            f"docs/DATA_SOURCES.md missing required detail: {required_term!r}"
        )
