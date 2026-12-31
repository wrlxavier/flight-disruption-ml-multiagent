"""Architectural tests enforcing dependency and lockfile constraints.

Enforced rules:
1. ``uv.lock`` must never contain ``langchain-mcp-adapters``, any
   vector-database client package, or DVC (``dvc`` / ``dvc-*``).
2. ``pyproject.toml`` must never declare a PostgreSQL driver, Redis client,
   ORM, or DVC as a direct dependency (transitive ORMs/drivers in ``uv.lock``,
   such as SQLAlchemy brought in by MLflow, are permitted).
3. The repository must never contain DVC control artifacts (``.dvc``,
   ``dvc.yaml``, ``dvc.lock``, ``.dvcignore``).
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
UV_LOCK_PATH = REPO_ROOT / "uv.lock"

FORBIDDEN_LOCK_LEGACY_MCP: frozenset[str] = frozenset({"langchain-mcp-adapters"})
FORBIDDEN_LOCK_EXTERNAL_SHAP: frozenset[str] = frozenset({"shap"})

FORBIDDEN_DVC_ARTIFACTS: tuple[str, ...] = (".dvc", "dvc.yaml", "dvc.lock", ".dvcignore")


def _is_dvc_package(norm_name: str) -> bool:
    return norm_name == "dvc" or norm_name.startswith("dvc-")


FORBIDDEN_LOCK_VECTOR_DB_CLIENTS: frozenset[str] = frozenset(
    {
        "annoy",
        "chromadb",
        "faiss-cpu",
        "faiss-gpu",
        "hnswlib",
        "lancedb",
        "langchain-chroma",
        "langchain-milvus",
        "langchain-pinecone",
        "langchain-qdrant",
        "langchain-weaviate",
        "marqo",
        "milvus",
        "pgvector",
        "pinecone",
        "pinecone-client",
        "pymilvus",
        "pyvespa",
        "qdrant-client",
        "txtai",
        "usearch",
        "vespa",
        "weaviate-client",
    }
)

FORBIDDEN_DIRECT_POSTGRES_DRIVERS: frozenset[str] = frozenset(
    {
        "aiopg",
        "asyncpg",
        "pg8000",
        "psqlpy",
        "psycopg",
        "psycopg-binary",
        "psycopg-pool",
        "psycopg2",
        "psycopg2-binary",
        "py-postgresql",
        "pygresql",
    }
)

FORBIDDEN_DIRECT_REDIS_CLIENTS: frozenset[str] = frozenset(
    {
        "aioredis",
        "coredis",
        "django-redis",
        "fakeredis",
        "hiredis",
        "redis",
        "redis-om",
        "upstash-redis",
        "valkey",
    }
)

FORBIDDEN_DIRECT_ORMS: frozenset[str] = frozenset(
    {
        "beanie",
        "django",
        "mongoengine",
        "odmantic",
        "ormar",
        "peewee",
        "piccolo",
        "pony",
        "sqlalchemy",
        "sqlmodel",
        "tortoise-orm",
    }
)

_PEP503_SEPARATOR_RE = re.compile(r"[-_.]+")
_PEP508_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


@dataclass(frozen=True)
class DependencyViolation:
    """Single dependency or lockfile policy violation."""

    source: Path
    rule: str
    package: str


def normalize_package_name(name: str) -> str:
    """Normalize a Python distribution name per PEP 503."""
    return _PEP503_SEPARATOR_RE.sub("-", name.strip()).lower()


def extract_requirement_name(spec: str) -> str | None:
    """Extract and normalize the distribution name from a PEP 508 specifier."""
    match = _PEP508_NAME_RE.match(spec)
    if match is None:
        return None
    return normalize_package_name(match.group(1))


def _iter_direct_dependency_specs(pyproject_data: dict[str, Any]) -> list[str]:
    specs: list[str] = []

    project = pyproject_data.get("project", {})
    if isinstance(project, dict):
        for item in project.get("dependencies", []):
            if isinstance(item, str):
                specs.append(item)

        optional_deps = project.get("optional-dependencies", {})
        if isinstance(optional_deps, dict):
            for group_specs in optional_deps.values():
                if isinstance(group_specs, list):
                    specs.extend(s for s in group_specs if isinstance(s, str))

    dep_groups = pyproject_data.get("dependency-groups", {})
    if isinstance(dep_groups, dict):
        for group_specs in dep_groups.values():
            if isinstance(group_specs, list):
                specs.extend(s for s in group_specs if isinstance(s, str))

    return specs


def check_uv_lock_packages(lock_path: Path) -> list[DependencyViolation]:
    """Fail if uv.lock contains langchain-mcp-adapters or any vector-DB client."""
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    packages = data.get("package", [])
    violations: list[DependencyViolation] = []

    for pkg in packages:
        if not isinstance(pkg, dict) or "name" not in pkg:
            continue
        norm = normalize_package_name(str(pkg["name"]))
        if norm in FORBIDDEN_LOCK_LEGACY_MCP:
            violations.append(
                DependencyViolation(
                    source=lock_path,
                    rule="lockfile-no-langchain-mcp-adapters",
                    package=norm,
                )
            )
        if norm in FORBIDDEN_LOCK_EXTERNAL_SHAP:
            violations.append(
                DependencyViolation(
                    source=lock_path,
                    rule="lockfile-no-external-shap",
                    package=norm,
                )
            )
        if norm in FORBIDDEN_LOCK_VECTOR_DB_CLIENTS:
            violations.append(
                DependencyViolation(
                    source=lock_path,
                    rule="lockfile-no-vector-db-client",
                    package=norm,
                )
            )
        if _is_dvc_package(norm):
            violations.append(
                DependencyViolation(
                    source=lock_path,
                    rule="lockfile-no-dvc",
                    package=norm,
                )
            )

    return violations


def check_direct_dependencies(pyproject_path: Path) -> list[DependencyViolation]:
    """Fail if pyproject.toml declares a PostgreSQL driver, Redis client, ORM, or DVC directly."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    violations: list[DependencyViolation] = []

    for spec in _iter_direct_dependency_specs(data):
        norm = extract_requirement_name(spec)
        if norm is None:
            continue
        if norm in FORBIDDEN_DIRECT_POSTGRES_DRIVERS:
            violations.append(
                DependencyViolation(
                    source=pyproject_path,
                    rule="direct-no-postgres-driver",
                    package=norm,
                )
            )
        if norm in FORBIDDEN_DIRECT_REDIS_CLIENTS:
            violations.append(
                DependencyViolation(
                    source=pyproject_path,
                    rule="direct-no-redis-client",
                    package=norm,
                )
            )
        if norm in FORBIDDEN_DIRECT_ORMS:
            violations.append(
                DependencyViolation(
                    source=pyproject_path,
                    rule="direct-no-orm",
                    package=norm,
                )
            )
        if _is_dvc_package(norm):
            violations.append(
                DependencyViolation(
                    source=pyproject_path,
                    rule="direct-no-dvc",
                    package=norm,
                )
            )
        if norm in FORBIDDEN_LOCK_EXTERNAL_SHAP:
            violations.append(
                DependencyViolation(
                    source=pyproject_path,
                    rule="direct-no-external-shap",
                    package=norm,
                )
            )

    return violations


def check_no_dvc_repo_artifacts(repo_root: Path) -> list[DependencyViolation]:
    """Fail if DVC control files or directories exist in the repository root."""
    violations: list[DependencyViolation] = []
    for rel_name in FORBIDDEN_DVC_ARTIFACTS:
        candidate = repo_root / rel_name
        if candidate.exists():
            violations.append(
                DependencyViolation(
                    source=candidate,
                    rule="repo-no-dvc-artifacts",
                    package=rel_name,
                )
            )
    return violations


# ---------------------------------------------------------------------------
# Repository compliance tests
# ---------------------------------------------------------------------------


@pytest.mark.architecture
def test_uv_lock_has_no_forbidden_packages() -> None:
    assert UV_LOCK_PATH.exists(), "uv.lock must exist in the repository root."
    assert check_uv_lock_packages(UV_LOCK_PATH) == []


@pytest.mark.architecture
def test_pyproject_has_no_forbidden_direct_dependencies() -> None:
    assert PYPROJECT_PATH.exists(), "pyproject.toml must exist in the repository root."
    assert check_direct_dependencies(PYPROJECT_PATH) == []


@pytest.mark.architecture
def test_repository_has_no_dvc_artifacts() -> None:
    assert check_no_dvc_repo_artifacts(REPO_ROOT) == []


# ---------------------------------------------------------------------------
# Negative fixtures (and transitive-dependency allowance test)
# ---------------------------------------------------------------------------


@pytest.mark.architecture
def test_lockfile_detects_langchain_mcp_adapters(tmp_path: Path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text(
        'version = 1\n\n[[package]]\nname = "langchain-mcp-adapters"\nversion = "0.1.0"\n',
        encoding="utf-8",
    )
    violations = check_uv_lock_packages(lock)
    assert len(violations) == 1
    assert violations[0].rule == "lockfile-no-langchain-mcp-adapters"


@pytest.mark.architecture
def test_lockfile_and_pyproject_detect_external_shap(tmp_path: Path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text(
        'version = 1\n\n[[package]]\nname = "shap"\nversion = "0.46.0"\n',
        encoding="utf-8",
    )
    lock_violations = check_uv_lock_packages(lock)
    assert len(lock_violations) == 1
    assert lock_violations[0].rule == "lockfile-no-external-shap"

    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = ["shap>=0.46"]\n',
        encoding="utf-8",
    )
    direct_violations = check_direct_dependencies(pyproject)
    assert len(direct_violations) == 1
    assert direct_violations[0].rule == "direct-no-external-shap"


@pytest.mark.architecture
@pytest.mark.parametrize(
    "vector_pkg",
    ["chromadb", "qdrant-client", "faiss-cpu", "pinecone", "pymilvus", "weaviate-client"],
)
def test_lockfile_detects_vector_db_clients(tmp_path: Path, vector_pkg: str) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text(
        f'version = 1\n\n[[package]]\nname = "{vector_pkg}"\nversion = "1.0.0"\n',
        encoding="utf-8",
    )
    violations = check_uv_lock_packages(lock)
    assert len(violations) == 1
    assert violations[0].rule == "lockfile-no-vector-db-client"


@pytest.mark.architecture
@pytest.mark.parametrize(
    ("section", "spec", "expected_rule"),
    [
        ("project", "psycopg[binary]>=3.2.0", "direct-no-postgres-driver"),
        ("project", "asyncpg>=0.30.0", "direct-no-postgres-driver"),
        ("optional", "psycopg2-binary>=2.9", "direct-no-postgres-driver"),
        ("project", "redis>=5.0.0", "direct-no-redis-client"),
        ("dev", "fakeredis>=2.20", "direct-no-redis-client"),
        ("project", "SQLAlchemy>=2.0.0", "direct-no-orm"),
        ("optional", "sqlmodel>=0.0.22", "direct-no-orm"),
        ("dev", "peewee>=3.17", "direct-no-orm"),
    ],
)
def test_pyproject_detects_forbidden_direct_dependency(
    tmp_path: Path,
    section: str,
    spec: str,
    expected_rule: str,
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    if section == "project":
        content = f'[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = ["{spec}"]\n'
    elif section == "optional":
        content = (
            '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n\n'
            f'[project.optional-dependencies]\nextra = ["{spec}"]\n'
        )
    else:
        content = (
            '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = []\n\n'
            f'[dependency-groups]\ndev = ["{spec}"]\n'
        )
    pyproject.write_text(content, encoding="utf-8")

    violations = check_direct_dependencies(pyproject)
    assert len(violations) == 1
    assert violations[0].rule == expected_rule


@pytest.mark.architecture
def test_transitive_orm_and_postgres_in_lockfile_are_allowed(tmp_path: Path) -> None:
    """Transitive deps (e.g., SQLAlchemy pulled by MLflow) in uv.lock must be allowed."""
    lock = tmp_path / "uv.lock"
    lock.write_text(
        "version = 1\n\n"
        '[[package]]\nname = "mlflow"\nversion = "3.0.0"\n\n'
        '[[package]]\nname = "sqlalchemy"\nversion = "2.0.40"\n\n'
        '[[package]]\nname = "psycopg2-binary"\nversion = "2.9.10"\n',
        encoding="utf-8",
    )
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = ["mlflow>=3.0"]\n',
        encoding="utf-8",
    )
    assert check_uv_lock_packages(lock) == []
    assert check_direct_dependencies(pyproject) == []


@pytest.mark.architecture
@pytest.mark.parametrize("dvc_pkg", ["dvc", "dvc-data", "dvc-s3", "dvc-http"])
def test_lockfile_and_pyproject_detect_dvc_packages(tmp_path: Path, dvc_pkg: str) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text(
        f'version = 1\n\n[[package]]\nname = "{dvc_pkg}"\nversion = "3.50.0"\n',
        encoding="utf-8",
    )
    lock_violations = check_uv_lock_packages(lock)
    assert len(lock_violations) == 1
    assert lock_violations[0].rule == "lockfile-no-dvc"

    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        f'[project]\nname = "demo"\nversion = "0.1.0"\ndependencies = ["{dvc_pkg}>=3.0"]\n',
        encoding="utf-8",
    )
    direct_violations = check_direct_dependencies(pyproject)
    assert len(direct_violations) == 1
    assert direct_violations[0].rule == "direct-no-dvc"


@pytest.mark.architecture
@pytest.mark.parametrize("artifact", [".dvc", "dvc.yaml", "dvc.lock", ".dvcignore"])
def test_repo_dvc_artifact_detector_catches_violations(tmp_path: Path, artifact: str) -> None:
    target = tmp_path / artifact
    if artifact == ".dvc":
        target.mkdir()
    else:
        target.write_text("# dvc artifact\n", encoding="utf-8")
    violations = check_no_dvc_repo_artifacts(tmp_path)
    assert len(violations) == 1
    assert violations[0].rule == "repo-no-dvc-artifacts"
