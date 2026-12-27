"""Architectural tests enforcing Clean Architecture and package import boundaries.

Enforced rules:
1. ``flight_ml.domain`` imports only the Python standard library (and itself).
2. ``flight_ml.application`` imports only the Python standard library,
   ``flight_ml.domain``, and itself.
3. ``duty_of_care`` performs zero I/O and imports only non-I/O Python standard
   library modules, ``pydantic``, and itself.
4. ``flight_ml.infrastructure`` never imports ``flight_ml.presentation``.
5. ``agentic_orchestrator`` and ``mcp_bridge`` never import ``flight_ml`` internals.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"

STDLIB_MODULES: frozenset[str] = frozenset(sys.stdlib_module_names)

# Standard library modules associated with filesystem, network, process, or stream I/O.
FORBIDDEN_IO_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "asyncio",
        "bz2",
        "concurrent",
        "dbm",
        "fcntl",
        "fileinput",
        "ftplib",
        "glob",
        "gzip",
        "http",
        "imaplib",
        "io",
        "linecache",
        "logging",
        "lzma",
        "mmap",
        "multiprocessing",
        "os",
        "pathlib",
        "poplib",
        "select",
        "selectors",
        "shelve",
        "shutil",
        "signal",
        "smtplib",
        "socket",
        "socketserver",
        "sqlite3",
        "ssl",
        "subprocess",
        "sys",
        "tarfile",
        "tempfile",
        "urllib",
        "webbrowser",
        "xmlrpc",
        "zipfile",
    }
)

FORBIDDEN_IO_BUILTINS: frozenset[str] = frozenset({"open", "print", "input", "breakpoint"})

FORBIDDEN_IO_METHODS: frozenset[str] = frozenset(
    {"open", "read_text", "write_text", "read_bytes", "write_bytes"}
)


@dataclass(frozen=True)
class BoundaryViolation:
    """Single import-boundary or I/O-purity violation found in a source file."""

    file_path: Path
    lineno: int
    rule: str
    detail: str


def _package_parts_for_file(file_path: Path, src_root: Path) -> list[str]:
    rel = file_path.relative_to(src_root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        return parts[:-1]
    return parts[:-1]


def _resolve_import_targets(
    node: ast.Import | ast.ImportFrom,
    package_parts: list[str],
) -> list[str]:
    """Resolve an import AST node into fully qualified module names."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]

    if node.level == 0:
        base = node.module or ""
        if base:
            targets = [base]
            for alias in node.names:
                if alias.name != "*":
                    targets.append(f"{base}.{alias.name}")
            return targets
        return [alias.name for alias in node.names if alias.name != "*"]

    # Relative import: level=1 means current package, level=2 means parent, etc.
    ascend = node.level - 1
    if ascend > len(package_parts):
        resolved_prefix: list[str] = []
    elif ascend == 0:
        resolved_prefix = list(package_parts)
    else:
        resolved_prefix = list(package_parts[:-ascend])

    if node.module:
        base_parts = [*resolved_prefix, *node.module.split(".")]
        base = ".".join(base_parts)
        targets = [base]
        for alias in node.names:
            if alias.name != "*":
                targets.append(f"{base}.{alias.name}")
        return targets

    return [".".join([*resolved_prefix, alias.name]) for alias in node.names if alias.name != "*"]


def _is_within(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(f"{prefix}.")


def _top_level(module: str) -> str:
    return module.split(".", 1)[0]


def _iter_python_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.rglob("*.py"))


def _check_imports_in_file(
    file_path: Path,
    src_root: Path,
    *,
    rule: str,
    allowed_prefixes: tuple[str, ...],
    allow_stdlib: bool,
    forbidden_stdlib: frozenset[str] = frozenset(),
) -> list[BoundaryViolation]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    package_parts = _package_parts_for_file(file_path, src_root)
    violations: list[BoundaryViolation] = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        targets = _resolve_import_targets(node, package_parts)
        # Check base module for ImportFrom (first target) and all imported names
        for target in targets:
            top = _top_level(target)
            if any(_is_within(target, prefix) for prefix in allowed_prefixes):
                continue
            if allow_stdlib and top in STDLIB_MODULES:
                if top in forbidden_stdlib:
                    violations.append(
                        BoundaryViolation(
                            file_path=file_path,
                            lineno=node.lineno,
                            rule=rule,
                            detail=f"Forbidden I/O stdlib import '{target}'",
                        )
                    )
                continue
            # Avoid duplicate violation on submodule alias when base is already allowed
            if (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and (
                    any(_is_within(node.module, prefix) for prefix in allowed_prefixes)
                    or (
                        allow_stdlib
                        and _top_level(node.module) in STDLIB_MODULES
                        and _top_level(node.module) not in forbidden_stdlib
                    )
                )
            ):
                continue
            violations.append(
                BoundaryViolation(
                    file_path=file_path,
                    lineno=node.lineno,
                    rule=rule,
                    detail=f"Disallowed import '{target}'",
                )
            )
            break  # Report once per import statement

    return violations


def _check_forbidden_prefix_in_file(
    file_path: Path,
    src_root: Path,
    *,
    rule: str,
    forbidden_prefixes: tuple[str, ...],
) -> list[BoundaryViolation]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    package_parts = _package_parts_for_file(file_path, src_root)
    violations: list[BoundaryViolation] = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for target in _resolve_import_targets(node, package_parts):
            if any(_is_within(target, prefix) for prefix in forbidden_prefixes):
                violations.append(
                    BoundaryViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule=rule,
                        detail=f"Forbidden import '{target}'",
                    )
                )
                break

    return violations


def _check_io_calls_in_file(file_path: Path, *, rule: str) -> list[BoundaryViolation]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    violations: list[BoundaryViolation] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_IO_BUILTINS:
            violations.append(
                BoundaryViolation(
                    file_path=file_path,
                    lineno=node.lineno,
                    rule=rule,
                    detail=f"Forbidden I/O builtin call '{node.func.id}()'",
                )
            )
        elif isinstance(node.func, ast.Attribute):
            if node.func.attr in FORBIDDEN_IO_METHODS:
                violations.append(
                    BoundaryViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule=rule,
                        detail=f"Forbidden I/O method call '.{node.func.attr}()'",
                    )
                )
            elif (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "json"
                and node.func.attr in {"load", "dump"}
            ):
                violations.append(
                    BoundaryViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule=rule,
                        detail=f"Forbidden file-based JSON call 'json.{node.func.attr}()'",
                    )
                )

    return violations


def check_domain_boundaries(src_root: Path) -> list[BoundaryViolation]:
    """Verify flight_ml.domain imports only the Python standard library."""
    violations: list[BoundaryViolation] = []
    for py_file in _iter_python_files(src_root / "flight_ml" / "domain"):
        violations.extend(
            _check_imports_in_file(
                py_file,
                src_root,
                rule="domain-stdlib-only",
                allowed_prefixes=("flight_ml.domain",),
                allow_stdlib=True,
            )
        )
    return violations


def check_application_boundaries(src_root: Path) -> list[BoundaryViolation]:
    """Verify flight_ml.application imports only stdlib and flight_ml.domain."""
    violations: list[BoundaryViolation] = []
    for py_file in _iter_python_files(src_root / "flight_ml" / "application"):
        violations.extend(
            _check_imports_in_file(
                py_file,
                src_root,
                rule="application-stdlib-and-domain-only",
                allowed_prefixes=("flight_ml.domain", "flight_ml.application"),
                allow_stdlib=True,
            )
        )
    return violations


def check_duty_of_care_boundaries(src_root: Path) -> list[BoundaryViolation]:
    """Verify duty_of_care performs zero I/O and imports only stdlib and Pydantic."""
    violations: list[BoundaryViolation] = []
    for py_file in _iter_python_files(src_root / "duty_of_care"):
        violations.extend(
            _check_imports_in_file(
                py_file,
                src_root,
                rule="duty-of-care-stdlib-and-pydantic-only",
                allowed_prefixes=("duty_of_care", "pydantic"),
                allow_stdlib=True,
                forbidden_stdlib=FORBIDDEN_IO_STDLIB_MODULES,
            )
        )
        violations.extend(_check_io_calls_in_file(py_file, rule="duty-of-care-no-io"))
    return violations


def check_infrastructure_boundaries(src_root: Path) -> list[BoundaryViolation]:
    """Verify flight_ml.infrastructure never imports flight_ml.presentation."""
    violations: list[BoundaryViolation] = []
    for py_file in _iter_python_files(src_root / "flight_ml" / "infrastructure"):
        violations.extend(
            _check_forbidden_prefix_in_file(
                py_file,
                src_root,
                rule="infrastructure-no-presentation",
                forbidden_prefixes=("flight_ml.presentation",),
            )
        )
    return violations


def check_outer_layers_boundaries(src_root: Path) -> list[BoundaryViolation]:
    """Verify agentic_orchestrator and mcp_bridge never import flight_ml internals."""
    violations: list[BoundaryViolation] = []
    for pkg in ("agentic_orchestrator", "mcp_bridge"):
        for py_file in _iter_python_files(src_root / pkg):
            violations.extend(
                _check_forbidden_prefix_in_file(
                    py_file,
                    src_root,
                    rule=f"{pkg}-no-flight-ml",
                    forbidden_prefixes=("flight_ml",),
                )
            )
    return violations


# ---------------------------------------------------------------------------
# Repository compliance tests (must pass on real src/)
# ---------------------------------------------------------------------------


@pytest.mark.architecture
def test_domain_imports_only_stdlib() -> None:
    assert check_domain_boundaries(SRC_ROOT) == []


@pytest.mark.architecture
def test_application_imports_only_stdlib_and_domain() -> None:
    assert check_application_boundaries(SRC_ROOT) == []


@pytest.mark.architecture
def test_duty_of_care_imports_only_non_io_stdlib_and_pydantic() -> None:
    assert check_duty_of_care_boundaries(SRC_ROOT) == []


@pytest.mark.architecture
def test_infrastructure_does_not_import_presentation() -> None:
    assert check_infrastructure_boundaries(SRC_ROOT) == []


@pytest.mark.architecture
def test_orchestrator_and_mcp_bridge_do_not_import_flight_ml() -> None:
    assert check_outer_layers_boundaries(SRC_ROOT) == []


# ---------------------------------------------------------------------------
# Negative fixtures proving every boundary rule detects violations
# ---------------------------------------------------------------------------


def _write_module(src_root: Path, rel_path: str, code: str) -> Path:
    file_path = src_root / rel_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(code, encoding="utf-8")
    return file_path


@pytest.mark.architecture
@pytest.mark.parametrize(
    "bad_code",
    [
        "import pydantic\n",
        "from flight_ml.application import ports\n",
        "from ..infrastructure import ml\n",
    ],
)
def test_domain_boundary_detects_violation(tmp_path: Path, bad_code: str) -> None:
    _write_module(tmp_path, "flight_ml/domain/bad.py", bad_code)
    violations = check_domain_boundaries(tmp_path)
    assert len(violations) == 1
    assert violations[0].rule == "domain-stdlib-only"


@pytest.mark.architecture
@pytest.mark.parametrize(
    "bad_code",
    [
        "import polars\n",
        "from flight_ml.infrastructure import adapters\n",
        "from ..presentation import routes\n",
    ],
)
def test_application_boundary_detects_violation(tmp_path: Path, bad_code: str) -> None:
    _write_module(tmp_path, "flight_ml/application/bad.py", bad_code)
    violations = check_application_boundaries(tmp_path)
    assert len(violations) == 1
    assert violations[0].rule == "application-stdlib-and-domain-only"


@pytest.mark.architecture
def test_application_allows_stdlib_and_domain(tmp_path: Path) -> None:
    _write_module(
        tmp_path,
        "flight_ml/application/ok.py",
        (
            "from __future__ import annotations\n"
            "from dataclasses import dataclass\n"
            "from flight_ml.domain import entities\n"
            "from ..domain import rules\n"
        ),
    )
    assert check_application_boundaries(tmp_path) == []


@pytest.mark.architecture
def test_duty_of_care_allows_pure_stdlib_and_pydantic(tmp_path: Path) -> None:
    _write_module(
        tmp_path,
        "duty_of_care/ok.py",
        (
            "from __future__ import annotations\n"
            "from datetime import date\n"
            "from decimal import Decimal\n"
            "import json\n"
            "from pydantic import BaseModel\n\n"
            "class Rule(BaseModel):\n"
            "    amount: Decimal\n\n"
            "def serialize(payload: dict[str, str]) -> str:\n"
            "    return json.dumps(payload)\n"
        ),
    )
    assert check_duty_of_care_boundaries(tmp_path) == []


@pytest.mark.architecture
@pytest.mark.parametrize(
    ("bad_code", "expected_rule"),
    [
        ("import httpx\n", "duty-of-care-stdlib-and-pydantic-only"),
        ("from flight_ml.domain import entities\n", "duty-of-care-stdlib-and-pydantic-only"),
        ("import pathlib\n", "duty-of-care-stdlib-and-pydantic-only"),
        ("from urllib.request import urlopen\n", "duty-of-care-stdlib-and-pydantic-only"),
        ("import socket\n", "duty-of-care-stdlib-and-pydantic-only"),
        ("def leak() -> str:\n    return open('policy.json').read()\n", "duty-of-care-no-io"),
        ("def noisy() -> None:\n    print('debug')\n", "duty-of-care-no-io"),
    ],
)
def test_duty_of_care_boundary_detects_violation(
    tmp_path: Path,
    bad_code: str,
    expected_rule: str,
) -> None:
    _write_module(tmp_path, "duty_of_care/bad.py", bad_code)
    violations = check_duty_of_care_boundaries(tmp_path)
    assert any(v.rule == expected_rule for v in violations)


@pytest.mark.architecture
@pytest.mark.parametrize(
    "bad_code",
    [
        "from flight_ml.presentation import api\n",
        "import flight_ml.presentation.routes\n",
        "from ..presentation import schemas\n",
    ],
)
def test_infrastructure_boundary_detects_presentation_import(
    tmp_path: Path,
    bad_code: str,
) -> None:
    _write_module(tmp_path, "flight_ml/infrastructure/bad.py", bad_code)
    violations = check_infrastructure_boundaries(tmp_path)
    assert len(violations) == 1
    assert violations[0].rule == "infrastructure-no-presentation"


@pytest.mark.architecture
@pytest.mark.parametrize(
    ("rel_path", "bad_code", "expected_rule"),
    [
        (
            "agentic_orchestrator/bad.py",
            "from flight_ml.domain import cutoff\n",
            "agentic_orchestrator-no-flight-ml",
        ),
        (
            "agentic_orchestrator/bad.py",
            "import flight_ml\n",
            "agentic_orchestrator-no-flight-ml",
        ),
        (
            "mcp_bridge/bad.py",
            "from flight_ml.infrastructure import predictor\n",
            "mcp_bridge-no-flight-ml",
        ),
        (
            "mcp_bridge/bad.py",
            "import flight_ml.presentation.app\n",
            "mcp_bridge-no-flight-ml",
        ),
    ],
)
def test_outer_layers_detect_flight_ml_import(
    tmp_path: Path,
    rel_path: str,
    bad_code: str,
    expected_rule: str,
) -> None:
    _write_module(tmp_path, rel_path, bad_code)
    violations = check_outer_layers_boundaries(tmp_path)
    assert len(violations) == 1
    assert violations[0].rule == expected_rule
