"""AST-based architectural tests forbidding deprecated or disallowed APIs.

Forbidden APIs checked across ``src/`` and ``scripts/``:
- ``mcp.server.fastmcp`` (use ``from fastmcp import FastMCP``)
- ``create_react_agent`` (use ``create_agent``)
- ``transition_model_version_stage`` (use MLflow 3 aliases ``@challenger``/``@champion``)
- ``run_uuid`` (removed in MLflow 3; use ``run_id``)
- ``cv="prefit"`` / ``cv='prefit'`` (use ``FrozenEstimator``)
- ``langchain_mcp_adapters`` (use ``langchain.mcp.MCPAdapter``)
- ``shap`` (use native LightGBM ``pred_contrib=True``; zero external SHAP library in serving)
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOTS: tuple[Path, ...] = (REPO_ROOT / "src", REPO_ROOT / "scripts")


@dataclass(frozen=True)
class ForbiddenApiViolation:
    """Single forbidden-API occurrence detected via AST inspection."""

    file_path: Path
    lineno: int
    rule: str
    detail: str


def _attribute_chain(node: ast.AST) -> str | None:
    parts: list[str] = []
    current: ast.AST = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return ".".join(reversed(parts))
    return None


def _is_prefit_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == "prefit"


def scan_source_for_forbidden_apis(source: str, file_path: Path) -> list[ForbiddenApiViolation]:
    """Inspect a Python AST for forbidden imports, symbols, and keyword arguments."""
    tree = ast.parse(source, filename=str(file_path))
    violations: list[ForbiddenApiViolation] = []

    for node in ast.walk(tree):
        # 1. Import statements
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "mcp.server.fastmcp" or name.startswith("mcp.server.fastmcp."):
                    violations.append(
                        ForbiddenApiViolation(
                            file_path=file_path,
                            lineno=node.lineno,
                            rule="forbidden-mcp-server-fastmcp",
                            detail=f"Forbidden import '{name}'",
                        )
                    )
                if name == "langchain_mcp_adapters" or name.startswith("langchain_mcp_adapters."):
                    violations.append(
                        ForbiddenApiViolation(
                            file_path=file_path,
                            lineno=node.lineno,
                            rule="forbidden-langchain-mcp-adapters",
                            detail=f"Forbidden import '{name}'",
                        )
                    )
                if name == "shap" or name.startswith("shap."):
                    violations.append(
                        ForbiddenApiViolation(
                            file_path=file_path,
                            lineno=node.lineno,
                            rule="forbidden-external-shap",
                            detail=(
                                f"Forbidden external SHAP import '{name}' "
                                "(use LightGBM pred_contrib=True)"
                            ),
                        )
                    )

        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imported_names = {alias.name for alias in node.names}

            if (
                module == "mcp.server.fastmcp"
                or module.startswith("mcp.server.fastmcp.")
                or (module == "mcp.server" and "fastmcp" in imported_names)
            ):
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-mcp-server-fastmcp",
                        detail=f"Forbidden import from '{module}'",
                    )
                )

            if module == "langchain_mcp_adapters" or module.startswith("langchain_mcp_adapters."):
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-langchain-mcp-adapters",
                        detail=f"Forbidden import from '{module}'",
                    )
                )

            if module == "shap" or module.startswith("shap."):
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-external-shap",
                        detail=(
                            f"Forbidden external SHAP import from '{module}' "
                            "(use LightGBM pred_contrib=True)"
                        ),
                    )
                )

            if "create_react_agent" in imported_names:
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-create-react-agent",
                        detail="Forbidden import of 'create_react_agent'",
                    )
                )

            if "transition_model_version_stage" in imported_names:
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-transition-model-version-stage",
                        detail="Forbidden import of 'transition_model_version_stage'",
                    )
                )

        # 2. Symbol and attribute references
        elif isinstance(node, ast.Name):
            if node.id == "create_react_agent":
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-create-react-agent",
                        detail="Forbidden reference to 'create_react_agent'",
                    )
                )
            elif node.id == "transition_model_version_stage":
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-transition-model-version-stage",
                        detail="Forbidden reference to 'transition_model_version_stage'",
                    )
                )
            elif node.id == "run_uuid":
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-mlflow2-run-uuid",
                        detail="Forbidden MLflow 2 identifier 'run_uuid' (use 'run_id')",
                    )
                )

        elif isinstance(node, ast.Attribute):
            chain = _attribute_chain(node)
            if node.attr == "create_react_agent":
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-create-react-agent",
                        detail="Forbidden attribute 'create_react_agent'",
                    )
                )
            elif node.attr == "transition_model_version_stage":
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-transition-model-version-stage",
                        detail="Forbidden attribute 'transition_model_version_stage'",
                    )
                )
            elif node.attr == "run_uuid":
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-mlflow2-run-uuid",
                        detail="Forbidden MLflow 2 attribute 'run_uuid' (use 'run_id')",
                    )
                )
            elif chain == "mcp.server.fastmcp":
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-mcp-server-fastmcp",
                        detail="Forbidden attribute chain 'mcp.server.fastmcp'",
                    )
                )
            elif chain == "langchain_mcp_adapters":
                violations.append(
                    ForbiddenApiViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="forbidden-langchain-mcp-adapters",
                        detail="Forbidden attribute chain 'langchain_mcp_adapters'",
                    )
                )

        # 3. Call keyword argument cv="prefit" / cv='prefit' (and dict literal {"cv": "prefit"})
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "cv" and _is_prefit_constant(kw.value):
                    violations.append(
                        ForbiddenApiViolation(
                            file_path=file_path,
                            lineno=kw.lineno,
                            rule="forbidden-cv-prefit",
                            detail="Forbidden keyword argument cv='prefit'",
                        )
                    )
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(key, ast.Constant)
                    and key.value == "cv"
                    and _is_prefit_constant(value)
                ):
                    violations.append(
                        ForbiddenApiViolation(
                            file_path=file_path,
                            lineno=node.lineno,
                            rule="forbidden-cv-prefit",
                            detail="Forbidden dict entry {'cv': 'prefit'}",
                        )
                    )

    return violations


def scan_directories_for_forbidden_apis(roots: tuple[Path, ...]) -> list[ForbiddenApiViolation]:
    """Scan all Python files under the given directories for forbidden APIs."""
    violations: list[ForbiddenApiViolation] = []
    for root in roots:
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            source = py_file.read_text(encoding="utf-8")
            violations.extend(scan_source_for_forbidden_apis(source, py_file))
    return violations


# ---------------------------------------------------------------------------
# Repository compliance test
# ---------------------------------------------------------------------------


@pytest.mark.architecture
def test_repository_uses_no_forbidden_apis() -> None:
    assert scan_directories_for_forbidden_apis(SCAN_ROOTS) == []


# ---------------------------------------------------------------------------
# Negative fixtures proving every forbidden-API rule detects violations
# ---------------------------------------------------------------------------


@pytest.mark.architecture
@pytest.mark.parametrize(
    ("bad_code", "expected_rule"),
    [
        ("from mcp.server.fastmcp import FastMCP\n", "forbidden-mcp-server-fastmcp"),
        ("import mcp.server.fastmcp\n", "forbidden-mcp-server-fastmcp"),
        ("from mcp.server import fastmcp\n", "forbidden-mcp-server-fastmcp"),
        (
            "from langgraph.prebuilt import create_react_agent\n",
            "forbidden-create-react-agent",
        ),
        (
            "agent = prebuilt.create_react_agent(model, tools)\n",
            "forbidden-create-react-agent",
        ),
        (
            "client.transition_model_version_stage(name='m', version='1', stage='Production')\n",
            "forbidden-transition-model-version-stage",
        ),
        (
            "from mlflow.tracking import transition_model_version_stage\n",
            "forbidden-transition-model-version-stage",
        ),
        (
            "rid = run.info.run_uuid\n",
            "forbidden-mlflow2-run-uuid",
        ),
        (
            "run_uuid = 'abc123'\n",
            "forbidden-mlflow2-run-uuid",
        ),
        (
            'cal = CalibratedClassifierCV(model, cv="prefit")\n',
            "forbidden-cv-prefit",
        ),
        (
            "cal = CalibratedClassifierCV(model, cv='prefit')\n",
            "forbidden-cv-prefit",
        ),
        (
            'kwargs = {"cv": "prefit"}\n',
            "forbidden-cv-prefit",
        ),
        (
            "import langchain_mcp_adapters\n",
            "forbidden-langchain-mcp-adapters",
        ),
        (
            "from langchain_mcp_adapters.client import MultiServerMCPClient\n",
            "forbidden-langchain-mcp-adapters",
        ),
        (
            "import shap\n",
            "forbidden-external-shap",
        ),
        (
            "from shap import TreeExplainer\n",
            "forbidden-external-shap",
        ),
    ],
)
def test_forbidden_api_fixture_is_detected(
    tmp_path: Path,
    bad_code: str,
    expected_rule: str,
) -> None:
    sample = tmp_path / "violation.py"
    sample.write_text(bad_code, encoding="utf-8")
    violations = scan_source_for_forbidden_apis(bad_code, sample)
    assert any(v.rule == expected_rule for v in violations)


@pytest.mark.architecture
def test_approved_replacement_apis_pass(tmp_path: Path) -> None:
    good_code = (
        "from fastmcp import FastMCP\n"
        "from langchain.agents import create_agent\n"
        "from langchain.mcp import MCPAdapter\n"
        "from sklearn.calibration import CalibratedClassifierCV\n"
        "from sklearn.frozen import FrozenEstimator\n\n"
        "mcp = FastMCP('duty-of-care')\n"
        "cal = CalibratedClassifierCV(FrozenEstimator(model), method='isotonic')\n"
        "client.set_registered_model_alias('flight_delay', 'champion', '1')\n"
    )
    sample = tmp_path / "approved.py"
    sample.write_text(good_code, encoding="utf-8")
    assert scan_source_for_forbidden_apis(good_code, sample) == []
