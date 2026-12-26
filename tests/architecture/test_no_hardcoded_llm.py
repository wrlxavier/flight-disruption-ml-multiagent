"""Architectural tests ensuring no LLM provider or model ID is hardcoded in source.

Also verifies that ``src/common/`` remains usable by all three services without
crossing M0-03 architectural boundaries.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

import pytest
from tests.architecture.test_import_boundaries import (
    check_application_boundaries,
    check_domain_boundaries,
    check_duty_of_care_boundaries,
    check_infrastructure_boundaries,
    check_outer_layers_boundaries,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_ROOTS: tuple[Path, ...] = (REPO_ROOT / "src", REPO_ROOT / "scripts")

# Provider identifiers that must come from configuration, never hardcoded in source.
HARDCODED_PROVIDER_LITERALS: frozenset[str] = frozenset(
    {
        "openai",
        "anthropic",
        "google_genai",
        "google-genai",
        "google_vertexai",
        "google-vertexai",
        "vertexai",
        "azure_openai",
        "azure-openai",
        "bedrock",
        "bedrock_converse",
        "cohere",
        "mistralai",
        "groq",
        "fireworks",
        "together",
        "perplexity",
        "deepseek",
        "xai",
        "openrouter",
        "ollama",
    }
)

# Provider-specific SDK modules that must not be imported directly in source.
FORBIDDEN_PROVIDER_SDK_IMPORTS: frozenset[str] = frozenset(
    {
        "openai",
        "anthropic",
        "mistralai",
        "groq",
        "cohere",
        "langchain_openai",
        "langchain_anthropic",
        "langchain_google_genai",
        "langchain_google_vertexai",
        "langchain_mistralai",
        "langchain_groq",
        "langchain_cohere",
        "langchain_aws",
        "langchain_ollama",
        "google.genai",
    }
)

# Provider-specific API key environment variable names (must use generic LLM_API_KEY).
FORBIDDEN_PROVIDER_ENV_VARS: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "MISTRAL_API_KEY",
        "GROQ_API_KEY",
        "COHERE_API_KEY",
        "DEEPSEEK_API_KEY",
        "XAI_API_KEY",
        "OPENROUTER_API_KEY",
    }
)

# Concrete model identifier families that must never be hardcoded in source.
HARDCODED_MODEL_ID_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai-gpt", re.compile(r"\bgpt-(?:3\.5|4|4o|4\.1|4\.5|5|oss)[a-z0-9._-]*\b", re.IGNORECASE)),
    ("openai-o-series", re.compile(r"\bo[134]-(?:mini|preview|pro|high|low)\b", re.IGNORECASE)),
    (
        "anthropic-claude",
        re.compile(
            r"\bclaude-(?:2|3|3\.5|3\.7|4|instant|opus|sonnet|haiku)[a-z0-9._-]*\b",
            re.IGNORECASE,
        ),
    ),
    (
        "google-gemini",
        re.compile(
            r"\bgemini-(?:1\.0|1\.5|2\.0|2\.5|3|pro|flash|ultra|nano)[a-z0-9._-]*\b",
            re.IGNORECASE,
        ),
    ),
    (
        "meta-llama",
        re.compile(r"\bllama-?[234](?:\.\d+)?-[a-z0-9._-]+\b", re.IGNORECASE),
    ),
    (
        "mistral",
        re.compile(
            r"\b(?:mistral-(?:large|medium|small|tiny|nemo|7b|8x7b)|mixtral-)[a-z0-9._-]*\b",
            re.IGNORECASE,
        ),
    ),
    (
        "deepseek",
        re.compile(r"\bdeepseek-(?:chat|reasoner|coder|r1|v[23])[a-z0-9._-]*\b", re.IGNORECASE),
    ),
    ("qwen", re.compile(r"\bqwen-?[23](?:\.\d+)?-[a-z0-9._-]+\b", re.IGNORECASE)),
    ("cohere-command", re.compile(r"\bcommand-r(?:-plus)?\b", re.IGNORECASE)),
    ("xai-grok", re.compile(r"\bgrok-?[1234][a-z0-9._-]*\b", re.IGNORECASE)),
)

_PROVIDER_PREFIX_RE = re.compile(
    r"^(?:" + "|".join(re.escape(p) for p in sorted(HARDCODED_PROVIDER_LITERALS)) + r")[:/]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HardcodedLlmViolation:
    """Single hardcoded LLM provider or model identifier violation."""

    file_path: Path
    lineno: int
    rule: str
    detail: str


def _matches_forbidden_sdk(module_name: str) -> bool:
    for sdk in FORBIDDEN_PROVIDER_SDK_IMPORTS:
        if module_name == sdk or module_name.startswith(f"{sdk}."):
            return True
    return False


def _scan_string_value(value: str, file_path: Path, lineno: int) -> list[HardcodedLlmViolation]:
    violations: list[HardcodedLlmViolation] = []
    stripped = value.strip()
    lower = stripped.lower()

    if lower in HARDCODED_PROVIDER_LITERALS or _PROVIDER_PREFIX_RE.match(lower):
        violations.append(
            HardcodedLlmViolation(
                file_path=file_path,
                lineno=lineno,
                rule="hardcoded-llm-provider",
                detail=f"Hardcoded LLM provider literal {stripped!r}",
            )
        )

    if stripped in FORBIDDEN_PROVIDER_ENV_VARS:
        violations.append(
            HardcodedLlmViolation(
                file_path=file_path,
                lineno=lineno,
                rule="hardcoded-provider-env-var",
                detail=f"Hardcoded provider-specific env var {stripped!r} (use LLM_API_KEY)",
            )
        )

    for family, pattern in HARDCODED_MODEL_ID_PATTERNS:
        match = pattern.search(stripped)
        if match is not None:
            violations.append(
                HardcodedLlmViolation(
                    file_path=file_path,
                    lineno=lineno,
                    rule="hardcoded-llm-model-id",
                    detail=f"Hardcoded {family} model identifier {match.group(0)!r}",
                )
            )

    return violations


def scan_source_for_hardcoded_llm(source: str, file_path: Path) -> list[HardcodedLlmViolation]:
    """Scan Python AST for hardcoded LLM providers, model IDs, or provider SDKs."""
    tree = ast.parse(source, filename=str(file_path))
    violations: list[HardcodedLlmViolation] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _matches_forbidden_sdk(alias.name):
                    violations.append(
                        HardcodedLlmViolation(
                            file_path=file_path,
                            lineno=node.lineno,
                            rule="hardcoded-provider-sdk-import",
                            detail=f"Direct provider SDK import {alias.name!r}",
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module and _matches_forbidden_sdk(module):
                violations.append(
                    HardcodedLlmViolation(
                        file_path=file_path,
                        lineno=node.lineno,
                        rule="hardcoded-provider-sdk-import",
                        detail=f"Direct provider SDK import from {module!r}",
                    )
                )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            violations.extend(_scan_string_value(node.value, file_path, node.lineno))

    return violations


def scan_directories_for_hardcoded_llm(roots: tuple[Path, ...]) -> list[HardcodedLlmViolation]:
    """Scan all Python files under the given directories."""
    violations: list[HardcodedLlmViolation] = []
    for root in roots:
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            source = py_file.read_text(encoding="utf-8")
            violations.extend(scan_source_for_hardcoded_llm(source, py_file))
    return violations


# ---------------------------------------------------------------------------
# Repository compliance tests
# ---------------------------------------------------------------------------


@pytest.mark.architecture
def test_repository_has_no_hardcoded_llm_provider_or_model() -> None:
    assert scan_directories_for_hardcoded_llm(SCAN_ROOTS) == []


@pytest.mark.architecture
def test_common_logger_and_settings_usable_by_all_three_services_without_crossing_boundaries(
    tmp_path: Path,
) -> None:
    """Verify Layer 1 (infra/presentation), Layer 2, and Layer 3 may import common cleanly."""
    samples = {
        "flight_ml/infrastructure/service_log.py": (
            "from common.logging import configure_logging\n"
            "from common.settings import load_settings\n"
        ),
        "flight_ml/presentation/api_log.py": (
            "from common.correlation import CORRELATION_ID_HEADER, correlation_id_context\n"
            "from common.logging import configure_logging\n"
        ),
        "mcp_bridge/bridge_log.py": (
            "from common.logging import configure_logging\nfrom common.settings import Settings\n"
        ),
        "agentic_orchestrator/orchestrator_log.py": (
            "from common.correlation import get_correlation_id\n"
            "from common.logging import configure_logging\n"
            "from common.settings import Settings\n"
        ),
    }
    for rel_path, code in samples.items():
        path = tmp_path / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")

    assert check_domain_boundaries(tmp_path) == []
    assert check_application_boundaries(tmp_path) == []
    assert check_duty_of_care_boundaries(tmp_path) == []
    assert check_infrastructure_boundaries(tmp_path) == []
    assert check_outer_layers_boundaries(tmp_path) == []


# ---------------------------------------------------------------------------
# Negative fixtures proving hardcoded provider/model detection works
# ---------------------------------------------------------------------------


@pytest.mark.architecture
@pytest.mark.parametrize(
    ("bad_code", "expected_rule"),
    [
        ('PROVIDER = "openai"\n', "hardcoded-llm-provider"),
        ('PROVIDER = "anthropic"\n', "hardcoded-llm-provider"),
        ('MODEL = "google_genai:gemini-2.5-flash"\n', "hardcoded-llm-provider"),
        ('MODEL = "gpt-4o-mini"\n', "hardcoded-llm-model-id"),
        ('MODEL = "claude-3-5-sonnet-20241022"\n', "hardcoded-llm-model-id"),
        ('MODEL = "gemini-2.5-pro"\n', "hardcoded-llm-model-id"),
        ('MODEL = "deepseek-chat"\n', "hardcoded-llm-model-id"),
        ('MODEL = "llama-3.3-70b-versatile"\n', "hardcoded-llm-model-id"),
        ('KEY = os.environ["OPENAI_API_KEY"]\n', "hardcoded-provider-env-var"),
        ('KEY = os.environ["ANTHROPIC_API_KEY"]\n', "hardcoded-provider-env-var"),
        ("from langchain_openai import ChatOpenAI\n", "hardcoded-provider-sdk-import"),
        ("import anthropic\n", "hardcoded-provider-sdk-import"),
    ],
)
def test_hardcoded_llm_fixture_is_detected(
    tmp_path: Path,
    bad_code: str,
    expected_rule: str,
) -> None:
    sample = tmp_path / "bad_llm.py"
    sample.write_text(bad_code, encoding="utf-8")
    violations = scan_source_for_hardcoded_llm(bad_code, sample)
    assert any(v.rule == expected_rule for v in violations)


@pytest.mark.architecture
def test_config_driven_llm_code_passes(tmp_path: Path) -> None:
    good_code = (
        "from common.settings import Settings\n\n"
        "def build_model_config(settings: Settings) -> dict[str, str | None]:\n"
        "    return {\n"
        '        "provider": settings.llm_provider,\n'
        '        "model": settings.llm_model_id,\n'
        "    }\n"
    )
    sample = tmp_path / "good_llm.py"
    sample.write_text(good_code, encoding="utf-8")
    assert scan_source_for_hardcoded_llm(good_code, sample) == []
