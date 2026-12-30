"""Shared pytest configuration and outbound network isolation for offline suites."""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# Disable MLflow 3 telemetry/hints and fail loudly on over-long params/tags in all tests.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_TRUNCATE_LONG_VALUES", "false")

from flight_ml.infrastructure.data.synthetic import (
    DEFAULT_SYNTHETIC_SEED,
    SyntheticDatasetSummary,
    generate_synthetic_dataset,
)

NETWORK_BLOCKED_MARKERS = frozenset({"unit", "architecture", "leakage"})

_DIR_TO_MARKER: dict[str, str] = {
    "unit": "unit",
    "architecture": "architecture",
    "leakage": "leakage",
    "integration": "integration",
    "evals": "eval",
}


class OutboundNetworkBlockedError(RuntimeError):
    """Raised when a unit, architecture, or leakage test attempts network I/O."""


def _blocked_network_call(operation: str) -> Any:
    def _blocker(*args: Any, **kwargs: Any) -> Any:
        raise OutboundNetworkBlockedError(
            f"Outbound network call '{operation}' is blocked in unit, architecture, "
            "and leakage tests."
        )

    return _blocker


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Assign suite markers automatically based on directory layout under tests/."""
    tests_root = Path(__file__).resolve().parent
    for item in items:
        try:
            rel_parts = item.path.resolve().relative_to(tests_root).parts
        except ValueError:
            continue
        if rel_parts and rel_parts[0] in _DIR_TO_MARKER:
            marker_name = _DIR_TO_MARKER[rel_parts[0]]
            if item.get_closest_marker(marker_name) is None:
                item.add_marker(getattr(pytest.mark, marker_name))


@pytest.fixture
def network_blocked_error() -> type[RuntimeError]:
    """Expose the exact exception class raised when outbound network is blocked."""
    return OutboundNetworkBlockedError


@pytest.fixture
def synthetic_raw_dataset(tmp_path: Path) -> SyntheticDatasetSummary:
    """Materialize a deterministic seeded synthetic raw dataset tree under ``tmp_path``."""
    return generate_synthetic_dataset(
        tmp_path / "synthetic_repo",
        seed=DEFAULT_SYNTHETIC_SEED,
    )


@pytest.fixture(autouse=True)
def block_outbound_network(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Block socket connections and DNS resolution in unit, architecture, and leakage tests."""
    item_markers = {marker.name for marker in request.node.iter_markers()}
    if not (item_markers & NETWORK_BLOCKED_MARKERS):
        yield
        return

    monkeypatch.setattr(
        socket.socket,
        "connect",
        _blocked_network_call("socket.socket.connect"),
    )
    monkeypatch.setattr(
        socket.socket,
        "connect_ex",
        _blocked_network_call("socket.socket.connect_ex"),
    )
    monkeypatch.setattr(
        socket.socket,
        "sendto",
        _blocked_network_call("socket.socket.sendto"),
    )
    monkeypatch.setattr(
        socket,
        "create_connection",
        _blocked_network_call("socket.create_connection"),
    )
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        _blocked_network_call("socket.getaddrinfo"),
    )
    yield
