"""Tests verifying that outbound network calls are blocked in architecture tests."""

from __future__ import annotations

import socket

import pytest


@pytest.mark.architecture
def test_network_is_blocked_in_architecture_tests(
    network_blocked_error: type[RuntimeError],
) -> None:
    with pytest.raises(network_blocked_error):
        socket.create_connection(("1.1.1.1", 80), timeout=1)
