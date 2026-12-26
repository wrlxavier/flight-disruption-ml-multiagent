"""Tests verifying that outbound network calls are blocked in unit tests."""

from __future__ import annotations

import socket

import pytest


@pytest.mark.unit
def test_create_connection_is_blocked_in_unit_tests(
    network_blocked_error: type[RuntimeError],
) -> None:
    with pytest.raises(network_blocked_error):
        socket.create_connection(("1.1.1.1", 80), timeout=1)


@pytest.mark.unit
def test_raw_socket_connect_is_blocked_in_unit_tests(
    network_blocked_error: type[RuntimeError],
) -> None:
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
        pytest.raises(network_blocked_error),
    ):
        sock.connect(("1.1.1.1", 80))


@pytest.mark.unit
def test_dns_lookup_is_blocked_in_unit_tests(
    network_blocked_error: type[RuntimeError],
) -> None:
    with pytest.raises(network_blocked_error):
        socket.getaddrinfo("example.com", 80)


@pytest.mark.unit
def test_udp_sendto_is_blocked_in_unit_tests(
    network_blocked_error: type[RuntimeError],
) -> None:
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock,
        pytest.raises(network_blocked_error),
    ):
        sock.sendto(b"ping", ("1.1.1.1", 53))
