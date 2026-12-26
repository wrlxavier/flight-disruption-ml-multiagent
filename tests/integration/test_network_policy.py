"""Tests verifying that integration tests are permitted to use local loopback sockets."""

from __future__ import annotations

import socket

import pytest


@pytest.mark.integration
def test_loopback_socket_is_allowed_in_integration_tests() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        host, port = server.getsockname()

        with socket.create_connection((host, port), timeout=1) as client:
            conn, _ = server.accept()
            with conn:
                client.sendall(b"ping")
                assert conn.recv(4) == b"ping"
