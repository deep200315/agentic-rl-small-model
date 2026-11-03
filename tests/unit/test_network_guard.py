"""Non-live tests cannot reach the network (ENGINEERING.md §12)."""

import socket

import httpx
import pytest


def test_a_connection_to_an_internet_address_is_refused() -> None:
    with socket.socket() as sock, pytest.raises(RuntimeError, match="network access"):
        sock.connect(("93.184.216.34", 443))


def test_an_http_request_to_a_real_host_is_refused() -> None:
    with pytest.raises((RuntimeError, httpx.HTTPError), match="non-live test"):
        httpx.get("https://example.com", timeout=1)
