from unittest.mock import MagicMock

import pytest

from backend.app.security import (
    is_same_host,
    is_same_origin,
    validate_websocket_origin,
)


def make_websocket(origin=None, host="localhost:8000"):
    ws = MagicMock()
    ws.headers = {} if origin is None else {"origin": origin}
    ws.url.netloc = host

    return ws


@pytest.mark.parametrize(
    "origin", ["https://evil.example", "http://localhost.evil.example:8000", "null"]
)
def test_rejects_foreign_websocket_origin(origin):
    assert validate_websocket_origin(make_websocket(origin=origin)) is False


@pytest.mark.parametrize(
    ("origin", "host"),
    [
        ("http://localhost:8000", "localhost:8000"),
        ("http://127.0.0.1:8000", "127.0.0.1:8000"),
        ("https://localhost", "localhost"),
    ],
)
def test_accepts_local_websocket_origin(origin, host):
    assert validate_websocket_origin(make_websocket(origin=origin, host=host)) is True


def test_accepts_local_client_without_origin():
    assert validate_websocket_origin(make_websocket()) is True


def test_is_same_origin_requires_matching_host_and_http_scheme():
    assert is_same_origin("http://localhost:8000", "localhost:8000") is True

    assert is_same_origin("https://localhost:8000", "localhost:8000") is True

    assert is_same_origin("http://localhost", "localhost:8000") is False


def test_is_same_host():
    assert is_same_host("http://localhost:8000/path", "localhost:8000") is True

    assert is_same_host("https://evil.example/path", "localhost:8000") is False
