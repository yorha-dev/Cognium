import json
import socket
from unittest.mock import MagicMock

import pytest

import backend.app.providers.web_fetch_provider as module
from backend.app.providers.web_fetch_provider import validate_url


def address_info(ip):
    return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, 80))]


@pytest.mark.parametrize(
    "ip", ["127.0.0.1", "10.0.0.5", "192.168.1.10", "172.16.0.1", "169.254.169.254", "::1"]
)
def test_validate_url_rejects_non_public_addresses(monkeypatch, ip):
    monkeypatch.setattr(module.socket, "getaddrinfo", lambda *args, **kwargs: address_info(ip))

    with pytest.raises(ValueError):
        validate_url("https://example.com")


def test_validate_url_accepts_public_address(monkeypatch):
    monkeypatch.setattr(
        module.socket, "getaddrinfo", lambda *args, **kwargs: address_info("93.184.216.34")
    )

    validate_url("https://example.com")


@pytest.mark.parametrize(
    "url",
    [
        "",
        "ftp://example.com",
        "http://",
        "http://user:pass@example.com",
        "https://example.com:notaport",
    ],
)
def test_validate_url_rejects_invalid_urls(url):
    with pytest.raises(ValueError):
        validate_url(url)


def test_fetch_pins_resolved_ip_and_does_not_rebind(monkeypatch):
    resolution_count = 0

    def fake_getaddrinfo(host, port, type=None):
        nonlocal resolution_count
        resolution_count += 1

        if resolution_count == 1:
            return address_info("93.184.216.34")

        return address_info("127.0.0.1")

    monkeypatch.setattr(module.socket, "getaddrinfo", fake_getaddrinfo)

    response = MagicMock()
    response.status = 200
    response.getheader.side_effect = lambda name: {
        "Content-Length": "13",
        "Content-Encoding": "",
    }.get(name)
    response.read.return_value = b"<html>hi</html>"

    connection = MagicMock()
    connection.getresponse.return_value = response

    https_connection = MagicMock(return_value=connection)

    monkeypatch.setattr(module, "_PinnedHTTPSConnection", https_connection)
    monkeypatch.setattr(
        module,
        "extract",
        lambda *args, **kwargs: json.dumps(
            {
                "title": "Example",
                "author": None,
                "date": None,
                "raw_text": "hi",
            }
        ),
    )

    result = module.TrafilaturaWebFetch().fetch(url="https://example.com")

    assert isinstance(result, module.WebFetchResponse)
    assert resolution_count == 1
    assert https_connection.call_args.args[0] == "93.184.216.34"
    assert https_connection.call_args.args[1] == "example.com"


def test_fetch_rejects_redirect_to_non_public_address(monkeypatch):
    resolution_count = 0

    def fake_getaddrinfo(host, port, type=None):
        nonlocal resolution_count
        resolution_count += 1

        if resolution_count == 1:
            return address_info("93.184.216.34")

        return address_info("127.0.0.1")

    monkeypatch.setattr(module.socket, "getaddrinfo", fake_getaddrinfo)

    response = MagicMock()
    response.status = 302
    response.getheader.side_effect = lambda name: (
        "https://evil.example/" if name == "Location" else None
    )

    connection = MagicMock()
    connection.getresponse.return_value = response

    https_connection = MagicMock(return_value=connection)

    monkeypatch.setattr(module, "_PinnedHTTPSConnection", https_connection)

    result = module.TrafilaturaWebFetch().fetch(url="https://example.com")

    assert result == "URL not permitted"
    assert resolution_count == 2
    assert https_connection.call_count == 1


def test_ssl_context_is_cached(monkeypatch):
    monkeypatch.setattr(module, "_ssl_context", None)

    factory = MagicMock(return_value=object())
    monkeypatch.setattr(module.ssl, "create_default_context", factory)

    first = module._get_ssl_context()
    second = module._get_ssl_context()

    assert first is second
    factory.assert_called_once()


def test_fetch_url_checks_cancel_event(monkeypatch):
    import threading

    cancel_event = threading.Event()
    cancel_event.set()

    with pytest.raises(module.FetchCanceledError):
        module.TrafilaturaWebFetch()._fetch_url("https://example.com", cancel_event=cancel_event)
