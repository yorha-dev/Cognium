import socket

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
