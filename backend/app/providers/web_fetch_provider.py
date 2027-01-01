import gzip
import http.client as http_client
import ipaddress
import json
import socket
import ssl
import threading
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

from trafilatura import extract

MAX_URL_LENGTH = 2048
MAX_CONTENT_LENGTH = 5 * 1024 * 1024
MAX_REDIRECTS = 5
FETCH_TIMEOUT = 15
USER_AGENT = "Cognium/1.0 (+local assistant)"

_ssl_context: ssl.SSLContext | None = None
_ssl_context_lock = threading.Lock()


def _get_ssl_context() -> ssl.SSLContext:
    global _ssl_context

    if _ssl_context is None:
        with _ssl_context_lock:
            if _ssl_context is None:
                _ssl_context = ssl.create_default_context()

    return _ssl_context


def _parse_url(url: str):
    if not url or len(url) > MAX_URL_LENGTH:
        raise ValueError("Invalid URL")

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as err:
        raise ValueError("Invalid URL") from err

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only HTTP(S) URLs are allowed")

    if not hostname:
        raise ValueError("URL must contain a hostname")

    if parsed.username or parsed.password:
        raise ValueError("URL must not contain credentials")

    return parsed, hostname, port


def _resolve_public_url(url: str) -> tuple[str, int]:
    """Resolve a URL once and return a pinned public address."""
    parsed, hostname, port = _parse_url(url)

    try:
        address_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as err:
        raise ValueError("URL could not be resolved") from err

    if not address_infos:
        raise ValueError("URL could not be resolved")

    for address_info in address_infos:
        ip = ipaddress.ip_address(address_info[4][0])

        if not ip.is_global:
            raise ValueError("URL resolves to a non-public address")

    resolved_port = port or (443 if parsed.scheme == "https" else 80)

    return str(address_infos[0][4][0]), int(resolved_port)


def validate_url(url: str) -> None:
    """Allow only public HTTP(S) URLs and reject addresses that resolve
    to private, loopback, link-local or otherwise non-public networks."""
    _resolve_public_url(url)


@dataclass
class WebFetchResponse:
    url: str
    title: str
    author: str | None
    date: str | None
    content: str


class WebFetchProvider(ABC):
    @property
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def fetch(self, **kwargs) -> WebFetchResponse | str: ...


class WebFetchRegistry:
    _instance = None
    _engines: dict[str, WebFetchProvider] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def register(self, instance: WebFetchProvider):
        self._engines[instance.name] = instance

    @property
    def extractors(self):
        return [(ext[0], ext[1]) for ext in self._engines.items()]

    def get(self, name: str) -> WebFetchProvider | str:
        if name in self._engines:
            return self._engines[name]

        return f"Error: {name} is not a valid web fetch engine."


class _PinnedHTTPSConnection(http_client.HTTPSConnection):
    """Connect to a validated IP while preserving hostname-based TLS SNI."""

    def __init__(self, ip: str, hostname: str, port: int, timeout: float, context):
        super().__init__(hostname, port, timeout=timeout, context=context)

        self._pinned_ip = ip
        self._pinned_hostname = hostname
        self._ssl_context = context

    def connect(self):
        self.host = self._pinned_ip
        http_client.HTTPConnection.connect(self)

        self.host = self._pinned_hostname
        self.sock = self._ssl_context.wrap_socket(
            self.sock,
            server_hostname=self._pinned_hostname,
        )


def _request_path(parsed) -> str:
    path = parsed.path or "/"

    if parsed.query:
        path = f"{path}?{parsed.query}"

    return path


def _decompress(raw_page: bytes, encoding: str) -> bytes:
    encoding = encoding.lower().strip()

    if encoding == "gzip":
        return gzip.decompress(raw_page)

    if encoding == "deflate":
        try:
            return zlib.decompress(raw_page)
        except zlib.error:
            return zlib.decompress(raw_page, -zlib.MAX_WBITS)

    return raw_page


class FetchCanceledError(Exception):
    """Raised when a fetch is canceled through its cancel_event."""


class TrafilaturaWebFetch(WebFetchProvider):
    @property
    def name(self) -> str:
        return "trafilatura"

    @staticmethod
    def _check_cancel(cancel_event) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise FetchCanceledError("Web fetch canceled")

    def _fetch_url(self, url: str, cancel_event=None) -> str:
        current_url = url

        for _ in range(MAX_REDIRECTS + 1):
            self._check_cancel(cancel_event)
            parsed, hostname, _ = _parse_url(current_url)
            ip, port = _resolve_public_url(current_url)

            headers = {
                "Host": parsed.netloc,
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Encoding": "identity",
            }

            connection: http_client.HTTPConnection

            try:
                if parsed.scheme == "https":
                    connection = _PinnedHTTPSConnection(
                        ip,
                        hostname,
                        port,
                        FETCH_TIMEOUT,
                        _get_ssl_context(),
                    )
                else:
                    connection = http_client.HTTPConnection(
                        ip,
                        port,
                        timeout=FETCH_TIMEOUT,
                    )

                try:
                    self._check_cancel(cancel_event)
                    connection.request("GET", _request_path(parsed), headers=headers)
                    response = connection.getresponse()
                    self._check_cancel(cancel_event)

                    if response.status in (301, 302, 303, 307, 308):
                        location = response.getheader("Location")

                        if not location:
                            return f'page from "{url}" not found'

                        current_url = urljoin(current_url, location)
                        continue

                    if not 200 <= response.status < 300:
                        return f'page from "{url}" not found'

                    content_length = response.getheader("Content-Length")

                    if (
                        content_length
                        and content_length.isdigit()
                        and int(content_length) > MAX_CONTENT_LENGTH
                    ):
                        return f'Page from "{url}" is too large'

                    raw_page = response.read(MAX_CONTENT_LENGTH + 1)
                    content_encoding = response.getheader("Content-Encoding") or ""
                finally:
                    connection.close()
            except (http_client.HTTPException, OSError):
                return f'page from "{url}" not found'

            if len(raw_page) > MAX_CONTENT_LENGTH:
                return f'Page from "{url}" is too large'

            try:
                raw_page = _decompress(raw_page, content_encoding)
            except (OSError, zlib.error, EOFError):
                return f'Extraction of "{url}" has failed'

            if len(raw_page) > MAX_CONTENT_LENGTH:
                return f'Page from "{url}" is too large'

            return raw_page.decode("utf-8", errors="replace")

        return f'Page from "{url}" has too many redirects'

    def fetch(self, **kwargs):
        if not kwargs.get("url"):
            return "URL not found"

        url = kwargs["url"]
        cancel_event = kwargs.get("cancel_event")
        self._check_cancel(cancel_event)

        try:
            html_page = self._fetch_url(url, cancel_event=cancel_event)
        except ValueError:
            return "URL not permitted"

        self._check_cancel(cancel_event)

        extracted_content = extract(
            html_page, with_metadata=True, output_format="json", include_comments=False
        )
        if not extracted_content:
            return f'Extraction of "{url}" has failed'

        try:
            content = json.loads(extracted_content)
        except json.JSONDecodeError:
            return f'Extraction of "{url}" has failed'

        if not isinstance(content, dict):
            return f'Extraction of "{url}" has failed'

        return WebFetchResponse(
            url=url,
            title=content.get("title") or "",
            author=content.get("author"),
            date=content.get("date"),
            content=content.get("raw_text") or "",
        )
