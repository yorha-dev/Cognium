import ipaddress
import json
import socket
from abc import ABC, abstractmethod
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPDefaultErrorHandler, HTTPRedirectHandler
from urllib.request import HTTPSHandler, HTTPHandler, Request, build_opener

from trafilatura import extract

MAX_URL_LENGTH = 2048
MAX_CONTENT_LENGTH = 5 * 1024 * 1024
FETCH_TIMEOUT = 15


def validate_url(url: str) -> None:
    """Allow only public HTTP(S) URLs and reject addresses that resolve
    to private, loopback, link-local or otherwise non-global networks."""
    if not url or len(url) > MAX_URL_LENGTH:
        raise ValueError('Invalid URL')

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as err:
        raise ValueError('Invalid URL') from err

    if parsed.scheme not in ('http', 'https'):
        raise ValueError('Only HTTP(S) URLs are allowed')

    if not hostname:
        raise ValueError('URL must contain a hostname')

    if parsed.username or parsed.password:
        raise ValueError('URL must not contain credentials')

    try:
        address_infos = socket.getaddrinfo(
            hostname,
            port,
            type=socket.SOCK_STREAM
        )
    except socket.gaierror as err:
        raise ValueError('URL could not be resolved') from err

    if not address_infos:
        raise ValueError('URL could not be resolved')

    for address_info in address_infos:
        ip = ipaddress.ip_address(address_info[4][0])

        if not ip.is_global:
            raise ValueError('URL resolves to a non-public address')


class SafeRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)
        return super().redirect_request(
            req,
            fp,
            code,
            msg,
            headers,
            newurl
        )


@dataclass
class WebFetchResponse:
    url: str
    title: str
    author: str | None
    date: str | None
    content: str


class WebFetchProvider(ABC):
    @property
    def name(self):
        ...

    @abstractmethod
    def fetch(self, **kwargs) -> WebFetchResponse | str:
        ...


class WebFetchRegistry:
    _instance = None
    _engines = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def register(self, instance: WebFetchProvider):
        self._engines[instance.name] = instance

    @property
    def extractors(self):
        return [(ext[0], ext[1]) for ext in self._engines.items()]

    def get(self, name: str):
        if name in self._engines:
            return self._engines[name]

        return f"Error: {name} is not a valid web fetch engine."


class TrafilaturaWebFetch(WebFetchProvider):
    @property
    def name(self):
        return "trafilatura"

    def fetch(self, **kwargs):
        if not kwargs.get('url'):
            return 'URL not found'

        url = kwargs['url']

        try:
            validate_url(url)
        except ValueError:
            return 'URL not permitted'

        opener = build_opener(
            SafeRedirectHandler(),
            HTTPHandler(),
            HTTPSHandler(),
            HTTPDefaultErrorHandler()
        )

        request = Request(url, headers={
            'User-Agent': 'Cognium/1.0 (+local assistant)'
        })

        try:
            with opener.open(request, timeout=FETCH_TIMEOUT) as response:
                content_length = response.headers.get('Content-Length')

                if content_length and content_length.isdigit():
                    if int(content_length) > MAX_CONTENT_LENGTH:
                        return f'Page from "{url}" is too large'

                raw_page = response.read(MAX_CONTENT_LENGTH + 1)
        except (HTTPError, URLError, socket.timeout, TimeoutError):
            return f'page from "{url}" not found'

        if len(raw_page) > MAX_CONTENT_LENGTH:
            return f'Page from "{url}" is too large'

        html_page = raw_page.decode('utf-8', errors='replace')

        extracted_content = extract(
            html_page,
            with_metadata=True,
            output_format='json',
            include_comments=False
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
            title=content.get('title') or '',
            author=content.get('author'),
            date=content.get('date'),
            content=content.get('raw_text') or ''
        )
