from urllib.parse import urlsplit

from fastapi import HTTPException, WebSocket, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

UNSAFE_METHODS = frozenset(('POST', 'PUT', 'PATCH', 'DELETE'))


def _host_only(value: str) -> str | None:
    try:
        parsed = urlsplit(value)

        if not parsed.netloc:
            parsed = urlsplit(f'//{value}')

        return parsed.netloc or None
    except ValueError:
        return None


def is_same_origin(origin: str | None, host: str | None) -> bool:
    if not origin or not host:
        return False

    try:
        origin_parts = urlsplit(origin)
    except ValueError:
        return False

    if origin_parts.scheme not in ('http', 'https'):
        return False

    return origin_parts.netloc == host


def is_same_host(referer: str | None, host: str | None) -> bool:
    if not referer or not host:
        return False

    try:
        referer_parts = urlsplit(referer)
    except ValueError:
        return False

    return referer_parts.netloc == host


def validate_request_origin(request: Request) -> None:
    """Reject cross-site state-changing requests that lack a valid Origin."""
    if request.method not in UNSAFE_METHODS:
        return

    origin = request.headers.get('origin')
    referer = request.headers.get('referer')

    if origin:
        if not is_same_origin(origin, request.url.netloc):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail='Cross-origin request rejected'
            )
        return

    # Requests without Origin are normal for local CLI clients. Browser
    # requests without Origin but with a foreign Referer are not.
    if referer and not is_same_host(referer, request.url.netloc):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail='Cross-site request rejected'
        )


class OriginValidationMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        try:
            validate_request_origin(request)
        except HTTPException as err:
            return JSONResponse(
                status_code=err.status_code,
                content={'detail': err.detail}
            )

        return await call_next(request)


def validate_websocket_origin(ws: WebSocket) -> bool:
    origin = ws.headers.get('origin')

    # Local non-browser clients may omit Origin. Browsers always send it,
    # so a foreign Origin is rejected before accepting the connection.
    if origin and not is_same_origin(origin, ws.url.netloc):
        return False

    return True
