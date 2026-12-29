import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class ErrorCategory(Enum):
    NETWORK = "network"
    DATABASE = "database"
    INFERENCE = "inference"
    FILE = "file"
    INTERNAL = "internal"
    UNKNOW = "unknow"


class ErrorSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class Error:
    category: ErrorCategory
    severity: ErrorSeverity
    code: str
    detail: str
    description: str
    source: str
    traceback: str
    timestamp: str


class ErrorHandler:
    _instance = None
    _loop: asyncio.AbstractEventLoop | None = None
    _queue: asyncio.Queue[Error] | None = None
    _task: asyncio.Task[None] | None = None
    _sender: Callable[[dict[str, Any]], Awaitable[None]] | None = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    async def start(self, sender: Callable[[dict], Awaitable[None]]) -> None:
        if self._task is not None and not self._task.done():
            return

        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=10)
        self._sender = sender
        self._task = asyncio.create_task(self._dispatch())

    def register(
        self,
        category: ErrorCategory,
        severity: ErrorSeverity,
        code: str,
        detail: str,
        description: str,
        source: str,
        traceback: object,
    ) -> None:
        loop = self._loop
        queue = self._queue

        if loop is None or queue is None:
            logger.error("ErrorHandler has not started")
            return

        error = Error(
            category=category,
            severity=severity,
            code=code,
            detail=detail,
            description=description,
            source=source,
            traceback=self._format_traceback(traceback),
            timestamp=datetime.now(UTC).isoformat(),
        )

        # Book insertion without wait for consumer
        loop.call_soon_threadsafe(self._enqueue, error)

    def _enqueue(self, error: Error) -> None:
        queue = self._queue

        if queue is None:
            return

        try:
            queue.put_nowait(error)
        except asyncio.QueueFull:
            logger.error("Error event queue is full; event discarded")

    @staticmethod
    def _format_traceback(value: object) -> str:
        if isinstance(value, (list, tuple)):
            return "".join(str(item) for item in value)

        return str(value)

    async def _dispatch(self) -> None:
        queue = self._queue
        sender = self._sender

        if queue is None or sender is None:
            return

        while True:
            error = await queue.get()

            try:
                # Full details and traceback stay server-side. WebSocket
                # clients receive only information needed by the UI.
                logger.error(
                    "%s [%s] %s: %s", error.code, error.category.value, error.source, error.detail
                )
                logger.debug(error.traceback)

                payload = {
                    "type": "error",
                    "content": {
                        "category": error.category.value,
                        "severity": error.severity.value,
                        "code": error.code,
                        "description": error.description,
                        "source": error.source,
                        "timestamp": error.timestamp,
                    },
                }

                await sender(payload)
            except Exception:
                logger.exception("Failed to dispatch error event")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()

            with contextlib.suppress(asyncio.CancelledError):
                await self._task

        self._task = None
        self._queue = None
        self._loop = None
        self._sender = None
