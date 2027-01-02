import asyncio
import concurrent.futures
import threading
from collections.abc import Coroutine
from typing import Any

_loop_runners: dict[str, "EventLoopRunner"] = {}
_loop_runners_lock = threading.Lock()


class EventLoopRunner:
    """Owns a daemon event loop that synchronous code can submit work to."""

    def __init__(self, name: str):
        self._name = name
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._name

    def get_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None or not self._loop.is_running():
                loop = asyncio.new_event_loop()
                thread = threading.Thread(
                    target=loop.run_forever,
                    name=f"cognium-{self._name}",
                    daemon=True,
                )
                thread.start()
                self._loop = loop
                self._thread = thread

            return self._loop

    def submit(self, coro: Coroutine[Any, Any, Any]) -> concurrent.futures.Future[Any]:
        return asyncio.run_coroutine_threadsafe(coro, self.get_loop())

    async def await_on(self, coro: Coroutine[Any, Any, Any]):
        current = asyncio.get_running_loop()
        loop = self.get_loop()

        if current is loop:
            return await coro

        return await asyncio.wrap_future(self.submit(coro))


def get_event_loop_runner(name: str) -> EventLoopRunner:
    with _loop_runners_lock:
        runner = _loop_runners.get(name)

        if runner is None:
            runner = EventLoopRunner(name)
            _loop_runners[name] = runner

        return runner
