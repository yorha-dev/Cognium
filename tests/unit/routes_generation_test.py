import asyncio
import concurrent.futures
import contextlib
import threading

import backend.app.routes.routes as routes


def run_loop_in_thread():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()

    return loop, thread


def stop_loop(loop, thread):
    async def cancel_pending():
        tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]

        for task in tasks:
            task.cancel()

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    with contextlib.suppress(RuntimeError, concurrent.futures.TimeoutError):
        asyncio.run_coroutine_threadsafe(cancel_pending(), loop).result(timeout=1)

    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=2)
    loop.close()


def test_enqueue_generation_waits_and_times_out_on_full_queue():
    loop, thread = run_loop_in_thread()

    try:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1)
        cancel_event = threading.Event()

        asyncio.run_coroutine_threadsafe(queue.put("occupied"), loop).result(timeout=1)

        assert (
            routes._enqueue_generation(
                queue,
                loop,
                "chunk",
                timeout=0.01,
                cancel_event=cancel_event,
            )
            is False
        )
        assert cancel_event.is_set()
    finally:
        stop_loop(loop, thread)


def test_enqueue_generation_puts_when_space_is_available():
    loop, thread = run_loop_in_thread()

    try:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1)
        cancel_event = threading.Event()

        assert (
            routes._enqueue_generation(
                queue,
                loop,
                "chunk",
                timeout=1,
                cancel_event=cancel_event,
            )
            is True
        )
        assert queue.get_nowait() == "chunk"
        assert not cancel_event.is_set()
    finally:
        stop_loop(loop, thread)


def test_enqueue_generation_skips_when_cancelled():
    loop, thread = run_loop_in_thread()

    try:
        queue: asyncio.Queue = asyncio.Queue(maxsize=1)
        cancel_event = threading.Event()
        cancel_event.set()

        assert (
            routes._enqueue_generation(
                queue,
                loop,
                "chunk",
                timeout=1,
                cancel_event=cancel_event,
            )
            is False
        )
        assert queue.empty()
    finally:
        stop_loop(loop, thread)


def test_history_content_includes_condensed_tool_trace():
    assert routes._history_content({"content": "answer", "tool_trace": None}) == "answer"
    assert (
        routes._history_content({"content": "answer", "tool_trace": 'rag({}) -> "ok"'})
        == 'answer\n\n[Tool trace]\nrag({}) -> "ok"'
    )


def test_schedule_memorization_runs_in_background(monkeypatch):
    calls = []

    class Executor:
        def memorize_final_answer(self, *args, **kwargs):
            calls.append((args, kwargs))

    routes._schedule_memorization(Executor(), "model", "answer", {"memory_timeout": 2.0})
    import time

    deadline = time.perf_counter() + 2.0

    while not calls and time.perf_counter() < deadline:
        time.sleep(0.01)

    assert calls == [(("model", "answer"), {"memory_timeout": 2.0})]


def test_schedule_memorization_registers_timeout(monkeypatch):
    import time
    from unittest.mock import patch

    class SlowExecutor:
        def memorize_final_answer(self, *args, **kwargs):
            time.sleep(0.3)

    with patch.object(routes, "ErrorHandler") as handler:
        started = time.perf_counter()
        routes._schedule_memorization(
            SlowExecutor(),
            "model",
            "answer",
            {"memory_timeout": 0.01},
        )
        elapsed = time.perf_counter() - started

        deadline = time.perf_counter() + 1.0

        while not handler.return_value.register.called and time.perf_counter() < deadline:
            time.sleep(0.01)

    assert elapsed < 0.2
    handler.return_value.register.assert_called_once()
    assert handler.return_value.register.call_args.kwargs["code"] == "MEMORY_TIMEOUT"


def test_wait_for_pending_memory_waits_for_future():
    import time
    from unittest.mock import patch

    future = concurrent.futures.Future()
    pending = {"future": future, "timeout": 1.0}

    def complete():
        time.sleep(0.05)
        future.set_result(None)

    thread = threading.Thread(target=complete, daemon=True)
    thread.start()

    started = time.perf_counter()

    with patch.object(routes, "ErrorHandler"):
        asyncio.run(routes._wait_for_pending_memory(pending))

    assert time.perf_counter() - started >= 0.03
    assert pending["future"] is None


def test_wait_for_pending_memory_is_bounded_by_timeout():
    import time

    future = concurrent.futures.Future()
    pending = {"future": future, "timeout": 0.01}

    started = time.perf_counter()
    asyncio.run(routes._wait_for_pending_memory(pending))

    assert time.perf_counter() - started < 0.2
    assert pending["future"] is None
