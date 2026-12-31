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
