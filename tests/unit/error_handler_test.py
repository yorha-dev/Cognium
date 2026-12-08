from datetime import datetime, UTC
from threading import Thread
from unittest.mock import AsyncMock, patch

import asyncio
import pytest

from backend.app.error_handler import ErrorHandler, ErrorCategory, ErrorSeverity, Error


class ExpectedError:
    CATEGORY = ErrorCategory.UNKNOW
    SEVERITY = ErrorSeverity.ERROR
    CODE = "TEST_EVENT"
    DETAIL = "Test event"
    DESCRIPTION = "Test event."
    SOURCE = "test"
    TRACEBACK = "Traceback: ..."


@pytest.fixture
def error_handler():
    """Initialize and clean ErrorHandler singleton"""
    instance = ErrorHandler()

    instance._loop = None
    instance._queue = None
    instance._task = None
    instance._sender = None

    yield instance

    if instance._task is not None:
        instance._task.cancel()

    instance._loop = None
    instance._queue = None
    instance._task = None
    instance._sender = None

# INITIALIZATION AND STOP


def test_singleton():
    """Test if ErrorHaandler is a singleton class"""
    instance1 = ErrorHandler()
    instance2 = ErrorHandler()

    assert instance1 is instance2


@pytest.mark.asyncio
async def test_initialization(error_handler):
    """Test ErrorHandler initialization"""
    sender = AsyncMock()

    await error_handler.start(sender)

    assert error_handler._loop is not None
    assert error_handler._queue is not None
    assert error_handler._task is not None
    assert error_handler._sender is sender


@pytest.mark.asyncio
async def test_stop(error_handler):
    """Test stop() behavior"""
    await error_handler.start(AsyncMock())

    await error_handler.stop()

    assert error_handler._loop is None
    assert error_handler._queue is None
    assert error_handler._task is None
    assert error_handler._sender is None


@pytest.mark.asyncio
async def test_stop_before_start(error_handler):
    """Test stop() before start()"""
    await error_handler.stop()

    assert error_handler._loop is None
    assert error_handler._queue is None
    assert error_handler._task is None
    assert error_handler._sender is None


@pytest.mark.asyncio
async def test_start_after_stop(error_handler):
    """Test start() after stop()"""
    sender = AsyncMock()

    await error_handler.stop()

    await error_handler.start(sender)

    assert error_handler._loop is not None
    assert error_handler._queue is not None
    assert error_handler._task is not None
    assert error_handler._sender is sender


@pytest.mark.asyncio
async def test_double_initialization(error_handler):
    """Test if ErrorHandler initializes twice"""
    sender = AsyncMock()

    await error_handler.start(sender)
    first_task = error_handler._task

    await error_handler.start(sender)

    assert error_handler._task is first_task

    await error_handler.stop()

# ERROR REGISTRER


def test_register_before_start(error_handler, caplog):
    """Test ErrorHndler register() before start()"""
    error_handler.register(
        category=ErrorCategory.UNKNOW,
        severity=ErrorSeverity.ERROR,
        code="TEST_EVENT",
        detail="Test event",
        description="Test event.",
        source="test",
        traceback="Traceback: ..."
    )

    assert "ErrorHandler has not started" in caplog.text


@pytest.mark.asyncio
async def test_creates_error_event(error_handler):
    """Test ErrorHandler register() by creating an error event"""
    await error_handler.start(AsyncMock())

    with patch.object(error_handler, "_enqueue") as enqueue_mock:
        error_handler.register(
            category=ExpectedError.CATEGORY,
            severity=ExpectedError.SEVERITY,
            code=ExpectedError.CODE,
            detail=ExpectedError.DETAIL,
            description=ExpectedError.DESCRIPTION,
            source=ExpectedError.SOURCE,
            traceback=ExpectedError.TRACEBACK
        )

        await asyncio.sleep(0)

        enqueue_mock.assert_called_once()

        event = enqueue_mock.call_args.args[0]

        assert isinstance(event, Error)
        assert event.category == ExpectedError.CATEGORY
        assert event.severity == ExpectedError.SEVERITY
        assert event.code == ExpectedError.CODE
        assert event.detail == ExpectedError.DETAIL
        assert event.description == ExpectedError.DESCRIPTION
        assert event.source == ExpectedError.SOURCE
        assert event.traceback == ExpectedError.TRACEBACK
        assert datetime.fromisoformat(event.timestamp).tzinfo is not None

    await error_handler.stop()


@pytest.mark.asyncio
async def test_register_from_other_thread(error_handler):
    """Test ErrorHandler register() called from other thread"""
    sender = AsyncMock()

    await error_handler.start(sender)

    thread = Thread(
        target=error_handler.register,
        kwargs={
            "category": ExpectedError.CATEGORY,
            "severity": ExpectedError.SEVERITY,
            "code": ExpectedError.CODE,
            "detail": ExpectedError.DETAIL,
            "description": ExpectedError.DESCRIPTION,
            "source": ExpectedError.SOURCE,
            "traceback": ExpectedError.TRACEBACK
        }
    )

    thread.start()
    await asyncio.to_thread(thread.join)

    sender.assert_awaited_once()

    await error_handler.stop()

# QUEUE MANAGE TESTS


@pytest.mark.asyncio
async def test_enqueue(error_handler):
    """Test ErrorHandler enqueue()"""
    await error_handler.start(AsyncMock())

    error_handler._task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await error_handler._task

    error_handler._task = None

    error = Error(
        category=ExpectedError.CATEGORY,
        severity=ExpectedError.SEVERITY,
        code=ExpectedError.CODE,
        detail=ExpectedError.DETAIL,
        description=ExpectedError.DESCRIPTION,
        source=ExpectedError.SOURCE,
        traceback=ExpectedError.TRACEBACK,
        timestamp=datetime.now(UTC).isoformat()
    )

    error_handler._enqueue(error=error)

    event = error_handler._queue.get_nowait()

    assert event is error

    await error_handler.stop()


@pytest.mark.asyncio
async def test_enqueue_full_queue(error_handler, caplog):
    """Test ErrorHandler enqueue() adding an error with full queue"""
    await error_handler.start(AsyncMock())

    error_handler._task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await error_handler._task

    error_handler._task = None

    for i in range(20):
        error = Error(
            category=ExpectedError.CATEGORY,
            severity=ExpectedError.SEVERITY,
            code=str(i),
            detail=ExpectedError.DETAIL,
            description=ExpectedError.DESCRIPTION,
            source=ExpectedError.SOURCE,
            traceback=ExpectedError.TRACEBACK,
            timestamp=datetime.now(UTC).isoformat()
        )

        error_handler._enqueue(error=error)

    assert "Error event queue is full; event discarted" in caplog.text

    await error_handler.stop()


@pytest.mark.asyncio
async def test_enqueue_process_in_order(error_handler):
    """Test if enqueue() process errors in order"""
    await error_handler.start(AsyncMock())

    error_handler._task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await error_handler._task

    error_handler._task = None

    for i in range(5):
        error = Error(
            category=ExpectedError.CATEGORY,
            severity=ExpectedError.SEVERITY,
            code=str(i),
            detail=ExpectedError.DETAIL,
            description=ExpectedError.DESCRIPTION,
            source=ExpectedError.SOURCE,
            traceback=ExpectedError.TRACEBACK,
            timestamp=datetime.now(UTC).isoformat()
        )

        error_handler._enqueue(error=error)

    events = [
        error_handler._queue.get_nowait() for _ in range(5)
    ]

    assert [event.code for event in events] == [str(i) for i in range(5)]

    await error_handler.stop()


# PAYLOAD AND DISPATCH


@pytest.mark.asyncio
async def test_dispatch_calls_sender(error_handler):
    """Test if dispatch() calls sender"""
    sender = AsyncMock()

    await error_handler.start(sender)

    error_handler.register(
        category=ExpectedError.CATEGORY,
        severity=ExpectedError.SEVERITY,
        code=ExpectedError.CODE,
        detail=ExpectedError.DETAIL,
        description=ExpectedError.DESCRIPTION,
        source=ExpectedError.SOURCE,
        traceback=ExpectedError.TRACEBACK
    )

    for _ in range(10):
        if sender.await_count:
            break

        await asyncio.sleep(0)

    sender.assert_awaited_once()

    await error_handler.stop()


@pytest.mark.asyncio
async def test_dispatch_continues_after_sender_failure(error_handler):
    """Test if dispatch() continues operational if sender fails"""
    sender = AsyncMock(
        side_effect=[
            RuntimeError("Connection failed"),
            None
        ]
    )

    await error_handler.start(sender)

    error_handler.register(
        ErrorCategory.NETWORK,
        ErrorSeverity.ERROR,
        "NET001",
        "First error",
        "First description",
        "API",
        ""
    )

    error_handler.register(
        ErrorCategory.FILE,
        ErrorSeverity.WARNING,
        "FILE001",
        "Second error",
        "Second description",
        "FileExtractor",
        ""
    )

    for _ in range(20):
        if sender.await_count == 2:
            break

        await asyncio.sleep(0)

    assert sender.await_count == 2
    assert not error_handler._task.done()

    await error_handler.stop()


@pytest.mark.asyncio
async def test_dispatch_payload_structure(error_handler):
    """Test payload structure"""
    sender = AsyncMock()

    await error_handler.start(sender)

    error_handler.register(
        category=ErrorCategory.NETWORK,
        severity=ErrorSeverity.ERROR,
        code="CONNECTION_ERROR",
        detail="Connection failed",
        description="Network unavailable",
        source="API",
        traceback="Traceback: ..."
    )

    for _ in range(20):
        if sender.await_count:
            break

        await asyncio.sleep(0)

    sender.assert_awaited_once()

    payload = sender.await_args.args[0]

    assert payload["type"] == "error"

    content = payload["content"]

    assert content["category"] == str(ErrorCategory.NETWORK)
    assert content["severity"] == str(ErrorSeverity.ERROR)
    assert content["code"] == "CONNECTION_ERROR"
    assert content["detail"] == "Connection failed"
    assert content["description"] == "Network unavailable"
    assert content["source"] == "API"
    assert content["traceback"] == "Traceback: ..."
    assert content["timestamp"] is not None

    await error_handler.stop()
