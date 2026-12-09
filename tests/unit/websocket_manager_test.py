from unittest.mock import MagicMock, AsyncMock

import asyncio
import pytest

from backend.app.websocket_manager import WebSocketManager


@pytest.fixture
def manager():
    """Initializes WebSocketManager"""
    return WebSocketManager()


@pytest.fixture
def websocket():
    """Creates a mock websocket"""
    ws = MagicMock()
    ws.accept = AsyncMock()
    ws.send_json = AsyncMock()
    return ws


# connect()


@pytest.mark.asyncio
async def test_connect_accepts_websocket(manager, websocket):
    """Test websockt acceptance"""
    await manager.connect(websocket)

    websocket.accept.assert_awaited_once()


@pytest.mark.asyncio
async def test_connect_registers_websocket(manager, websocket):
    """Test if connect() register the webocket"""
    await manager.connect(websocket)

    assert websocket in manager._connections


@pytest.mark.asyncio
async def test_connect_creates_send_lock(manager, websocket):
    """Test if connect() cretes send_lock"""
    await manager.connect(websocket)

    assert websocket in manager._send_locks
    assert isinstance(manager._send_locks[websocket], asyncio.Lock)


@pytest.mark.asyncio
async def test_connect_initializes_connection_only_after_accept(
    manager,
    websocket
):
    """Test if connection initilization only occurs after accept"""
    websocket.accept.side_effect = RuntimeError("Accept failed")

    with pytest.raises(RuntimeError):
        await manager.connect(websocket)

    assert websocket not in manager._connections
    assert websocket not in manager._send_locks


@pytest.mark.asyncio
async def test_connections_have_independent_locks(manager):
    """Test if each websocket has an independent send_lock"""
    ws1 = MagicMock()
    ws2 = MagicMock()

    for ws in (ws1, ws2):
        ws.accept = AsyncMock()
        ws.send_json = AsyncMock()

        await manager.connect(ws)

    lock1 = manager._send_locks[ws1]
    lock2 = manager._send_locks[ws2]

    assert lock1 is not lock2


# disconnect()


@pytest.mark.asyncio
async def test_disconnect_removes_connection(manager, websocket):
    """Test if disconnect() removes websocket connection"""
    await manager.connect(websocket)

    manager.disconnect(websocket)

    assert websocket not in manager._connections


@pytest.mark.asyncio
async def test_disconnect_removes_send_lock(manager, websocket):
    """Test if disconnect() removes send_lock"""
    await manager.connect(websocket)

    manager.disconnect(websocket)

    assert websocket not in manager._send_locks


def test_disconnect_unknown_websocket(manager, websocket):
    """Test disconnect() unknown websocket"""
    manager.disconnect(websocket)

    assert websocket not in manager._connections
    assert websocket not in manager._send_locks


@pytest.mark.asyncio
async def test_disconnect_is_idempotent(manager, websocket):
    """Test if disconnect() is idempotent"""
    await manager.connect(websocket)

    manager.disconnect(websocket)
    manager.disconnect(websocket)

    assert websocket not in manager._connections
    assert websocket not in manager._send_locks


# send_json()


@pytest.mark.asyncio
async def test_send_json_success(manager, websocket):
    """Test send_json() on success"""
    await manager.connect(websocket)

    payload = {"event": "message", "data": "Hello"}

    result = await manager.send_json(websocket, payload)

    assert result is True
    websocket.send_json.assert_awaited_once_with(payload)


@pytest.mark.asyncio
async def test_send_json_unknown_websocket(manager, websocket):
    """Test send_json() with an unknown websocket"""
    payload = {"event": "message"}

    result = await manager.send_json(websocket, payload)

    assert result is False
    websocket.send_json.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_json_disconnects_on_failure(manager, websocket, caplog):
    """Test if send_json() disconnects on failure"""
    await manager.connect(websocket)

    websocket.send_json.side_effect = RuntimeError("Connection lost")

    result = await manager.send_json(websocket, {"event": "message"})

    assert result is False
    assert websocket not in manager._connections
    assert websocket not in manager._send_locks
    assert "WebSocket send failed" in caplog.text


@pytest.mark.asyncio
async def test_send_json_releases_lock_after_failure(manager, websocket):
    """Test if send_json() releases lock after failure"""
    await manager.connect(websocket)

    lock = manager._send_locks[websocket]
    websocket.send_json.side_effect = RuntimeError("Connection lost")

    await manager.send_json(websocket, {"event": "message"})

    assert not lock.locked()


@pytest.mark.asyncio
async def test_send_json_serializes_concurrent_sends(manager, websocket):
    """Test if send_json() serializes concurrent sends"""
    await manager.connect(websocket)

    active_sends = 0
    max_concurrent_sends = 0

    async def mock_send(payload):
        nonlocal active_sends, max_concurrent_sends

        active_sends += 1
        max_concurrent_sends = max(
            max_concurrent_sends,
            active_sends
        )

        await asyncio.sleep(0.01)

        active_sends -= 1

    websocket.send_json.side_effect = mock_send

    results = await asyncio.gather(
        *(
            manager.send_json(websocket, {"id": i})
            for i in range(5)
        )
    )

    assert all(results)
    assert max_concurrent_sends == 1
    assert websocket.send_json.await_count == 5


# broadcast()


@pytest.mark.asyncio
async def test_broadcast_sends_to_all_connections(manager):
    """Test if broadcast() sends to all connections"""
    websockets = [MagicMock() for _ in range(3)]

    for ws in websockets:
        ws.accept = AsyncMock()
        ws.send_json = AsyncMock()

        await manager.connect(ws)

    payload = {"event": "broadcast", "data": "Hello"}

    await manager.broadcast(payload)

    for ws in websockets:
        ws.send_json.assert_awaited_once_with(payload)


@pytest.mark.asyncio
async def test_broadcast_without_connections(manager):
    """Test broadcast() without connections"""
    manager.send_json = AsyncMock()

    await manager.broadcast({"event": "broadcast"})

    manager.send_json.assert_not_awaited()


@pytest.mark.asyncio
async def test_broadcast_continues_after_connection_failure(manager):
    """Test if broadcast() continues after connection failure"""
    failing_ws = MagicMock()
    working_ws = MagicMock()

    for ws in (failing_ws, working_ws):
        ws.accept = AsyncMock()
        ws.send_json = AsyncMock()

        await manager.connect(ws)

    failing_ws.send_json.side_effect = RuntimeError("Connection lost")

    payload = {"event": "broadcast"}

    await manager.broadcast(payload)

    assert working_ws.send_json.await_count == 1
    assert failing_ws not in manager._connections
    assert working_ws in manager._connections


@pytest.mark.asyncio
async def test_broadcast_does_not_propagate_send_exceptions(manager):
    """Test if broadcast() does not propagate exceptions"""
    ws = MagicMock()
    ws.accept = AsyncMock()
    ws.send_json = AsyncMock(side_effect=RuntimeError("Connection lost"))

    await manager.connect(ws)

    await manager.broadcast({"event": "broadcast"})

    assert ws not in manager._connections


@pytest.mark.asyncio
async def test_broadcast_does_not_modify_connection_snapshot(manager):
    """Test if broadcast() does not modify connections snapshot"""
    ws = MagicMock()
    ws.accept = AsyncMock()
    ws.send_json = AsyncMock()

    await manager.connect(ws)

    original_connections = set(manager._connections)

    await manager.broadcast({"event": "broadcast"})

    assert original_connections == {ws}
