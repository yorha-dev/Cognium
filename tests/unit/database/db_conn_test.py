import threading
import time
from unittest.mock import MagicMock, patch

import config
import database.db_conn as db_conn
import pytest


def make_engine(dialect_name, rows):
    engine = MagicMock()
    engine.dialect.name = dialect_name

    connection = MagicMock()
    engine.connect.return_value.__enter__.return_value = connection
    connection.execute.return_value.all.return_value = rows

    return engine, connection


def test_validate_vector_dimension_accepts_expected_dimension():
    engine, connection = make_engine(
        "postgresql",
        [(config.EMBEDDING_DIM,), (-1,)],
    )

    db_conn._validate_vector_dimension(engine)

    connection.execute.assert_called_once()


def test_validate_vector_dimension_rejects_mismatch():
    engine, _ = make_engine("postgresql", [(1023,)])

    with pytest.raises(RuntimeError, match="Embedding dimension mismatch"):
        db_conn._validate_vector_dimension(engine)


def test_init_db_memory_mode_serializes_access(monkeypatch):
    monkeypatch.setattr(config.DbConfig, "DB_PERSISTENT", "false")
    monkeypatch.setattr(config.DbConfig, "DB_ECHO", "false")
    monkeypatch.setattr(config.DbConfig, "DB_SQLITE_MODE", "memory")
    monkeypatch.setattr(config.DbConfig, "DB_SQLITE_PATH", None)

    engine = MagicMock()
    engine_factory = MagicMock(return_value=engine)

    monkeypatch.setattr(db_conn, "create_engine", engine_factory)
    monkeypatch.setattr(db_conn, "event", MagicMock())
    monkeypatch.setattr(db_conn.SQLModel.metadata, "create_all", MagicMock())

    db_conn.init_db()

    url = engine_factory.call_args.args[0]

    assert "mode=memory" in url
    assert "cache=shared" in url
    assert db_conn._sqlite_serialized is True


def test_init_db_file_mode_does_not_serialize(monkeypatch, tmp_path):
    sqlite_path = tmp_path / "nested" / "cognium.sqlite"

    monkeypatch.setattr(config.DbConfig, "DB_PERSISTENT", "false")
    monkeypatch.setattr(config.DbConfig, "DB_ECHO", "false")
    monkeypatch.setattr(config.DbConfig, "DB_SQLITE_MODE", "file")
    monkeypatch.setattr(config.DbConfig, "DB_SQLITE_PATH", str(sqlite_path))

    engine = MagicMock()
    engine_factory = MagicMock(return_value=engine)

    monkeypatch.setattr(db_conn, "create_engine", engine_factory)
    monkeypatch.setattr(db_conn, "event", MagicMock())
    monkeypatch.setattr(db_conn.SQLModel.metadata, "create_all", MagicMock())

    db_conn.init_db()

    url = engine_factory.call_args.args[0]

    assert url.startswith("sqlite:///")
    assert sqlite_path.parent.is_dir()
    assert db_conn._sqlite_serialized is False


def test_init_db_file_mode_accepts_path_without_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(config.DbConfig, "DB_PERSISTENT", "false")
    monkeypatch.setattr(config.DbConfig, "DB_ECHO", "false")
    monkeypatch.setattr(config.DbConfig, "DB_SQLITE_MODE", "file")
    monkeypatch.setattr(config.DbConfig, "DB_SQLITE_PATH", "cognium.sqlite")

    engine = MagicMock()
    engine_factory = MagicMock(return_value=engine)

    monkeypatch.setattr(db_conn, "create_engine", engine_factory)
    monkeypatch.setattr(db_conn, "event", MagicMock())
    monkeypatch.setattr(db_conn.SQLModel.metadata, "create_all", MagicMock())

    db_conn.init_db()

    assert engine_factory.call_args.args[0].endswith("cognium.sqlite")
    assert db_conn._sqlite_serialized is False


def test_validate_vector_dimension_ignores_sqlite():
    engine, connection = make_engine("sqlite", [])

    db_conn._validate_vector_dimension(engine)

    connection.execute.assert_not_called()


def test_get_engine_is_thread_safe(monkeypatch):
    db_conn._engine = None

    calls = 0
    calls_lock = threading.Lock()

    def init_db():
        nonlocal calls

        with calls_lock:
            calls += 1

        time.sleep(0.01)
        return MagicMock()

    monkeypatch.setattr(db_conn, "init_db", init_db)

    engines = []
    engines_lock = threading.Lock()

    def get_engine():
        engine = db_conn.get_engine()

        with engines_lock:
            engines.append(engine)

    threads = [threading.Thread(target=get_engine) for _ in range(8)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join(timeout=2)

    db_conn._engine = None

    assert calls == 1
    assert len(engines) == 8
    assert all(engine is engines[0] for engine in engines)


def test_ensure_message_tool_trace_column_adds_missing_column():
    engine = MagicMock()
    connection = MagicMock()
    engine.begin.return_value.__enter__.return_value = connection

    inspector = MagicMock()
    inspector.has_table.return_value = True
    inspector.get_columns.return_value = [{"name": "id"}, {"name": "content"}]

    with patch.object(db_conn, "inspect", return_value=inspector):
        db_conn._ensure_message_tool_trace_column(engine)

    connection.execute.assert_called_once()
    sql = str(connection.execute.call_args.args[0])

    assert "tool_trace" in sql


def test_ensure_message_tool_trace_column_skips_existing_column():
    engine = MagicMock()

    inspector = MagicMock()
    inspector.has_table.return_value = True
    inspector.get_columns.return_value = [{"name": "id"}, {"name": "tool_trace"}]

    with patch.object(db_conn, "inspect", return_value=inspector):
        db_conn._ensure_message_tool_trace_column(engine)

    engine.begin.assert_not_called()
