import threading

import config
import database as db
import database.db_conn as db_conn
import pytest


@pytest.fixture
def sqlite_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PATH", (str(tmp_path), None))
    monkeypatch.setattr(config.DbConfig, "DB_PERSISTENT", "false")
    monkeypatch.setattr(config.DbConfig, "DB_ECHO", "false")
    monkeypatch.setattr(db_conn, "_engine", None)

    yield db.get_engine()

    monkeypatch.setattr(db_conn, "_engine", None)


def test_concurrent_sqlite_writes_are_serialized(sqlite_engine):
    errors: list[Exception] = []
    thread_count = 8

    def worker(worker_id: int):
        try:
            chat = db.add_chat(f"chat-{worker_id}")

            assert chat is not None

            for index in range(3):
                message = db.add_message(
                    chat.id,
                    "user",
                    f"message-{index}",
                    [],
                )

                assert message is not None
        except Exception as err:
            errors.append(err)

    threads = [
        threading.Thread(target=worker, args=(worker_id,)) for worker_id in range(thread_count)
    ]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join(timeout=30)
        assert not thread.is_alive()

    assert errors == []
    assert len(db.get_chats()) == thread_count
    assert len(db.get_messages(db.get_chats()[0].id)) == 3
