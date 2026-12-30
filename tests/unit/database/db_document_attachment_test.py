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


def test_delete_document_with_attachment(sqlite_engine):
    document = db.create_document(
        "attached.txt",
        10,
        "/tmp/attached.txt",
        "hash-attached",
    )
    chat = db.add_chat("chat")

    message = db.add_message(
        chat.id,
        "user",
        "hello",
        [{"name": document.name}],
    )

    assert message is not None
    assert db.delete_document({"id": document.id}) is True
    assert db.get_document_by_name(document.name) is None

    messages = db.get_messages(chat.id)

    assert len(messages) == 1
    assert messages[0]["attachments"] == []
