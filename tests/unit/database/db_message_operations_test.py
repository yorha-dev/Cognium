from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import backend.app.database.db_operations.db_message_operations as operations
from backend.app.database.db_operations.db_message_operations import Message


@pytest.fixture
def session():
    return MagicMock()


@pytest.fixture
def db_session(session):
    with patch.object(operations, "get_engine", return_value=MagicMock()), \
         patch.object(operations, "Session") as session_cls:
        session_cls.return_value.__enter__.return_value = session
        session_cls.return_value.__exit__.return_value = False
        yield session


def make_message(
    msg_id: int | None,
    role: str,
    content: str,
    chat_id: int = 10
):
    message = Message(
        id=msg_id,
        role=role,
        content=content,
        timestamp=None,
        chat_id=chat_id
    )
    message.attachments = []

    return message


class TestAddMessage:
    def test_creates_message_without_attachments(self, db_session):
        chat = MagicMock()
        db_session.exec.return_value.one_or_none.return_value = chat

        db_session.refresh.side_effect = lambda msg: setattr(msg, "id", 1)

        result = operations.add_message(
            10,
            "user",
            "Hello",
            []
        )

        db_session.add.assert_called_once()

        message = db_session.add.call_args.args[0]

        assert isinstance(message, Message)
        assert message.role == "user"
        assert message.content == "Hello"
        assert message.chat_id == 10
        assert message.chat is chat
        assert message.attachments == []

        db_session.commit.assert_called_once()
        db_session.refresh.assert_called_once_with(message)

        assert result is message

    def test_returns_none_when_message_has_no_id(self, db_session):
        chat = MagicMock()
        db_session.exec.return_value.one_or_none.return_value = chat

        db_session.refresh.side_effect = lambda msg: None

        result = operations.add_message(
            10,
            "user",
            "Hello",
            []
        )

        db_session.add.assert_called_once()
        db_session.commit.assert_called_once()
        db_session.refresh.assert_called_once()

        assert result is None

    def test_resolves_document_attachments(self, db_session):
        chat = MagicMock()
        db_session.exec.return_value.one_or_none.return_value = chat

        db_session.refresh.side_effect = lambda msg: setattr(msg, "id", 1)

        document = SimpleNamespace(id=20, name="file.txt")

        with patch.object(
            operations,
            "get_document_by_name",
            return_value=document
        ) as get_document:

            result = operations.add_message(
                10,
                "user",
                "test attachment",
                [{"name": "file.txt"}]
            )

        message = db_session.add.call_args.args[0]

        get_document.assert_called_once_with("file.txt")

        assert len(message.attachments) == 1
        assert message.attachments[0].message_id is None
        assert message.attachments[0].document_id == 20

        assert result is message
        db_session.commit.assert_called_once()

    def test_registers_commit_failure(self, db_session):
        db_session.exec.return_value.one_or_none.return_value = MagicMock()
        db_session.commit.side_effect = RuntimeError("Commit failed")

        with patch.object(
            operations, "ErrorHandler"
        ) as handler:
            with pytest.raises(RuntimeError, match="Commit failed"):
                operations.add_message(
                    10,
                    "user",
                    "Hello",
                    []
                )

        db_session.rollback.assert_called_once()
        handler.return_value.register.assert_called_once()

        kwargs = handler.return_value.register.call_args.kwargs

        assert kwargs["code"] == "DATABASE_COMMIT_ERROR"
        assert kwargs["source"] == "add_message"


class TestUpdateMessage:
    def test_returns_none_when_message_does_not_exist(self, db_session):
        db_session.exec.return_value.one_or_none.return_value = None

        result = operations.update_message(
            10,
            99,
            "user",
            "Updated",
            []
        )

        assert result is None

        db_session.add.assert_not_called()
        db_session.commit.assert_not_called()
        db_session.refresh.assert_not_called()

    def test_updates_message_content(self, db_session):
        message = make_message(
            1,
            "user",
            "Original"
        )

        db_session.exec.return_value.one_or_none.return_value = message

        result = operations.update_message(
            10,
            1,
            "assistant",
            "Updated",
            []
        )

        assert message.content == "Updated"
        assert message.role == "assistant"

        db_session.add.assert_called_once_with(message)
        db_session.commit.assert_called_once()
        db_session.refresh.assert_called_once_with(message)

        assert result is message

    def test_appends_new_attachments(self, db_session):
        message = make_message(
            1,
            "user",
            "Hello"
        )

        document = SimpleNamespace(id=20, name="file.txt")

        db_session.exec.return_value.one_or_none.return_value = message

        with patch.object(
            operations,
            "get_document_by_name",
            return_value=document
        ) as get_document:

            result = operations.update_message(
                10,
                1,
                "user",
                "Hello",
                [{"name": "file.txt"}]
            )

        get_document.assert_called_once_with("file.txt")

        assert len(message.attachments) == 1
        assert message.attachments[0].message_id == 1
        assert message.attachments[0].document_id == 20

        assert result is message

        db_session.add.assert_called_once_with(message)
        db_session.commit.assert_called_once()

    def test_registers_commit_failure(self, db_session):
        message = make_message(
            1,
            "user",
            "Original"
        )

        db_session.exec.return_value.one_or_none.return_value = message
        db_session.commit.side_effect = RuntimeError("Commit failed")

        with patch.object(
            operations, "ErrorHandler"
        ) as handler:
            with pytest.raises(RuntimeError, match="Commit failed"):
                operations.update_message(
                    10,
                    1,
                    "assistant",
                    "Updated",
                    []
                )

        db_session.rollback.assert_called_once()
        handler.return_value.register.assert_called_once()

        kwargs = handler.return_value.register.call_args.kwargs

        assert kwargs["code"] == "DATABASE_COMMIT_ERROR"
        assert kwargs["source"] == "update_message"


class TestGetMessages:
    def test_returns_messages_with_attachment_metadata(self, db_session):
        document = SimpleNamespace(
            id=20,
            name="file.txt",
            size=100,
            uri="/tmp/file.txt"
        )

        attachment = SimpleNamespace(
            document=document
        )

        message = SimpleNamespace(
            id=1,
            role="user",
            content="Hello",
            timestamp=None,
            attachments=[attachment]
        )

        db_session.exec.return_value.all.return_value = [message]

        result = operations.get_messages(10)

        assert result == [{
            "id": 1,
            "role": "user",
            "content": "Hello",
            "timestamp": None,
            "attachments": [{
                "id": 20,
                "name": "file.txt",
                "size": 100,
                "uri": "/tmp/file.txt"
            }]
        }]

    def test_returns_messages_without_attachments(self, db_session):
        message = SimpleNamespace(
            id=1,
            role="assistant",
            content="Hello",
            timestamp=None,
            attachments=[]
        )

        db_session.exec.return_value.all.return_value = [message]

        result = operations.get_messages(10)

        assert result == [{
            "id": 1,
            "role": "assistant",
            "content": "Hello",
            "timestamp": None,
            "attachments": []
        }]

    def test_returns_empty_list_when_chat_has_no_messages(self, db_session):
        db_session.exec.return_value.all.return_value = []

        assert operations.get_messages(10) == []


class TestGetMessage:
    def test_returns_message_when_found(self, db_session):
        message = make_message(
            1,
            "user",
            "Hello"
        )

        db_session.exec.return_value.one_or_none.return_value = message

        result = operations.get_message(10, 1)

        assert result is message
        assert result.id == 1
        assert result.content == "Hello"

    def test_returns_none_when_not_found(self, db_session):
        db_session.exec.return_value.one_or_none.return_value = None

        result = operations.get_message(10, 99)

        assert result is None
