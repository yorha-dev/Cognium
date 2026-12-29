from unittest.mock import MagicMock, patch

import pytest

from backend.app.database.db_operations import db_chat_operations as operations
from backend.app.database.db_operations.db_chat_operations import Chat


@pytest.fixture
def session():
    return MagicMock()


@pytest.fixture
def session_context(session):
    with (
        patch.object(operations, "get_engine", return_value=MagicMock()),
        patch.object(operations, "Session") as session_cls,
    ):
        session_cls.return_value.__enter__.return_value = session
        session_cls.return_value.__exit__.return_value = False
        yield session


class TestAddChat:
    def test_creates_and_returns_chat(self, session_context, session):
        chat = Chat(id=1, title="Test")

        session.add.side_effect = lambda obj: setattr(session, "_added", obj)
        session._added = chat
        session.refresh.side_effect = lambda obj: None

        with patch.object(operations, "Chat", return_value=chat):
            result = operations.add_chat("Test")

        session.add.assert_called_once_with(chat)
        session.commit.assert_called_once()
        session.refresh.assert_called_once_with(chat)
        assert result.model_dump() == {"id": 1, "title": "Test"}

    def test_rolls_back_and_registers_commit_error(self, session_context):
        session_context.commit.side_effect = RuntimeError("Database failure")

        with (
            patch.object(operations, "Chat"),
            patch.object(operations, "ErrorHandler") as handler,
            pytest.raises(RuntimeError),
        ):
            operations.add_chat("Test")

        session_context.rollback.assert_called_once()
        handler.return_value.register.assert_called_once()


class TestUpdateChat:
    def test_returns_none_when_chat_does_not_exist(self, session_context):
        session_context.exec.return_value.one_or_none.return_value = None

        assert operations.update_chat(99, "New title") is None

        session_context.commit.assert_not_called()

    def test_updates_chat_title(self, session_context):
        chat = Chat(id=1, title="Updated")
        session_context.exec.return_value.one_or_none.return_value = chat

        result = operations.update_chat(1, "Updated")

        assert chat.title == "Updated"
        session_context.add.assert_called_once_with(chat)
        session_context.commit.assert_called_once()
        assert result.model_dump() == {"id": 1, "title": "Updated"}


class TestDeleteChat:
    def test_deletes_existing_chat(self, session_context):
        chat = MagicMock()
        session_context.exec.return_value.one_or_none.return_value = chat
        session_context.get.return_value = None

        result = operations.delete_chat(1)

        session_context.delete.assert_called_once_with(chat)
        session_context.commit.assert_called_once()
        assert result is True

    def test_returns_false_when_chat_remains(self, session_context):
        session_context.exec.return_value.one_or_none.return_value = MagicMock()
        session_context.get.return_value = MagicMock()

        assert operations.delete_chat(1) is False


class TestGetChats:
    def test_returns_all_chats_as_dicts(self, session_context):
        chats = [Chat(id=1), Chat(id=2)]

        session_context.exec.return_value.all.return_value = chats

        expected = (1, 2)

        for i, chat in enumerate(operations.get_chats()):
            assert chat.id == expected[i]

    def test_returns_empty_list_when_no_chats_exist(self, session_context):
        session_context.exec.return_value.all.return_value = []

        assert operations.get_chats() == []


class TestGetChat:
    def test_returns_chat_when_found(self, session_context):
        chat = Chat(id=1, title="Test")
        session_context.exec.return_value.first.return_value = chat

        result = operations.get_chat(1)
        assert result.id == 1
        assert result.title == "Test"

    def test_returns_none_when_not_found(self, session_context):
        session_context.exec.return_value.first.return_value = None

        assert operations.get_chat(99) is None
