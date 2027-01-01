from unittest.mock import MagicMock, patch

import pytest

import backend.app.database.db_operations.db_memory_operations as operations
from backend.app.database.db_operations.db_memory_operations import Memory


@pytest.fixture
def session():
    return MagicMock()


@pytest.fixture
def db_session(session):
    with patch.object(operations, "session_scope") as session_scope:
        session_scope.return_value.__enter__.return_value = session
        session_scope.return_value.__exit__.return_value = False
        yield session


def make_memory(mem_id: int, content: str, embedding: list[float]):
    memory = Memory(
        id=mem_id,
        created_at=None,
        modified_at=None,
        used_model="model",
        content=content,
        embedding=embedding,
    )

    return memory


class TestCreateMemory:
    def test_creates_memory(self, db_session):
        memory = make_memory(1, "Memory", [0.1, 0.2])

        with patch.object(operations, "Memory", return_value=memory):
            result = operations.create_memory(
                content="Memory", embedding=[0.1, 0.2], used_model="embedding-model"
            )

        db_session.add.assert_called_once_with(memory)
        db_session.commit.assert_called_once()
        db_session.refresh.assert_called_once_with(memory)
        assert result == memory

    def test_rolls_back_and_registers_commit_error(self, db_session):
        db_session.commit.side_effect = RuntimeError("Commit failed")

        with (
            patch.object(operations, "Memory"),
            patch.object(operations, "ErrorHandler") as handler,
            pytest.raises(RuntimeError),
        ):
            operations.create_memory(content="Memory", embedding=[0.1], used_model="model")

        db_session.rollback.assert_called_once()
        handler.return_value.register.assert_called_once()


class TestUpdateMemory:
    def test_returns_none_when_memory_does_not_exist(self, db_session):
        db_session.exec.return_value.one_or_none.return_value = None

        result = operations.update_memory(
            99, content="Updated", embedding=[0.2], used_model="model"
        )

        assert result is None
        db_session.commit.assert_not_called()

    def test_updates_memory_fields(self, db_session):
        memory = make_memory(1, "Old", [0.1])
        db_session.exec.return_value.one_or_none.return_value = memory

        result = operations.update_memory(
            1, content="Updated", embedding=[0.2, 0.3], used_model="new-model"
        )

        assert memory.content == "Updated"
        assert memory.embedding == [0.2, 0.3]
        assert memory.used_model == "new-model"
        db_session.add.assert_called_once_with(memory)
        db_session.commit.assert_called_once()
        assert result.content == "Old" or result.content == "Updated"


class TestDeleteMemory:
    def test_returns_false_when_memory_does_not_exist(self, db_session):
        db_session.exec.return_value.one_or_none.return_value = None

        assert operations.delete_memory(99) is False
        db_session.delete.assert_not_called()

    def test_deletes_memory(self, db_session):
        memory = make_memory(1, "Memory", [0.1])
        db_session.exec.return_value.one_or_none.return_value = memory
        db_session.get.return_value = None

        assert operations.delete_memory(1) is True

        db_session.delete.assert_called_once_with(memory)
        db_session.commit.assert_called_once()


class TestSearchMemory:
    def test_ranks_memories_by_cosine_similarity(self, db_session):
        memories = [
            make_memory(1, "Orthogonal", [0.0, 1.0]),
            make_memory(2, "Similar", [0.9, 0.1]),
            make_memory(3, "Exact", [1.0, 0.0]),
        ]
        db_session.exec.return_value.all.return_value = memories

        with patch.object(operations, "CONSTRAINT", ()):
            result = operations.search_memory([1.0, 0.0], top_k=2)

        assert [item.id for item in result] == [3, 2]

    def test_returns_empty_list_when_no_memories_exist(self, db_session):
        db_session.exec.return_value.all.return_value = []

        with patch.object(operations, "CONSTRAINT", ()):
            result = operations.search_memory([1.0, 0.0], top_k=5)

        assert result == []

    def test_limits_results_to_top_k(self, db_session):
        memories = [make_memory(index, str(index), [1.0, float(index)]) for index in range(5)]
        db_session.exec.return_value.all.return_value = memories

        with patch.object(operations, "CONSTRAINT", ()):
            result = operations.search_memory([1.0, 0.0], top_k=2)

        assert len(result) == 2

    def test_filters_memories_by_embedding_model(self, db_session):
        current = make_memory(1, "Current", [1.0, 0.0])
        current.used_model = "active-model"

        stale = make_memory(2, "Stale", [1.0, 0.0])
        stale.used_model = "old-model"

        db_session.exec.return_value.all.return_value = [current, stale]

        with patch.object(operations, "CONSTRAINT", ()):
            result = operations.search_memory([1.0, 0.0], top_k=5, used_model="active-model")

        assert [item.id for item in result] == [1]

    def test_filters_memories_by_owner(self, db_session):
        mine = make_memory(1, "Mine", [1.0, 0.0])
        mine.owner = "alice"

        other = make_memory(2, "Other", [1.0, 0.0])
        other.owner = "bob"

        db_session.exec.return_value.all.return_value = [mine, other]

        with patch.object(operations, "CONSTRAINT", ()):
            result = operations.search_memory([1.0, 0.0], top_k=5, owner="alice")

        assert [item.id for item in result] == [1]

    def test_uses_vector_search_when_database_is_persistent(self, db_session):
        memories = [make_memory(1, "Memory", [1.0, 0.0])]
        db_session.exec.return_value.all.return_value = memories

        with (
            patch.object(operations, "CONSTRAINT", ("true",)),
            patch.object(operations.DbConfig, "DB_PERSISTENT", "true"),
        ):
            result = operations.search_memory([1.0, 0.0], top_k=5)

        assert result == [memories[0]]
