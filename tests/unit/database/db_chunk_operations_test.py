from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import backend.app.database.db_operations.db_chunk_operations as operations


@pytest.fixture
def session():
    return MagicMock()


@pytest.fixture
def db_session(session):
    with patch.object(operations, "session_scope") as session_scope:
        session_scope.return_value.__enter__.return_value = session
        session_scope.return_value.__exit__.return_value = False
        yield session


def make_chunk(index, embedding, text=None):
    chunk = MagicMock()
    chunk.index = index
    chunk.embedding = embedding
    chunk.model_dump.return_value = {
        "id": index,
        "index": index,
        "embedding": embedding,
        "text": text or f"chunk-{index}",
    }
    return chunk


class TestSaveChunk:
    def test_saves_chunk_and_returns_data(self, db_session):
        document = MagicMock()
        db_session.exec.return_value.one.return_value = document

        with patch.object(operations, "Chunk") as chunk_cls:
            chunk = chunk_cls.return_value
            chunk.model_dump.return_value = {"id": 1, "text": "content"}

            result = operations.save_chunk(
                document_id=10,
                page=0,
                section=0,
                model="embedding-model",
                index=1,
                text="content",
                embedding=[0.1, 0.2],
            )

        assert chunk.document is document
        db_session.add.assert_called_once_with(chunk)
        db_session.commit.assert_called_once()
        assert result == {"id": 1, "text": "content"}

    def test_registers_commit_failure(self, db_session):
        db_session.commit.side_effect = RuntimeError("Commit failed")
        db_session.exec.return_value.one.return_value = MagicMock()

        with (
            patch.object(operations, "Chunk"),
            patch.object(operations, "ErrorHandler") as handler,
            pytest.raises(RuntimeError),
        ):
            operations.save_chunk(
                document_id=10,
                page=0,
                section=0,
                model="model",
                index=0,
                text="content",
                embedding=[0.1],
            )

        db_session.rollback.assert_called_once()
        handler.return_value.register.assert_called_once()


class TestDeleteChunks:
    def test_deletes_chunks_for_document(self, db_session):
        operations.delete_chunks(10)

        db_session.exec.assert_called_once()
        db_session.commit.assert_called_once()


class TestGetChunk:
    def test_returns_chunk_when_found(self, db_session):
        chunk = make_chunk(2, [0.1, 0.2])
        db_session.exec.return_value.one_or_none.return_value = chunk

        assert operations.get_chunk(10, 2) == chunk.model_dump()

    def test_returns_none_when_not_found(self, db_session):
        db_session.exec.return_value.one_or_none.return_value = None

        assert operations.get_chunk(10, 2) is None


class TestGetChunks:
    def test_returns_all_document_chunks(self, db_session):
        chunks = [make_chunk(0, [0.1, 0.2]), make_chunk(1, [0.3, 0.4])]
        db_session.exec.return_value.all.return_value = chunks

        result = operations.get_chunks(10)

        assert result == [chunk.model_dump() for chunk in chunks]

    def test_returns_empty_list_when_document_has_no_chunks(self, db_session):
        db_session.exec.return_value.all.return_value = []

        assert operations.get_chunks(10) == []


class TestChunkSimilaritySearch:
    def test_ranks_chunks_by_cosine_similarity(self, db_session):
        chunks = [make_chunk(0, [1.0, 0.0]), make_chunk(1, [0.0, 1.0]), make_chunk(2, [0.8, 0.2])]
        db_session.exec.return_value.all.return_value = chunks

        with (
            patch.object(operations, "CONSTRAINT", ()),
            patch.object(operations.DbConfig, "DB_PERSISTENT", "true"),
        ):
            result = operations.chunk_similarity_search(10, np.array([1.0, 0.0]), top_k=2)

        assert [item["index"] for item in result] == [0, 2]

    def test_limits_number_of_results(self, db_session):
        chunks = [make_chunk(0, [1.0, 0.0]), make_chunk(1, [0.0, 1.0]), make_chunk(2, [0.8, 0.2])]
        db_session.exec.return_value.all.return_value = chunks

        with patch.object(operations, "CONSTRAINT", ()):
            result = operations.chunk_similarity_search(10, [1.0, 0.0], top_k=1)

        assert len(result) == 1

    def test_uses_database_vector_search_when_persistent(self, db_session):
        chunks = [make_chunk(0, [1.0, 0.0])]
        db_session.exec.return_value.all.return_value = chunks

        with (
            patch.object(operations, "CONSTRAINT", ("true",)),
            patch.object(operations.DbConfig, "DB_PERSISTENT", "true"),
        ):
            result = operations.chunk_similarity_search(10, [1.0, 0.0], top_k=5)

        chunk = chunks[0]

        assert result == [
            {
                "id": chunk.id,
                "page": chunk.page,
                "section": chunk.section,
                "model": chunk.model,
                "index": chunk.index,
                "text": chunk.text,
            }
        ]
        assert "embedding" not in result[0]
