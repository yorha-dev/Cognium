import config
import database as db
import database.db_conn as db_conn
import pytest
from sqlalchemy.exc import IntegrityError


@pytest.fixture
def sqlite_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PATH", (str(tmp_path), None))
    monkeypatch.setattr(config.DbConfig, "DB_PERSISTENT", "false")
    monkeypatch.setattr(config.DbConfig, "DB_ECHO", "false")
    monkeypatch.setattr(db_conn, "_engine", None)

    yield db.get_engine()

    monkeypatch.setattr(db_conn, "_engine", None)


def test_chunk_document_index_is_unique(sqlite_engine):
    document = db.create_document("chunked.txt", 10, "/tmp/chunked.txt", "hash-chunked")

    db.save_chunk(
        document_id=document.id,
        page=1,
        section=None,
        model="embedding-model",
        index=0,
        text="first",
        embedding=[0.1] * config.EMBEDDING_DIM,
    )

    with pytest.raises(IntegrityError):
        db.save_chunk(
            document_id=document.id,
            page=1,
            section=None,
            model="embedding-model",
            index=0,
            text="duplicate",
            embedding=[0.2] * config.EMBEDDING_DIM,
        )


def test_save_chunks_batch_and_get_models(sqlite_engine):
    document = db.create_document("batch.txt", 10, "/tmp/batch.txt", "hash-batch")

    saved = db.save_chunks(
        document.id,
        [
            {
                "page": 1,
                "section": None,
                "model": "embedding-model",
                "index": 0,
                "text": "first",
                "embedding": [0.1] * config.EMBEDDING_DIM,
            },
            {
                "page": 1,
                "section": None,
                "model": "embedding-model",
                "index": 1,
                "text": "second",
                "embedding": [0.2] * config.EMBEDDING_DIM,
            },
        ],
    )

    assert len(saved) == 2
    assert db.get_chunk_models(document.id) == {"embedding-model"}

    results = db.chunk_similarity_search(
        document.id,
        [0.1] * config.EMBEDDING_DIM,
        top_k=1,
    )

    assert len(results) == 1
    assert "embedding" not in results[0]


def test_save_chunks_batch_rolls_back_duplicate_index(sqlite_engine):
    document = db.create_document("rollback.txt", 10, "/tmp/rollback.txt", "hash-rollback")

    db.save_chunks(
        document.id,
        [
            {
                "page": 1,
                "section": None,
                "model": "embedding-model",
                "index": 0,
                "text": "first",
                "embedding": [0.1] * config.EMBEDDING_DIM,
            }
        ],
    )

    with pytest.raises(IntegrityError):
        db.save_chunks(
            document.id,
            [
                {
                    "page": 1,
                    "section": None,
                    "model": "embedding-model",
                    "index": 1,
                    "text": "ok",
                    "embedding": [0.2] * config.EMBEDDING_DIM,
                },
                {
                    "page": 1,
                    "section": None,
                    "model": "embedding-model",
                    "index": 0,
                    "text": "duplicate",
                    "embedding": [0.3] * config.EMBEDDING_DIM,
                },
            ],
        )

    assert len(db.get_chunks(document.id)) == 1


def test_save_summary_reuses_existing_summary(sqlite_engine):
    document = db.create_document("summary.txt", 10, "/tmp/summary.txt", "hash-summary")

    first = db.save_summary(document.id, "first summary")

    second = db.save_summary(document.id, "second summary")

    assert first.document_id == document.id
    assert second is not None
    assert second.document_id == document.id
    assert second.text == "first summary"
