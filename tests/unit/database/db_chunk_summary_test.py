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


def test_save_summary_reuses_existing_summary(sqlite_engine):
    document = db.create_document("summary.txt", 10, "/tmp/summary.txt", "hash-summary")

    first = db.save_summary(document.id, "first summary")

    second = db.save_summary(document.id, "second summary")

    assert first.document_id == document.id
    assert second is not None
    assert second.document_id == document.id
    assert second.text == "first summary"
