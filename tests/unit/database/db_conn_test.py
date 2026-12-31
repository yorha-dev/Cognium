from unittest.mock import MagicMock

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


def test_validate_vector_dimension_ignores_sqlite():
    engine, connection = make_engine("sqlite", [])

    db_conn._validate_vector_dimension(engine)

    connection.execute.assert_not_called()
