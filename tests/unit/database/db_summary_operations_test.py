
from unittest.mock import MagicMock, patch

import pytest

import backend.app.database.db_operations.db_summary_operations as operations
from backend.app.database.db_operations.db_summary_operations import Summary


@pytest.fixture
def session():
    return MagicMock()


@pytest.fixture
def db_session(session):
    with patch.object(
        operations, "get_engine", return_value=MagicMock()
    ), patch.object(
        operations, "Session"
    ) as session_cls:
        session_cls.return_value.__enter__.return_value = session
        session_cls.return_value.__exit__.return_value = False

        yield session


class TestSaveSummary:
    def test_saves_summary(self, db_session):
        result = operations.save_summary(
            1,
            "Summary text"
        )

        db_session.add.assert_called_once()

        summary = db_session.add.call_args.args[0]

        assert isinstance(summary, Summary)
        assert summary.document_id == 1
        assert summary.text == "Summary text"

        db_session.commit.assert_called_once()
        db_session.refresh.assert_called_once_with(summary)

        assert result is summary

    def test_returns_summary_instance(self, db_session):
        result = operations.save_summary(
            1,
            "Summary text"
        )

        assert isinstance(result, Summary)

    def test_registers_and_propagates_commit_failure(self, db_session):
        db_session.commit.side_effect = RuntimeError("Commit failed")

        with patch.object(
            operations, "ErrorHandler"
        ) as handler:
            with pytest.raises(
                RuntimeError,
                match="Commit failed"
            ):
                operations.save_summary(
                    1,
                    "Summary text"
                )

        db_session.rollback.assert_called_once()
        handler.return_value.register.assert_called_once()

        kwargs = handler.return_value.register.call_args.kwargs

        assert kwargs["code"] == "DATABASE_COMMIT_ERROR"
        assert kwargs["source"] == "save_summary"
        assert kwargs["detail"] == "Commit failed"


class TestGetSummary:
    def test_gets_summary_by_document_id(self, db_session):
        summary = Summary(
            document_id=1,
            text="Summary"
        )

        db_session.exec.return_value.one_or_none.return_value = summary

        result = operations.get_summary({
            "document_id": 1
        })

        assert result is summary
        assert result.document_id == 1
        assert result.text == "Summary"

    def test_gets_summary_by_document_hash(self, db_session):
        summary = Summary(
            document_id=1,
            text="Summary"
        )

        document = MagicMock()
        document.summary = summary

        db_session.exec.return_value.one_or_none.return_value = document

        result = operations.get_summary({
            "document_hash": "hash-1"
        })

        assert result is summary

    def test_gets_summary_by_document_name(self, db_session):
        summary = Summary(
            document_id=1,
            text="Summary"
        )

        document = MagicMock()
        document.summary = summary

        db_session.exec.return_value.one_or_none.return_value = document

        result = operations.get_summary({
            "document_name": "file.txt"
        })

        assert result is summary

    def test_returns_none_when_document_id_does_not_exist(
        self, db_session
    ):
        db_session.exec.return_value.one_or_none.return_value = None

        result = operations.get_summary({
            "document_id": 99
        })

        assert result is None

    def test_returns_none_when_document_hash_does_not_exist(
        self, db_session
    ):
        db_session.exec.return_value.one_or_none.return_value = None

        result = operations.get_summary({
            "document_hash": "missing"
        })

        assert result is None

    def test_returns_none_when_document_name_does_not_exist(
        self, db_session
    ):
        db_session.exec.return_value.one_or_none.return_value = None

        result = operations.get_summary({
            "document_name": "missing.txt"
        })

        assert result is None

    def test_returns_none_when_document_has_no_summary(
        self, db_session
    ):
        document = MagicMock()
        document.summary = None

        db_session.exec.return_value.one_or_none.return_value = document

        result = operations.get_summary({
            "document_name": "file.txt"
        })

        assert result is None

    def test_returns_none_when_no_lookup_key_is_provided(
        self, db_session
    ):
        result = operations.get_summary({})

        assert result is None
        db_session.exec.assert_not_called()

    def test_prioritizes_document_id_over_document_hash(
        self, db_session
    ):
        summary = Summary(
            document_id=1,
            text="Summary"
        )

        db_session.exec.return_value.one_or_none.return_value = summary

        result = operations.get_summary({
            "document_id": 1,
            "document_hash": "hash-1",
            "document_name": "file.txt"
        })

        assert result is summary
        db_session.exec.assert_called_once()
