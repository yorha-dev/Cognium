from unittest.mock import MagicMock, patch

import pytest

import backend.app.database.db_operations.db_document_operations as operations
from backend.app.database.db_operations.db_document_operations import Document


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


DOCUMENT_DATA = {
    "id": 1,
    "hash": "hash-1",
    "name": "document.txt",
    "size": 100,
    "uri": "/tmp/document.txt",
    "timestamp": None
}


class TestCreateDocument:
    def test_creates_document_and_returns_persisted_record(self, db_session):
        document = Document(
            id=1,
            name='test.txt',
            size=100,
            uri='/temp'
        )

        with patch.object(operations, "Document", return_value=document):
            result = operations.create_document(
                name=DOCUMENT_DATA['name'],
                size=DOCUMENT_DATA['size'],
                uri=DOCUMENT_DATA['uri']
            )

        db_session.add.assert_called_once_with(document)
        db_session.commit.assert_called_once()
        db_session.refresh.assert_called_once_with(document)
        assert result == document

    def test_returns_none_when_record_cannot_be_retrieved(self, db_session):
        document = Document(
            id=None,
            name='test.txt',
            size=100,
            uri='/temp'
        )

        with patch.object(operations, "Document", return_value=document):
            doc = operations.create_document(
                name=DOCUMENT_DATA['name'],
                size=DOCUMENT_DATA['size'],
                uri=DOCUMENT_DATA['uri']
            )

            assert doc is None


class TestUpdateDocument:
    def test_returns_none_when_document_does_not_exist(self, db_session):
        db_session.exec.return_value.one_or_none.return_value = None

        assert operations.update_document("missing.txt", "/new/path") is None
        db_session.commit.assert_not_called()

    def test_updates_document_uri(self, db_session):
        document = Document(
            name="document.txt",
            size=100,
            uri="/old"
        )

        db_session.exec.return_value.one_or_none.return_value = document

        result = operations.update_document("document.txt", "/new")

        assert document.uri == "/new"
        db_session.add.assert_called_once_with(document)
        db_session.commit.assert_called_once()
        assert result.uri == "/new"


class TestDeleteDocument:
    @pytest.mark.parametrize("identifier", [
        {"id": 1},
        {"hash": "hash-1"},
        {"name": "document.txt"}
    ])
    def test_supports_each_document_identifier(self, db_session, identifier):
        document = MagicMock()
        document.id = 1
        db_session.exec.return_value.one_or_none.return_value = document
        db_session.get.return_value = None

        result = operations.delete_document(identifier)

        assert result is False
        db_session.delete.assert_called_once_with(document)
        db_session.commit.assert_called_once()

    def test_returns_false_when_document_does_not_exist(self, db_session):
        db_session.exec.return_value.one_or_none.return_value = None

        assert operations.delete_document({"id": 99}) is False
        db_session.delete.assert_not_called()

    def test_returns_false_when_no_identifier_is_provided(self, db_session):
        assert operations.delete_document({}) is False
        db_session.delete.assert_not_called()


class TestGetDocuments:
    def test_returns_all_documents(self, db_session):
        doc1 = Document(
            id=1,
            hash=None,
            name="1",
            size=100,
            uri="/path",
            timestamp=None
        )
        doc2 = Document(
           id=2,
            hash=None,
            name="2",
            size=100,
            uri="/path",
            timestamp=None
        )

        documents = [doc1, doc2]
        db_session.exec.return_value.all.return_value = documents

        assert operations.get_documents() == [doc1, doc2]

    def test_returns_empty_list_when_no_documents_exist(self, db_session):
        db_session.exec.return_value.all.return_value = []

        assert operations.get_documents() == []


class TestGetDocumentByName:
    def test_returns_document_when_found(self, db_session):
        document = Document(
            name=DOCUMENT_DATA['name'],
            size=DOCUMENT_DATA['size'],
            uri=DOCUMENT_DATA['uri']
        )

        db_session.exec.return_value.one_or_none.return_value = document

        assert operations.get_document_by_name("document.txt") == document

    def test_returns_none_when_not_found(self, db_session):
        db_session.exec.return_value.one_or_none.return_value = None

        assert operations.get_document_by_name("missing.txt") is None


class TestGetDocumentByHash:
    def test_returns_document_when_found(self, db_session):
        document = Document(
            name=DOCUMENT_DATA['name'],
            size=DOCUMENT_DATA['size'],
            uri=DOCUMENT_DATA['uri']
        )

        db_session.exec.return_value.one_or_none.return_value = document

        assert operations.get_document_by_hash("hash-1") == document

    def test_returns_none_when_not_found(self, db_session):
        db_session.exec.return_value.one_or_none.return_value = None

        assert operations.get_document_by_hash("missing") is None


class TestGetDocumentsByMessageId:
    def test_returns_documents_attached_to_message(self, db_session):
        document = Document(
            name=DOCUMENT_DATA['name'],
            size=DOCUMENT_DATA['size'],
            uri=DOCUMENT_DATA['uri']
        )

        attachment = MagicMock()
        attachment.document = document
        db_session.exec.return_value.all.return_value = [attachment]

        assert operations.get_documents_by_msg_id(10) == [document]

    def test_returns_empty_list_when_no_attachments_exist(self, db_session):
        db_session.exec.return_value.all.return_value = []

        assert operations.get_documents_by_msg_id(10) == []
