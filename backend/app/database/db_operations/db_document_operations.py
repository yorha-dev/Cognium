import datetime
import traceback

from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from sqlmodel import Session, select

from database.db_conn import get_engine
from database.db_schema import Attachment, Document


def create_document(
    name: str,
    size: int,
    uri: str,
    doc_hash: str | None = None
) -> Document | None:
    doc = Document(
        id=None,
        hash=doc_hash,
        name=name,
        size=size,
        uri=uri,
        timestamp=datetime.datetime.now(datetime.UTC)
    )

    with Session(get_engine()) as session:
        session.add(doc)

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description=f"Failed to save document {name}",
                source="create_document",
                traceback=traceback.format_exception(e)
            )

            raise

        session.refresh(doc)

        return doc if doc.id else None


def update_document(file_name: str, new_data: str) -> Document | None:
    with Session(get_engine()) as session:
        result = session.exec(select(Document).where(
            Document.name == file_name
        )).one_or_none()

        if result is None:
            return None

        result.uri = new_data

        session.add(result)

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to update document",
                source="update_document",
                traceback=traceback.format_exception(e)
            )

            raise

        session.refresh(result)

        return result


def delete_document(data) -> bool:
    doc = None
    with Session(get_engine()) as session:
        if data.get('id', None):
            doc = session.exec(select(Document).where(
                Document.id == data['id']
            )).one_or_none()
        elif data.get('hash', None):
            doc = session.exec(select(Document).where(
                Document.hash == data['hash']
            )).one_or_none()
        elif data.get('name', None):
            doc = session.exec(select(Document).where(
                Document.name == data['name']
            )).one_or_none()

        if doc is None:
            return False

        deleted_id = doc.id
        session.delete(doc)

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description=f"Failed to delete document {data}",
                source="delete_document",
                traceback=traceback.format_exception(e)
            )

            raise

        return session.get(Document, deleted_id) is None


def get_documents() -> list[Document]:
    with Session(get_engine()) as session:
        documents = session.exec(select(Document)).all()

        return documents


def get_document_by_name(name: str) -> Document | None:
    with Session(get_engine()) as session:
        result = session.exec(select(Document).where(
            Document.name == name
        )).one_or_none()

        return result if result else None


def get_document_by_hash(doc_hash: str) -> Document | None:
    with Session(get_engine()) as session:
        result = session.exec(select(Document).where(
            Document.hash == doc_hash
        )).one_or_none()

        return result if result else None


def get_documents_by_msg_id(msg_id: int) -> list[Document]:
    with Session(get_engine()) as session:
        atts = session.exec(select(Attachment).where(
            Attachment.message_id == msg_id
        )).all()

        return [att.document for att in atts]
