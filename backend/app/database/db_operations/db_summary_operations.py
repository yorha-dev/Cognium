import traceback

from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from database.db_conn import session_scope
from database.db_schema import Document, Summary


def save_summary(document_id: int, text: str) -> Summary:
    summary = Summary(document_id=document_id, text=text)

    with session_scope() as session:
        session.add(summary)

        try:
            session.commit()
        except IntegrityError as e:
            session.rollback()

            existing = session.exec(
                select(Summary).where(Summary.document_id == document_id)
            ).one_or_none()

            if existing is not None:
                return existing

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to save summary",
                source="save_summary",
                traceback=traceback.format_exception(e),
            )

            raise
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to save summary",
                source="save_summary",
                traceback=traceback.format_exception(e),
            )

            raise

        session.refresh(summary)

        return summary


def get_summary(tag) -> Summary | None:
    summary = None
    with session_scope() as session:
        if tag.get("document_id") is not None:
            summary = session.exec(
                select(Summary).where(Summary.document_id == tag["document_id"])
            ).one_or_none()
        elif tag.get("document_hash") is not None:
            result = session.exec(
                select(Document).where(Document.hash == tag["document_hash"])
            ).one_or_none()

            summary = result.summary if result else None
        elif tag.get("document_name") is not None:
            result = session.exec(
                select(Document).where(Document.name == tag["document_name"])
            ).one_or_none()

            summary = result.summary if result else None

        return summary if summary else None
