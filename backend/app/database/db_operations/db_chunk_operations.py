import traceback

import numpy as np
from config import CONSTRAINT, DbConfig
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from sqlmodel import Session, delete, select

from database.db_conn import get_engine
from database.db_schema import Chunk, Document


def save_chunk(
    document_id: int,
    page: int | None,
    section: int | None,
    model: str,
    index: int,
    text: str,
    embedding: list[float],
):
    chunk = Chunk(
        id=None,
        document_id=document_id,
        page=page,
        section=section,
        model=model,
        index=index,
        text=text,
        embedding=embedding,
    )

    with Session(get_engine()) as session:
        result = session.exec(select(Document).where(Document.id == document_id))

        chunk.document = result.one()

        session.add(chunk)

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to save chunk.",
                source="save_chunk",
                traceback=traceback.format_exception(e),
            )

            raise

        return chunk.model_dump()


def delete_chunks(document_id: int) -> None:
    with Session(get_engine()) as session:
        session.exec(
            delete(Chunk).where(
                Chunk.document_id == document_id  # type: ignore[arg-type]
            )
        )

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to delete chunks",
                source="delete_chunk",
                traceback=traceback.format_exception(e),
            )

            raise


def get_chunk(document_id: int, index: int):
    with Session(get_engine()) as session:
        result = session.exec(
            select(Chunk).where(Chunk.document_id == document_id, Chunk.index == index)
        ).one_or_none()

        return result.model_dump() if result else None


def get_chunks(document_id: int) -> list[dict]:
    with Session(get_engine()) as session:
        chunks = session.exec(select(Chunk).where(Chunk.document_id == document_id)).all()

        return [chunk.model_dump() for chunk in chunks]


def chunk_similarity_search(document_id: int, query: list[float], top_k: int) -> list[dict]:
    with Session(get_engine()) as session:
        persistent = DbConfig.DB_PERSISTENT.strip().lower() in CONSTRAINT

        if persistent:
            chunks = session.exec(
                select(Chunk)
                .where(Chunk.document_id == document_id)
                .order_by(
                    # Common use is Chunk.embedding.cosine_distance(...)
                    # Used an alternative to avoid error lint on IDE
                    Chunk.__table__.columns.embedding.cosine_distance(query)  # type: ignore[attr-defined]
                )
                .limit(top_k)
            ).all()

            return [chunk.model_dump() for chunk in chunks]
        else:
            all_chunks = session.exec(select(Chunk).where(Chunk.document_id == document_id)).all()

            scores: list[tuple[float, Chunk]] = []

            for chunk in all_chunks:
                a = np.asarray(chunk.embedding)
                b = np.asarray(query)

                norm = np.linalg.norm(a) * np.linalg.norm(b)

                if norm == 0:
                    continue

                similarity = float(np.dot(a, b) / norm)

                scores.append((similarity, chunk))

            scores.sort(key=lambda x: x[0], reverse=True)

            top_chunks = scores[:top_k]

            return [chunk.model_dump() for _, chunk in top_chunks]
