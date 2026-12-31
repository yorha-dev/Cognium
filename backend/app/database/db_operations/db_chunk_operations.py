import traceback

import numpy as np
from config import CONSTRAINT, DbConfig
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from sqlmodel import delete, select

from database.db_conn import session_scope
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

    with session_scope() as session:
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


def save_chunks(document_id: int, chunks: list[dict]) -> list[dict]:
    """Save many chunks for a document in a single transaction."""
    with session_scope() as session:
        document = session.exec(select(Document).where(Document.id == document_id)).one_or_none()

        if document is None:
            raise ValueError(f"Document {document_id} not found")

        chunk_objects = [
            Chunk(
                id=None,
                document_id=document_id,
                page=chunk.get("page"),
                section=chunk.get("section"),
                model=chunk["model"],
                index=chunk["index"],
                text=chunk["text"],
                embedding=chunk["embedding"],
            )
            for chunk in chunks
        ]

        session.add_all(chunk_objects)

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to save chunks.",
                source="save_chunks",
                traceback=traceback.format_exception(e),
            )

            raise

        return [
            {
                "id": chunk.id,
                "page": chunk.page,
                "section": chunk.section,
                "model": chunk.model,
                "index": chunk.index,
                "text": chunk.text,
            }
            for chunk in chunk_objects
        ]


def get_chunk_models(document_id: int) -> set[str]:
    """Return the embedding models used by a document's chunks."""
    with session_scope() as session:
        rows = session.exec(
            select(Chunk.model).where(Chunk.document_id == document_id).distinct()
        ).all()

        return {model for model in rows if model}


def delete_chunks(document_id: int) -> None:
    with session_scope() as session:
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
    with session_scope() as session:
        result = session.exec(
            select(Chunk).where(Chunk.document_id == document_id, Chunk.index == index)
        ).one_or_none()

        return result.model_dump() if result else None


def get_chunks(document_id: int) -> list[dict]:
    with session_scope() as session:
        chunks = session.exec(select(Chunk).where(Chunk.document_id == document_id)).all()

        return [chunk.model_dump() for chunk in chunks]


def _chunk_to_dict(chunk: Chunk) -> dict:
    return {
        "id": chunk.id,
        "page": chunk.page,
        "section": chunk.section,
        "model": chunk.model,
        "index": chunk.index,
        "text": chunk.text,
    }


def chunk_similarity_search(document_id: int, query: list[float], top_k: int) -> list[dict]:
    with session_scope() as session:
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

            return [_chunk_to_dict(chunk) for chunk in chunks]

        all_chunks = session.exec(select(Chunk).where(Chunk.document_id == document_id)).all()

        if not all_chunks:
            return []

        query_vector = np.asarray(query, dtype=np.float32)
        query_norm = np.linalg.norm(query_vector)

        if query_norm == 0:
            return []

        normalized_query = query_vector / query_norm
        vectors: list[np.ndarray] = []
        valid_chunks: list[Chunk] = []

        for chunk in all_chunks:
            vector = np.asarray(chunk.embedding, dtype=np.float32)
            norm = np.linalg.norm(vector)

            if norm == 0:
                continue

            vectors.append(vector / norm)
            valid_chunks.append(chunk)

        if not vectors:
            return []

        matrix = np.vstack(vectors)
        similarities = matrix @ normalized_query

        if top_k >= len(valid_chunks):
            order = np.argsort(similarities)[::-1]
        else:
            partitioned = np.argpartition(similarities, -top_k)[-top_k:]
            order = partitioned[np.argsort(similarities[partitioned])[::-1]]

        return [_chunk_to_dict(valid_chunks[index]) for index in order]
