import datetime
import traceback

import numpy as np
from config import CONSTRAINT, DbConfig
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from sqlmodel import Session, select

from database.db_conn import get_engine
from database.db_schema import Memory


def create_memory(used_model: str, content: str, embedding: list[float]) -> Memory | None:
    mem = Memory(
        created_at=datetime.datetime.now(datetime.UTC).isoformat(),
        modified_at=datetime.datetime.now(datetime.UTC).isoformat(),
        used_model=used_model,
        content=content,
        embedding=embedding,
    )

    with Session(get_engine()) as session:
        session.add(mem)

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to save memory.",
                source="create_memory",
                traceback=traceback.format_exception(e),
            )

            raise

        session.refresh(mem)

        return mem if mem.id else None


def update_memory(
    mem_id: int, content: str, embedding: list[float], used_model: str
) -> Memory | None:
    with Session(get_engine()) as session:
        mem: Memory | None = session.exec(select(Memory).where(Memory.id == mem_id)).one_or_none()

        if mem is None:
            return None

        mem.content = content
        mem.embedding = embedding
        mem.used_model = used_model
        mem.modified_at = datetime.datetime.now(datetime.UTC).isoformat()

        session.add(mem)

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to update memory.",
                source="update_memory",
                traceback=traceback.format_exception(e),
            )

            raise

        session.refresh(mem)

        return mem


def delete_memory(mem_id: int) -> bool:
    with Session(get_engine()) as session:
        mem = session.exec(select(Memory).where(Memory.id == mem_id)).one_or_none()

        if mem is None:
            return False

        session.delete(mem)

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to delete memory",
                source="delete_memory",
                traceback=traceback.format_exception(e),
            )

            raise

        return bool(session.get(Memory, mem.id) is None)


def search_memory(query: list[float], top_k: int) -> list[Memory]:
    with Session(get_engine()) as session:
        persistent = DbConfig.DB_PERSISTENT.strip().lower() in CONSTRAINT

        if persistent:
            top_memories = session.exec(
                select(Memory)
                .order_by(
                    # Common use is Memory.embedding.cosine_distance(...)
                    # Used an alternative to avoid error lint on IDE
                    Memory.__table__.columns.embedding.cosine_distance(query)  # type: ignore[attr-defined]
                )
                .limit(top_k)
            ).all()

            return list(top_memories)

        all_memories = session.exec(select(Memory)).all()

        scores: list[tuple[float, Memory]] = []

        for memory in all_memories:
            a = np.asarray(memory.embedding)
            b = np.asarray(query)

            norm = np.linalg.norm(a) * np.linalg.norm(b)

            if norm == 0:
                continue

            similarity = float(np.dot(a, b) / norm)

            scores.append((similarity, memory))

        scores.sort(key=lambda x: x[0], reverse=True)

        ranked_memories = scores[:top_k]

        return [memory for _, memory in ranked_memories]
