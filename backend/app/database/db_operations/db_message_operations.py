import datetime
import traceback
from typing import cast

from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from sqlalchemy.orm import QueryableAttribute, selectinload
from sqlmodel import Session, delete, select

from database.db_conn import get_engine
from database.db_schema import Attachment, Chat, Message

from .db_document_operations import get_document_by_name


def add_message(chat_id: int, role: str, content: str, attachments: list[dict]) -> Message | None:
    msg = Message(
        id=None,
        role=role,
        content=content,
        timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        chat_id=chat_id,
    )

    msg.attachments = []

    with Session(get_engine()) as session:
        result = session.exec(select(Chat).where(Chat.id == chat_id))
        chat = result.one_or_none()

        if chat is None:
            return None

        if attachments:
            seen = set()

            for att in attachments:
                name = att.get("name") if isinstance(att, dict) else None

                if not name or name in seen:
                    continue

                seen.add(name)
                doc = get_document_by_name(name)

                if doc is None or doc.id is None:
                    continue

                msg.attachments.append(
                    Attachment(
                        message_id=None,  # type: ignore[arg-type]
                        document_id=doc.id,
                    )
                )

        msg.chat = chat

        session.add(msg)

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to save message",
                source="add_message",
                traceback=traceback.format_exception(e),
            )

            raise

        session.refresh(msg)

        return msg if msg.id else None


def update_message(
    chat_id: int, msg_id: int, role: str, content: str, attachments: list[dict]
) -> Message | None:
    with Session(get_engine()) as session:
        msg: Message | None = session.exec(
            select(Message).where(Message.chat_id == chat_id, Message.id == msg_id)
        ).one_or_none()

        if msg is None:
            return None

        msg.role = role
        msg.content = content

        msg.timestamp = datetime.datetime.now(datetime.UTC).isoformat()

        if attachments is not None:
            session.exec(
                delete(Attachment).where(
                    Attachment.message_id == msg.id  # type: ignore[arg-type]
                )
            )
            session.flush()

            seen = set()

            for att in attachments:
                name = att.get("name") if isinstance(att, dict) else None

                if not name or name in seen:
                    continue

                seen.add(name)
                doc = get_document_by_name(name)

                if doc is None or doc.id is None or msg.id is None:
                    continue

                msg.attachments.append(Attachment(message_id=msg.id, document_id=doc.id))

        session.add(msg)

        try:
            session.commit()
        except Exception as e:
            session.rollback()

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="DATABASE_COMMIT_ERROR",
                detail=str(e),
                description="Failed to update message",
                source="update_message",
                traceback=traceback.format_exception(e),
            )

            raise

        session.refresh(msg)

        return msg


def get_messages(chat_id: int) -> list[dict]:
    with Session(get_engine()) as session:
        msg_obj_list = session.exec(
            select(Message)
            .where(Message.chat_id == chat_id)
            .order_by(Message.id)  # type: ignore[arg-type]
            .options(
                selectinload(cast(QueryableAttribute, Message.attachments)).selectinload(
                    cast(QueryableAttribute, Attachment.document)
                )
            )
        ).all()

        return [
            {
                "id": msg.id,
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp,
                "attachments": [
                    {
                        "id": att.document.id,
                        "name": att.document.name,
                        "size": att.document.size,
                        "uri": att.document.uri,
                    }
                    for att in msg.attachments
                ],
            }
            for msg in msg_obj_list
        ]


def get_message(chat_id: int, msg_id: int):
    with Session(get_engine()) as session:
        msg: Message | None = session.exec(
            select(Message)
            .where(Message.chat_id == chat_id, Message.id == msg_id)
            .options(
                selectinload(cast(QueryableAttribute, Message.attachments)).selectinload(
                    cast(QueryableAttribute, Attachment.document)
                )
            )
        ).one_or_none()

        return msg if msg else None
