import datetime
import traceback
from typing import cast

from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from sqlalchemy.orm import QueryableAttribute, selectinload
from sqlmodel import select

from database.db_conn import session_scope
from database.db_schema import Attachment, Chat, Document, Message


def add_message(chat_id: int, role: str, content: str, attachments: list[dict]) -> Message | None:
    msg = Message(
        id=None,
        role=role,
        content=content,
        timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        tool_trace=None,
        chat_id=chat_id,
    )

    msg.attachments = []

    with session_scope() as session:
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
                doc = session.exec(select(Document).where(Document.name == name)).one_or_none()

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
    chat_id: int,
    msg_id: int,
    role: str,
    content: str,
    attachments: list[dict],
    tool_trace: str | None = None,
) -> Message | None:
    with session_scope() as session:
        msg: Message | None = session.exec(
            select(Message).where(Message.chat_id == chat_id, Message.id == msg_id)
        ).one_or_none()

        if msg is None:
            return None

        msg.role = role
        msg.content = content

        if tool_trace is not None:
            msg.tool_trace = tool_trace

        msg.timestamp = datetime.datetime.now(datetime.UTC).isoformat()

        if attachments is not None:
            message_id = msg.id

            if message_id is None:
                return None

            existing_attachments = {
                attachment.document_id: attachment
                for attachment in msg.attachments
                if attachment.document_id is not None
            }

            desired_attachments: list[Document] = []
            seen: set[str] = set()

            for att in attachments:
                name = att.get("name") if isinstance(att, dict) else None

                if not name or name in seen:
                    continue

                seen.add(name)

                doc = session.exec(select(Document).where(Document.name == name)).one_or_none()

                if doc is None or doc.id is None:
                    continue

                desired_attachments.append(doc)

            desired_ids = {doc.id for doc in desired_attachments if doc.id is not None}

            for document_id, attachment in existing_attachments.items():
                if document_id not in desired_ids:
                    msg.attachments.remove(attachment)
                    session.delete(attachment)

            session.flush()

            for doc in desired_attachments:
                if doc.id is not None and doc.id not in existing_attachments:
                    msg.attachments.append(
                        Attachment(
                            message_id=message_id,
                            document_id=doc.id,
                        )
                    )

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
    with session_scope() as session:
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
                "tool_trace": getattr(msg, "tool_trace", None),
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
    with session_scope() as session:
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
