import traceback

from sqlalchemy.orm import selectinload
from sqlmodel import Session, select

from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from database.db_conn import get_engine
from database.db_schema import Attachment, Chat, Message

from .db_document_operations import get_document_by_name


def add_message(chat_id: int, role: str, content: str, attachments: list[dict]) -> Message | None:
    msg = Message(
        id=None,
        role=role,
        content=content,
        timestamp=None,
        chat_id=chat_id
    )

    msg.attachments = []

    if attachments:
        for att in attachments:
            doc = get_document_by_name(att['name'])

            if doc is None:
                continue

            msg.attachments.append(
                Attachment(
                    message_id=None,
                    document_id=doc.id
                )
            )

    with Session(get_engine()) as session:
        result = session.exec(select(Chat).where(Chat.id == chat_id))

        msg.chat = result.one()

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
                traceback=traceback.format_exception(e)
            )

            raise

        session.refresh(msg)

        return msg if msg.id else None


def update_message(chat_id: int, msg_id: int, role: str, content: str, attachments: list[dict]) -> Message | None:
    with Session(get_engine()) as session:
        msg = session.exec(select(Message).where(
            Message.chat_id == chat_id, Message.id == msg_id
        )).one_or_none()

        if msg is None:
            return None

        msg.role = role
        msg.content = content

        # Modify timestamp
        # msg.timestamp = timestamp

        if attachments:
            for att in attachments:
                doc = get_document_by_name(att['name'])

                if doc is None:
                    continue

                msg.attachments.append(
                    Attachment(
                        message_id=msg.id,
                        document_id=doc.id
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
                traceback=traceback.format_exception(e)
            )

            raise

        session.refresh(msg)

        return msg


def get_messages(chat_id: int) -> list[dict]:
    with Session(get_engine()) as session:
        msg_obj_list = session.exec(
            select(Message).where(
                Message.chat_id == chat_id
            ).options(
                selectinload(Message.attachments)
                .selectinload(Attachment.document)
            )
        ).all()

        return [{
            'id': msg.id,
            'role': msg.role,
            'content': msg.content,
            'timestamp': msg.timestamp,
            'attachments': [
                {
                    'id': att.document.id,
                    'name': att.document.name,
                    'size': att.document.size,
                    'uri': att.document.uri
                } for att in msg.attachments
            ]
        } for msg in msg_obj_list]


def get_message(chat_id: int, msg_id: int):
    with Session(get_engine()) as session:
        msg = session.exec(
            select(Message).where(
                Message.chat_id == chat_id,
                Message.id == msg_id
            )
        ).one_or_none()

        return msg if msg else None
