from typing import Optional

from config import EMBEDDING_DIM
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, UniqueConstraint
from sqlmodel import Field, Relationship, SQLModel


class Chat(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    title: str | None
    timestamp: str | None

    messages: list["Message"] = Relationship(back_populates="chat", cascade_delete=True)


class Message(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    role: str
    content: str
    timestamp: str | None
    tool_trace: str | None = Field(default=None)

    attachments: list["Attachment"] = Relationship(back_populates="message", cascade_delete=True)

    chat_id: int = Field(foreign_key="chat.id", nullable=False, ondelete="CASCADE")
    chat: Chat = Relationship(back_populates="messages")


class Document(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    hash: str | None = Field(unique=True)

    name: str = Field(unique=True)
    size: int
    uri: str = Field(unique=True)
    timestamp: str | None

    chunks: list["Chunk"] = Relationship(back_populates="document", cascade_delete=True)
    summary: Optional["Summary"] = Relationship(back_populates="document", cascade_delete=True)

    attachments: list["Attachment"] = Relationship(
        back_populates="document",
        cascade_delete=True,
    )


class Attachment(SQLModel, table=True):
    message_id: int = Field(foreign_key="message.id", primary_key=True, ondelete="CASCADE")
    document_id: int = Field(foreign_key="document.id", primary_key=True, ondelete="CASCADE")

    message: Message = Relationship(back_populates="attachments")
    document: Document = Relationship(back_populates="attachments")


class Chunk(SQLModel, table=True):
    __table_args__ = (UniqueConstraint("document_id", "index", name="uq_chunk_document_index"),)

    id: int | None = Field(default=None, primary_key=True)
    page: int | None
    section: int | None
    model: str
    index: int
    text: str
    embedding: list[float] = Field(sa_column=Column(Vector(EMBEDDING_DIM)))

    document_id: int = Field(foreign_key="document.id", nullable=False, ondelete="CASCADE")
    document: Document = Relationship(back_populates="chunks")


class Summary(SQLModel, table=True):
    document_id: int = Field(foreign_key="document.id", primary_key=True, ondelete="CASCADE")

    text: str

    document: Document = Relationship(back_populates="summary")


class Memory(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)

    created_at: str | None
    modified_at: str | None
    used_model: str
    owner: str = Field(default="default")

    content: str
    embedding: list[float] = Field(sa_column=Column(Vector(EMBEDDING_DIM)))
