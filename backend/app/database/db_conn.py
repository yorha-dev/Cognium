from urllib.parse import quote_plus
from uuid import uuid4

from config import CONSTRAINT, DbConfig
from sqlalchemy import text
from sqlmodel import SQLModel, create_engine

_engine = None


def get_engine():
    global _engine

    if _engine is None:
        _engine = init_db()

    return _engine


def init_db():
    echo = bool(DbConfig.DB_ECHO and DbConfig.DB_ECHO.strip().lower() in CONSTRAINT)
    persistent = DbConfig.DB_PERSISTENT.strip().lower() in CONSTRAINT

    if persistent:
        url = (
            f"postgresql+psycopg://"
            f"{quote_plus(DbConfig.DB_USER)}:"
            f"{quote_plus(DbConfig.DB_PASSWORD)}"
            f"@{DbConfig.DB_HOST}:{DbConfig.DB_PORT}"
            f"/{DbConfig.DB_NAME}"
        )
        eng = create_engine(url, echo=echo)

        # pgvector types require the extension to exist before create_all.
        with eng.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    else:
        # Use a named shared-cache in-memory database. Unlike StaticPool,
        # the engine can keep multiple pooled connections without sharing a
        # single DBAPI connection across threads.
        database_name = f"cognium-{uuid4().hex}"
        eng = create_engine(
            (f"sqlite:///file:{database_name}?mode=memory&cache=shared&uri=true"),
            connect_args={
                "check_same_thread": False,
                "timeout": 30,
            },
            echo=echo,
        )

    SQLModel.metadata.create_all(eng)

    return eng
