from urllib.parse import quote_plus

from config import CONSTRAINT, DbConfig
from sqlalchemy import text
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

_engine = None

def get_engine():
    global _engine

    if _engine is None:
        _engine = init_db()

    return _engine

def init_db():
    echo = bool(
        DbConfig.DB_ECHO
        and DbConfig.DB_ECHO.strip().lower() in CONSTRAINT
    )
    persistent = (
        DbConfig.DB_PERSISTENT.strip().lower() in CONSTRAINT
    )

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
        eng = create_engine(
            "sqlite://",
            connect_args={
                'check_same_thread': False,
            },
            poolclass=StaticPool,
            echo=echo
        )

    SQLModel.metadata.create_all(eng)

    return eng
