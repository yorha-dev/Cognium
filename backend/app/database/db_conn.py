import contextlib
import threading
from collections.abc import Iterator
from urllib.parse import quote_plus
from uuid import uuid4

from config import CONSTRAINT, DbConfig
from sqlalchemy import event, text
from sqlalchemy.pool import QueuePool
from sqlmodel import Session, SQLModel, create_engine

_engine = None
_db_lock = threading.RLock()


def get_engine():
    global _engine

    if _engine is None:
        _engine = init_db()

    return _engine


def _set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()

    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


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
        # Use a named shared-cache in-memory database. Access is serialized by
        # session_scope() because SQLite shared-cache table locks are not
        # resolved by the connection busy timeout.
        database_name = f"cognium-{uuid4().hex}"
        eng = create_engine(
            f"sqlite:///file:{database_name}?mode=memory&cache=shared&uri=true",
            connect_args={
                "check_same_thread": False,
                "timeout": 30,
            },
            poolclass=QueuePool,
            pool_size=5,
            max_overflow=0,
            pool_timeout=30,
            echo=echo,
        )

        event.listen(eng, "connect", _set_sqlite_pragma)

    SQLModel.metadata.create_all(eng)

    return eng


@contextlib.contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional session.

    SQLite shared-cache connections can raise ``database table is locked``
    when multiple threads write concurrently. Serializing SQLite sessions
    keeps the in-memory mode reliable; PostgreSQL keeps normal concurrency.
    """
    engine = get_engine()

    if engine.dialect.name == "sqlite":
        with _db_lock, Session(engine) as session:
            yield session
    else:
        with Session(engine) as session:
            yield session
