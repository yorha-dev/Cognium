import contextlib
import logging
import os
import threading
from collections.abc import Iterator
from urllib.parse import quote_plus
from uuid import uuid4

from config import CONSTRAINT, EMBEDDING_DIM, DbConfig, get_data_path
from sqlalchemy import event, inspect, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.pool import QueuePool
from sqlmodel import Session, SQLModel, create_engine

logger = logging.getLogger(__name__)

_engine = None
_engine_lock = threading.Lock()
_db_lock = threading.RLock()
_sqlite_serialized = False


def get_engine():
    global _engine

    if _engine is not None:
        return _engine

    with _engine_lock:
        if _engine is None:
            _engine = init_db()

        return _engine


def _set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()

    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


def _set_sqlite_file_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()

    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


def _validate_vector_dimension(engine):
    if engine.dialect.name != "postgresql":
        return

    query = text(
        """
        SELECT a.atttypmod
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid
        WHERE c.relname IN ('chunk', 'memory')
          AND a.attname = 'embedding'
          AND a.attnum > 0
        """
    )

    with engine.connect() as connection:
        rows = connection.execute(query).all()

    for row in rows:
        typmod = row[0]

        if typmod is None or typmod == -1:
            continue

        if typmod != EMBEDDING_DIM:
            raise RuntimeError(
                f"Embedding dimension mismatch: database uses {typmod}, "
                f"but EMBEDDING_DIM is {EMBEDDING_DIM}. Recreate the database "
                "or migrate the embedding columns."
            )


def _ensure_memory_owner_column(engine):
    """Add the memory.owner column to databases created before it existed."""
    try:
        inspector = inspect(engine)

        if not inspector.has_table("memory"):
            return

        columns = {column["name"] for column in inspector.get_columns("memory")}

        if "owner" in columns:
            return

        with engine.begin() as connection:
            connection.execute(
                text("ALTER TABLE memory ADD COLUMN owner VARCHAR NOT NULL DEFAULT 'default'")
            )
    except DBAPIError as err:
        logger.warning("Failed to ensure memory.owner column: %s", err)


def _ensure_message_tool_trace_column(engine):
    """Add the message.tool_trace column to databases created before it existed."""
    try:
        inspector = inspect(engine)

        if not inspector.has_table("message"):
            return

        columns = {column["name"] for column in inspector.get_columns("message")}

        if "tool_trace" in columns:
            return

        with engine.begin() as connection:
            connection.execute(text('ALTER TABLE "message" ADD COLUMN tool_trace VARCHAR'))
    except DBAPIError as err:
        logger.warning("Failed to ensure message.tool_trace column: %s", err)


def _create_vector_indexes(engine):
    if engine.dialect.name != "postgresql":
        return

    statements = (
        "CREATE INDEX IF NOT EXISTS ix_chunk_document_id ON chunk (document_id)",
        "CREATE INDEX IF NOT EXISTS ix_chunk_embedding_hnsw "
        "ON chunk USING hnsw (embedding vector_cosine_ops)",
        "CREATE INDEX IF NOT EXISTS ix_memory_embedding_hnsw "
        "ON memory USING hnsw (embedding vector_cosine_ops)",
    )

    for statement in statements:
        try:
            with engine.begin() as connection:
                connection.execute(text(statement))
        except DBAPIError as err:
            logger.warning("Failed to create vector index: %s", err)


def init_db():
    global _sqlite_serialized

    echo = bool(DbConfig.DB_ECHO and DbConfig.DB_ECHO.strip().lower() in CONSTRAINT)
    persistent = DbConfig.DB_PERSISTENT.strip().lower() in CONSTRAINT

    if persistent:
        _sqlite_serialized = False
        url = (
            f"postgresql+psycopg://"
            f"{quote_plus(DbConfig.DB_USER)}:"
            f"{quote_plus(DbConfig.DB_PASSWORD)}"
            f"@{DbConfig.DB_HOST}:{DbConfig.DB_PORT}"
            f"/{DbConfig.DB_NAME}"
        )
        eng = create_engine(url, echo=echo)

        # pgvector types require the extension to exist before create_all.
        try:
            with eng.begin() as connection:
                connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        except DBAPIError as err:
            raise RuntimeError(
                "Failed to create the pgvector extension. Grant the database "
                "user permission to create extensions or create it manually "
                "with: CREATE EXTENSION IF NOT EXISTS vector;"
            ) from err
    else:
        sqlite_mode = (DbConfig.DB_SQLITE_MODE or "memory").strip().lower()

        if sqlite_mode == "file":
            # File-backed SQLite with WAL supports concurrent readers and
            # short writers without the shared-cache table locks.
            sqlite_path = DbConfig.DB_SQLITE_PATH or os.path.join(get_data_path(), "cognium.sqlite")

            sqlite_dir = os.path.dirname(sqlite_path)

            if sqlite_dir:
                os.makedirs(sqlite_dir, exist_ok=True)

            eng = create_engine(
                f"sqlite:///{sqlite_path}",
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

            event.listen(eng, "connect", _set_sqlite_file_pragma)
            _sqlite_serialized = False
        else:
            # Use a named shared-cache in-memory database. Access is serialized
            # by session_scope() because SQLite shared-cache table locks are
            # not resolved by the connection busy timeout.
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
            _sqlite_serialized = True

    SQLModel.metadata.create_all(eng)
    _ensure_memory_owner_column(eng)
    _ensure_message_tool_trace_column(eng)

    if persistent:
        _validate_vector_dimension(eng)
        _create_vector_indexes(eng)

    return eng


@contextlib.contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a transactional session.

    SQLite shared-cache connections can raise ``database table is locked``
    when multiple threads write concurrently. The in-memory mode serializes
    sessions; file-backed SQLite and PostgreSQL keep normal concurrency.
    """
    engine = get_engine()

    if _sqlite_serialized:
        with _db_lock, Session(engine) as session:
            yield session
    else:
        with Session(engine) as session:
            yield session
