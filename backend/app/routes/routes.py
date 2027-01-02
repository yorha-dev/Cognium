import asyncio
import concurrent.futures
import contextlib
import datetime
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
import traceback
from typing import Any

import database as db
from agent import AgentExcutor
from config import (
    MODELS_PATH,
    PATH,
    check_cfg_file,
    get_config_dir,
    get_data_path,
    write_cfg_file,
)
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from fastapi import (
    APIRouter,
    Body,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse, Response
from file_handlers.file_extractor import TEXT_EXTENSIONS
from providers import (
    AIRegistry,
    LlamacppProvider,
    MCPClientRegistry,
    STTProvider,
    STTRegistry,
    TTSProvider,
    TTSRegistry,
    markdown_to_tts,
    register_openai_compatible_providers,
)
from providers.tokenizer import count_tokens
from pydantic import ValidationError
from security import validate_websocket_origin
from websocket_manager import websocket_manager

from .api_schema import (
    ConfigRequest,
    MCPConfigRequest,
    MsgModelRequest,
    TTSRequest,
    WSChatRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_UPLOAD_SIZE = 100 * 1024 * 1024
MAX_TOTAL_UPLOAD_SIZE = 200 * 1024 * 1024
MAX_UPLOAD_FILES = 5
UPLOAD_CHUNK_SIZE = 1024 * 1024
try:
    MAX_GENERATION_QUEUE_SIZE = int(os.getenv("MAX_GENERATION_QUEUE_SIZE", "64"))
    if MAX_GENERATION_QUEUE_SIZE <= 0:
        raise ValueError
except ValueError:
    MAX_GENERATION_QUEUE_SIZE = 64

try:
    GENERATION_QUEUE_TIMEOUT = float(os.getenv("GENERATION_QUEUE_TIMEOUT", "5"))
    if GENERATION_QUEUE_TIMEOUT <= 0:
        raise ValueError
except ValueError:
    GENERATION_QUEUE_TIMEOUT = 5.0

try:
    GENERATION_POLL_TIMEOUT = float(os.getenv("GENERATION_POLL_TIMEOUT", "0.5"))
    if GENERATION_POLL_TIMEOUT <= 0:
        raise ValueError
except ValueError:
    GENERATION_POLL_TIMEOUT = 0.5
ALLOWED_UPLOAD_EXTENSIONS = frozenset(
    {".pdf", ".png", ".jpg", ".jpeg", ".mp4"} | {f".{extension}" for extension in TEXT_EXTENSIONS}
)
IMAGE_EXTENSIONS = frozenset((".png", ".jpg", ".jpeg"))
ALLOWED_MODEL_TYPES = {
    "text": "Text",
    "embedding": "Embedding",
    "image": "Image",
    "stt": "STT",
    "tts": "TTS",
}


def _safe_upload_name(filename: str | None) -> str:
    if not isinstance(filename, str):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid file name")

    # Normalize both separators, including on Linux where Windows-style
    # backslashes are not path separators but could confuse later logic.
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]

    if not name or name in (".", "..") or len(name) > 255 or any(ord(char) < 32 for char in name):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid file name")

    extension = os.path.splitext(name)[1].lower()

    if extension not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {extension or 'unknown'}",
        )

    return name


def _is_safe_document_path(uri: str) -> bool:
    if not uri:
        return False

    data_path = os.path.realpath(get_data_path())
    upload_path = os.path.realpath(os.path.join(data_path, "Upload"))
    generated_path = os.path.realpath(os.path.join(data_path, "Generated"))
    file_path = os.path.realpath(uri)

    try:
        return (
            os.path.commonpath([file_path, upload_path]) == upload_path
            or os.path.commonpath([file_path, generated_path]) == generated_path
        )
    except ValueError:
        return False


def _mcp_config_path() -> str:
    return os.path.join(get_config_dir(), "mcp_config.json")


def _load_mcp_config() -> dict:
    config_path = _mcp_config_path()

    if not os.path.isfile(config_path):
        return {"mcpServers": []}

    try:
        with open(config_path, encoding="UTF-8") as mcp_file:
            content = mcp_file.read().strip()

        if not content:
            return {"mcpServers": []}

        config = json.loads(content)
    except (OSError, ValueError, json.JSONDecodeError):
        return {"mcpServers": []}

    if not isinstance(config, dict):
        return {"mcpServers": []}

    if not isinstance(config.get("mcpServers"), list):
        config["mcpServers"] = []

    return config


def _save_mcp_config(config: dict) -> None:
    config_dir = get_config_dir()
    os.makedirs(config_dir, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(dir=config_dir, prefix=".mcp_config.", suffix=".tmp")

    try:
        with os.fdopen(fd, "w", encoding="UTF-8") as mcp_file:
            json.dump(config, mcp_file)

        os.replace(temp_path, _mcp_config_path())
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(temp_path)

        raise


def _validate_server_definition(server_def: dict) -> str:
    if not isinstance(server_def, dict) or len(server_def) != 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="server_def must contain exactly one server",
        )

    server_name, settings = next(iter(server_def.items()))

    if not isinstance(server_name, str) or not server_name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Server name must be a non-empty string"
        )

    if not isinstance(settings, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Server settings must be an object"
        )

    command = settings.get("command")
    script = settings.get("script")

    if not isinstance(command, str) or not command.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Server command must be a non-empty string",
        )

    if not isinstance(script, str) or not script.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Server script must be a non-empty string",
        )

    return server_name


def _generation_metrics(tokens: int, elapsed: float) -> dict:
    safe_elapsed = max(elapsed, 1e-6)

    return {
        "generated": tokens,
        "time": round(safe_elapsed, 2),
        "tps": round(tokens / safe_elapsed, 2),
    }


_memory_executor: concurrent.futures.ThreadPoolExecutor | None = None
_memory_executor_lock = threading.Lock()


def _get_memory_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _memory_executor

    with _memory_executor_lock:
        if _memory_executor is None:
            _memory_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="cognium-memory",
            )

        return _memory_executor


def _memory_timeout(cfg: dict) -> float:
    try:
        timeout = float(cfg.get("memory_timeout", 60.0))
    except (TypeError, ValueError):
        return 60.0

    return timeout if timeout > 0 else 60.0


def _schedule_memorization(executor, model_name: str, final_answer: str, cfg: dict):
    """Run memorization off the producer thread with a bounded timeout."""
    timeout = _memory_timeout(cfg)
    future = _get_memory_executor().submit(
        executor.memorize_final_answer,
        model_name,
        final_answer,
        **cfg,
    )

    def watch_timeout():
        try:
            future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            ErrorHandler().register(
                category=ErrorCategory.INFERENCE,
                severity=ErrorSeverity.WARNING,
                code="MEMORY_TIMEOUT",
                detail=f"Memorization exceeded {timeout:.1f}s",
                description="Long-term memory update timed out.",
                source="memorize_final_answer",
                traceback=traceback.format_exc(),
            )
        except Exception as err:
            logger.debug("Background memorization failed: %s", err)

    threading.Thread(
        target=watch_timeout,
        name="cognium-memory-watch",
        daemon=True,
    ).start()

    return future


def _selected_text_provider_name(cfg: dict) -> str:
    provider_name = cfg.get("llm_provider", "llamacpp")

    if not isinstance(provider_name, str) or not provider_name.strip():
        return "llamacpp"

    return provider_name.strip()


def _valid_remote_model_name(model_name: str) -> bool:
    pattern = r"^[A-Za-z0-9][A-Za-z0-9._:-]*(?:/[A-Za-z0-9][A-Za-z0-9._:-]*)*$"

    return bool(re.fullmatch(pattern, model_name))


def _history_content(message: dict) -> str:
    content = message.get("content", "")

    if not isinstance(content, str):
        content = str(content)

    trace = message.get("tool_trace")

    if trace:
        return f"{content}\n\n[Tool trace]\n{trace}"

    return content


async def _wait_for_pending_memory(pending: dict) -> None:
    """Wait for a previous turn's background memorization before starting another."""
    future = pending.get("future")

    if future is None:
        return

    pending["future"] = None
    timeout = pending.get("timeout", 60.0)

    try:
        await asyncio.to_thread(future.result, timeout=timeout)
    except concurrent.futures.TimeoutError:
        logger.warning("Timed out waiting for background memorization before next turn")
    except Exception as err:
        logger.debug("Background memorization finished with error: %s", err)


def _approx_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _enqueue_generation(
    queue: asyncio.Queue,
    loop: asyncio.AbstractEventLoop,
    value,
    timeout: float,
    cancel_event: threading.Event | None = None,
) -> bool:
    """Put a generation event into the bounded queue from a worker thread.

    The queue itself is the wait queue: when it is full, the producer waits
    for space instead of canceling the generation. Cancellation or timeout
    stops the producer to avoid blocking on a consumer that is gone.
    """
    if value is not None and cancel_event is not None and cancel_event.is_set():
        return False

    future = None

    try:
        future = asyncio.run_coroutine_threadsafe(queue.put(value), loop)
        future.result(timeout=timeout)
        return True
    except RuntimeError:
        return False
    except concurrent.futures.TimeoutError:
        if future is not None:
            future.cancel()

        if cancel_event is not None:
            cancel_event.set()

        return False


async def _send_ws_error(ws: WebSocket, code: str, description: str):
    await websocket_manager.send_json(
        ws,
        {
            "type": "error",
            "content": {
                "category": "inference",
                "severity": "error",
                "code": code,
                "description": description,
                "source": "websocket",
                "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
            },
        },
    )


@router.get("/health")
async def health():
    def check_database():
        from sqlalchemy import text

        with db.get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))

    try:
        await asyncio.to_thread(check_database)
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Database is unavailable"
        ) from err

    return {"detail": "System is healthy"}


@router.websocket("/ws")
async def websocket(ws: WebSocket):
    if not validate_websocket_origin(ws):
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket_manager.connect(ws)

    loop = asyncio.get_running_loop()
    request_cancel: threading.Event | None = None

    def producer(
        context,
        model_name,
        queue: asyncio.Queue,
        cancel_generation: threading.Event,
        generation_done: asyncio.Event,
        execution_state: dict,
        pending_memory: dict,
    ):
        cfg = None
        executor = None
        final_parts: list[str] = []

        try:
            cfg = check_cfg_file()
            executor = AgentExcutor()
            stream = executor.process(
                model_name,
                context,
                cancel_event=cancel_generation,
                **cfg,
            )

            for chunk in stream:
                if cancel_generation.is_set():
                    break

                if chunk.content:
                    final_parts.append(chunk.content)

                if not _enqueue_generation(
                    queue,
                    loop,
                    chunk,
                    GENERATION_QUEUE_TIMEOUT,
                    cancel_generation,
                ):
                    break
        except Exception as err:
            ErrorHandler().register(
                category=ErrorCategory.INFERENCE,
                severity=ErrorSeverity.ERROR,
                code="CHAT_PROCESSING_ERROR",
                detail=str(err),
                description="An error has occurred during text generation.",
                source="producer",
                traceback=traceback.format_exc(),
            )
        finally:
            if executor is not None:
                execution_state["tool_trace"] = executor.state.tool_trace or None

            if executor is not None and cfg is not None and not cancel_generation.is_set():
                pending_memory["future"] = _schedule_memorization(
                    executor,
                    model_name,
                    "".join(final_parts),
                    cfg,
                )
                pending_memory["timeout"] = _memory_timeout(cfg)

            # The sentinel is best-effort; generation_done guarantees that the
            # consumer can leave the loop even if the bounded queue drops it.
            _enqueue_generation(
                queue,
                loop,
                None,
                GENERATION_QUEUE_TIMEOUT,
            )

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(generation_done.set)

    pending_memory: dict = {"future": None, "timeout": 60.0}

    try:
        while True:
            request = await ws.receive_json()

            try:
                request = WSChatRequest.model_validate(request)
            except ValidationError:
                await ws.close(code=status.WS_1003_UNSUPPORTED_DATA)
                return

            queue: asyncio.Queue = asyncio.Queue(maxsize=MAX_GENERATION_QUEUE_SIZE)
            cancel_generation = threading.Event()
            generation_done = asyncio.Event()
            request_cancel = cancel_generation

            attachments = [attachment.model_dump() for attachment in request.attachments]

            cfg = await asyncio.to_thread(check_cfg_file)

            provider_name = _selected_text_provider_name(cfg)
            provider = AIRegistry().get(provider_name)
            local_models = getattr(provider, "local_models", True)

            model_name = (request.model or "").strip()
            default_model = getattr(provider, "default_model", "")

            if not isinstance(default_model, str):
                default_model = ""

            if not model_name:
                model_name = default_model or cfg.get("llm_model", "")

            if not model_name:
                await _send_ws_error(
                    ws,
                    "MODEL_NOT_CONFIGURED",
                    "No LLM model is configured.",
                )
                continue

            if local_models:
                if model_name != os.path.basename(model_name) or ".." in model_name:
                    await _send_ws_error(
                        ws,
                        "MODEL_INVALID",
                        "Model name is invalid.",
                    )
                    continue

                if not os.path.isdir(os.path.join(MODELS_PATH, "Text", model_name)):
                    await _send_ws_error(
                        ws,
                        "MODEL_NOT_FOUND",
                        f"Model '{model_name}' was not found.",
                    )
                    continue
            elif not _valid_remote_model_name(model_name):
                await _send_ws_error(
                    ws,
                    "MODEL_INVALID",
                    "Model name is invalid.",
                )
                continue

            requested_chat_id = request.chat_id

            if requested_chat_id is None or requested_chat_id == 0:
                new_chat = True
                chat = None
            else:
                new_chat = False
                chat = await asyncio.to_thread(
                    db.get_chat,
                    requested_chat_id,
                )

                if chat is None:
                    await _send_ws_error(
                        ws,
                        "CHAT_NOT_FOUND",
                        f"Chat {requested_chat_id} was not found.",
                    )
                    continue

            if new_chat:
                chat = await asyncio.to_thread(db.add_chat, request.content)

                if chat is None:
                    raise RuntimeError("Failed to create chat")

            if chat is None:
                raise RuntimeError("Chat not found")

            chat_id = chat.id

            if chat_id is None:
                raise RuntimeError("Chat has no id")

            if new_chat:
                await websocket_manager.send_json(
                    ws, {"type": "content", "content": {"chat_id": 0, "new_id": chat_id}}
                )

            user_message = await asyncio.to_thread(
                db.add_message, chat_id, "user", request.content, attachments
            )

            if user_message is None:
                raise RuntimeError("Failed to save user message")

            context = [{"role": "system", "content": cfg.get("sys_prt", "")}]

            msgs = await asyncio.to_thread(db.get_messages, chat_id)

            try:
                max_context_messages = int(cfg.get("max_context_messages", 20))
            except (TypeError, ValueError):
                max_context_messages = 20

            max_context_messages = max(1, max_context_messages)
            context_messages = (msgs or [])[-max_context_messages:]

            for message in context_messages:
                context.append(
                    {
                        "role": message["role"],
                        "content": _history_content(message),
                        "attachments": [
                            attachment["name"] for attachment in message.get("attachments") or []
                        ],
                    }
                )

            msg = await asyncio.to_thread(db.add_message, chat_id, "assistant", "", [])

            if msg is None or msg.id is None:
                ErrorHandler().register(
                    category=ErrorCategory.DATABASE,
                    severity=ErrorSeverity.ERROR,
                    code="CREATE_MESSAGE_ERROR",
                    detail=f"Unable to create message on chat {chat_id}",
                    description="Unable to create assistant message.",
                    source="database",
                    traceback=traceback.format_exc(),
                )
                continue

            await websocket_manager.send_json(ws, {"type": "content", "content": msg.model_dump()})

            await _wait_for_pending_memory(pending_memory)

            execution_state: dict = {}
            worker = threading.Thread(
                target=producer,
                args=(
                    context,
                    model_name,
                    queue,
                    cancel_generation,
                    generation_done,
                    execution_state,
                    pending_memory,
                ),
                daemon=True,
            )
            worker.start()

            resp = ""
            atts: list[dict] = []
            token = 0
            start = time.perf_counter()

            while True:
                try:
                    piece = await asyncio.wait_for(
                        queue.get(),
                        timeout=GENERATION_POLL_TIMEOUT,
                    )
                except TimeoutError:
                    if cancel_generation.is_set():
                        break

                    if generation_done.is_set() and queue.empty():
                        break

                    continue

                if piece is None:
                    break

                if piece.progress:
                    sent = await websocket_manager.send_json(
                        ws,
                        {
                            "type": "progress",
                            "content": {
                                "id": msg.id,
                                "chat_id": chat_id,
                                **piece.progress,
                            },
                        },
                    )

                    if not sent:
                        cancel_generation.set()
                        break

                    continue

                if piece.content:
                    if not atts and piece.attachments:
                        atts.extend(piece.attachments)

                    resp += piece.content
                    token += _approx_tokens(piece.content)
                    delta = time.perf_counter() - start

                    sent = await websocket_manager.send_json(
                        ws,
                        {
                            "type": "content",
                            "content": {
                                "id": msg.id,
                                "chat_id": chat_id,
                                "role": "assistant",
                                "status": "generating",
                                "content": piece.content,
                                "attachments": piece.attachments,
                                "metrics": _generation_metrics(token, delta),
                            },
                        },
                    )

                    if not sent:
                        cancel_generation.set()
                        break

            # Release any producer waiting for queue space after cancellation
            # or client disconnect.
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

            elapsed = time.perf_counter() - start

            tokens = token

            if cfg.get("exact_usage_metrics", False):
                try:
                    provider = AIRegistry().get(_selected_text_provider_name(cfg))

                    if provider is None:
                        provider = LlamacppProvider()

                    tokens = len(
                        await asyncio.to_thread(
                            count_tokens,
                            resp,
                            model_name,
                            provider,
                        )
                    )
                except Exception:
                    tokens = token

            updated_message = await asyncio.to_thread(
                db.update_message,
                chat_id,
                msg.id,
                "assistant",
                resp,
                atts,
                tool_trace=execution_state.get("tool_trace"),
            )

            if updated_message is None:
                ErrorHandler().register(
                    category=ErrorCategory.DATABASE,
                    severity=ErrorSeverity.ERROR,
                    code="UPDATE_MESSAGE_ERROR",
                    detail=f"Unable to update message {msg.id}",
                    description="Failed to save generated assistant message.",
                    source="database",
                    traceback=traceback.format_exc(),
                )

            await websocket_manager.send_json(
                ws,
                {
                    "type": "content",
                    "content": {
                        "id": msg.id,
                        "chat_id": chat_id,
                        "role": "assistant",
                        "status": "completed",
                        "metrics": _generation_metrics(tokens, elapsed),
                    },
                },
            )

    except WebSocketDisconnect:
        pass

    except Exception as err:
        ErrorHandler().register(
            category=ErrorCategory.INTERNAL,
            severity=ErrorSeverity.ERROR,
            code="WEBSOCKET_ERROR",
            detail=str(err),
            description="An error has occurred while handling the WebSocket.",
            source="websocket",
            traceback=traceback.format_exc(),
        )

    finally:
        if request_cancel is not None:
            request_cancel.set()

        websocket_manager.disconnect(ws)


@router.get("/uploads/{file_name}")
async def get_file(file_name: str):
    file = await asyncio.to_thread(db.get_document_by_name, file_name)

    if file is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Could not find file {file_name}"
        )

    if not _is_safe_document_path(file.uri):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Could not find file {file_name}"
        )

    headers = {
        "Attachment-Id": str(file.id),
        "File-Name": file.name,
        "X-Content-Type-Options": "nosniff",
    }

    extension = os.path.splitext(file.name)[1].lower()
    media_type = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(extension)

    if media_type is not None:
        return FileResponse(path=file.uri, headers=headers, media_type=media_type)

    headers["Content-Disposition"] = "attachment"

    return FileResponse(path=file.uri, headers=headers, media_type="application/octet-stream")


@router.get("/uploads")
async def get_docs():
    documents = await asyncio.to_thread(db.get_documents)

    return [
        {
            "id": document.id,
            "name": document.name,
            "size": document.size,
            "timestamp": document.timestamp,
        }
        for document in documents
    ]


@router.post("/uploads")
async def upload_files(data: list[UploadFile] = File(...)):
    uploads_path = os.path.join(get_data_path(), "Upload")
    os.makedirs(uploads_path, exist_ok=True)
    created_files: list[tuple[int, str]] = []
    total_size = 0

    if len(data) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Upload at most {MAX_UPLOAD_FILES} files per request",
        )

    def rollback_created_files():
        for document_id, file_path in reversed(created_files):
            try:
                db.delete_document({"id": document_id})
            except Exception:
                logger.exception("Failed to rollback uploaded document %s", document_id)

            with contextlib.suppress(OSError):
                os.unlink(file_path)

    try:
        for file in data:
            filename = _safe_upload_name(file.filename)
            file_path = os.path.join(uploads_path, filename)
            temp_fd, temp_path = tempfile.mkstemp(
                dir=uploads_path, prefix=f".{filename}.", suffix=".part"
            )
            os.close(temp_fd)

            try:
                if db.get_document_by_name(filename) or os.path.exists(file_path):
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT, detail=f"'{filename}' already exists"
                    )

                size = 0
                digest = hashlib.sha256()

                try:
                    with open(temp_path, "wb") as buffer:
                        while True:
                            chunk = await file.read(UPLOAD_CHUNK_SIZE)

                            if not chunk:
                                break

                            size += len(chunk)

                            if size > MAX_UPLOAD_SIZE:
                                raise HTTPException(
                                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                    detail=f"'{filename}' is too large",
                                )

                            digest.update(chunk)
                            buffer.write(chunk)

                    if size == 0:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST, detail=f"'{filename}' is empty"
                        )

                    if total_size + size > MAX_TOTAL_UPLOAD_SIZE:
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail="Total upload size exceeds the request limit",
                        )

                    total_size += size

                    existing = db.get_document_by_hash(digest.hexdigest())

                    if existing:
                        raise HTTPException(
                            status_code=status.HTTP_409_CONFLICT,
                            detail=(f"'{filename}' has the same content as '{existing.name}'"),
                        )

                    os.replace(temp_path, file_path)
                except HTTPException:
                    with contextlib.suppress(OSError):
                        os.unlink(temp_path)
                    raise
                except Exception as err:
                    with contextlib.suppress(OSError):
                        os.unlink(temp_path)

                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail=f"Error while handling file {filename}",
                    ) from err

                saved = db.create_document(
                    name=filename, size=size, uri=file_path, doc_hash=digest.hexdigest()
                )

                if saved is None:
                    os.unlink(file_path)

                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail=f"'{filename}' could not be saved",
                    )

                if saved.id is None:
                    raise RuntimeError("Saved document has no id")

                created_files.append((saved.id, file_path))
            finally:
                await file.close()
    except HTTPException:
        rollback_created_files()
        raise
    except Exception as err:
        rollback_created_files()
        ErrorHandler().register(
            category=ErrorCategory.FILE,
            severity=ErrorSeverity.ERROR,
            code="UPLOAD_ERROR",
            detail=str(err),
            description="Failed to upload files.",
            source="upload_files",
            traceback=traceback.format_exc(),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error while handling uploaded files",
        ) from err

    return {"detail": "Data received"}


@router.delete("/uploads")
async def delete_file(file_name: str = Body(..., embed=True)):
    if not isinstance(file_name, str) or not file_name.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid file name")

    file = await asyncio.to_thread(db.get_document_by_name, file_name)

    if file is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Could not find file {file_name}"
        )

    if not _is_safe_document_path(file.uri):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Could not find file {file_name}"
        )

    deleted = await asyncio.to_thread(
        db.delete_document,
        {"id": file.id},
    )

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"File {file_name} could not be deleted",
        )

    try:
        if os.path.isfile(file.uri):
            os.unlink(file.uri)
    except PermissionError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"File {file_name} has no deletion permission",
        ) from err
    except OSError:
        pass

    return {"detail": f"File {file_name} deleted"}


@router.get("/models/providers/{model_type}")
async def get_model_providers(model_type: str):
    canonical_model_type = ALLOWED_MODEL_TYPES.get(model_type.lower())

    if canonical_model_type is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported model type: {model_type}"
        )

    providers = [
        provider.name
        for provider in AIRegistry().values()
        if str(getattr(provider, "model_type", "text")).lower() == canonical_model_type.lower()
    ]

    return {"providers": providers}


@router.get("/models/{model_type}")
async def get_models(model_type: str, provider: str | None = None, selected: bool = False):
    canonical_model_type = ALLOWED_MODEL_TYPES.get(model_type.lower())

    if canonical_model_type is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unsupported model type: {model_type}"
        )

    include_selection = False
    selected_model = ""

    if selected and provider is None and canonical_model_type.lower() == "text":
        cfg = check_cfg_file()
        selected_provider = _selected_text_provider_name(cfg)
        ai_provider = AIRegistry().get(selected_provider)

        if (
            ai_provider is not None
            and str(getattr(ai_provider, "model_type", "text")).lower()
            == canonical_model_type.lower()
        ):
            provider = selected_provider
            include_selection = True
            configured_model = cfg.get("llm_model", "")
            selected_model = configured_model if isinstance(configured_model, str) else ""
            default_model = getattr(ai_provider, "default_model", "")

            if not selected_model and isinstance(default_model, str):
                selected_model = default_model

    if provider:
        ai_provider = AIRegistry().get(provider)

        if (
            ai_provider is None
            or str(getattr(ai_provider, "model_type", "text")).lower()
            != canonical_model_type.lower()
        ):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Provider '{provider}' does not serve {model_type} models",
            )

        list_models = getattr(ai_provider, "list_models", None)

        if callable(list_models):
            models = await asyncio.to_thread(list_models)

            if include_selection:
                return {
                    "models": models,
                    "provider": provider,
                    "selected_model": selected_model,
                }

            return {"models": models, "provider": provider}

    models = []

    for d in PATH:
        if not d:
            continue

        models_path = os.path.join(d, "Models", canonical_model_type)

        if not os.path.isdir(models_path):
            continue

        for model_name in os.listdir(models_path):
            model_path = os.path.join(models_path, model_name)

            if os.path.isdir(model_path) and os.listdir(model_path):
                models.append(model_name)

        break

    if include_selection:
        return {
            "models": models,
            "provider": provider,
            "selected_model": selected_model,
        }

    return {"models": models}


@router.get("/config")
async def get_cfg():
    return check_cfg_file()


def _merge_provider_profile(current: Any, update: Any, depth: int = 0) -> Any:
    if depth >= 5 or not isinstance(current, dict) or not isinstance(update, dict):
        return update

    merged = dict(current)

    for key, value in update.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _merge_provider_profile(merged[key], value, depth + 1)
        else:
            merged[key] = value

    return merged


@router.post("/config")
async def update_cfg(new_cfg: ConfigRequest):
    current_cfg = check_cfg_file()
    new_values = new_cfg.model_dump(exclude_unset=True)
    updated_cfg = {
        **current_cfg,
        **new_values,
    }

    new_providers = new_values.get("llm_providers")

    if isinstance(new_providers, dict):
        current_providers = current_cfg.get("llm_providers", {})

        if not isinstance(current_providers, dict):
            current_providers = {}

        merged_providers = dict(current_providers)

        for name, profile in new_providers.items():
            if isinstance(profile, dict) and isinstance(merged_providers.get(name), dict):
                merged_providers[name] = _merge_provider_profile(
                    merged_providers[name],
                    profile,
                )
            else:
                merged_providers[name] = profile

        updated_cfg["llm_providers"] = merged_providers

    write_cfg_file(updated_cfg)

    if updated_cfg.get("llm_providers") != current_cfg.get("llm_providers"):
        register_openai_compatible_providers(AIRegistry())

    return {"detail": "Config updated"}


@router.get("/mcp")
async def get_mcp_cfg():
    return _load_mcp_config()


@router.put("/mcp")
async def set_mcp_cfg(new_cfg: MCPConfigRequest):
    server_name = _validate_server_definition(new_cfg.server_def)
    current_cfg = _load_mcp_config()
    servers = current_cfg["mcpServers"]

    updated = False

    for index, cur_server in enumerate(servers):
        if not isinstance(cur_server, dict) or len(cur_server) != 1:
            continue

        if next(iter(cur_server)) == server_name:
            servers[index] = new_cfg.server_def
            updated = True

    if not updated:
        servers.append(new_cfg.server_def)

    current_cfg["mcpServers"] = servers
    _save_mcp_config(current_cfg)

    await MCPClientRegistry().warmup()

    return {"detail": "MCP config file updated"}


@router.delete("/mcp")
async def delete_mcp_server(server_name: str = Body(..., embed=True)):
    if not isinstance(server_name, str) or not server_name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="server_name must be a non-empty string"
        )

    mcp_cfg = _load_mcp_config()
    servers = mcp_cfg["mcpServers"]
    del_element = None

    for index, element in enumerate(servers):
        if not isinstance(element, dict) or len(element) != 1:
            continue

        if server_name == next(iter(element)):
            del_element = servers.pop(index)
            break

    if del_element is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Element {server_name} does not exist"
        )

    mcp_cfg["mcpServers"] = servers
    _save_mcp_config(mcp_cfg)

    await MCPClientRegistry().warmup()

    return {"detail": f"MCP server {server_name} deleted"}


@router.post("/chat", status_code=status.HTTP_201_CREATED)
async def create_chat():
    result = await asyncio.to_thread(db.add_chat)

    if result is not None:
        return result

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Chat could not be saved"
    )


@router.patch("/chat/{chat_id}")
async def update_chat(chat_id: int, title: str = Body(..., embed=True)):
    result = await asyncio.to_thread(db.update_chat, chat_id, title)

    if result is not None:
        return {"detail": f"Chat {chat_id} title modified"}

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail=f"Could not find chat with id {chat_id}"
    )


@router.delete("/chat/{chat_id}")
async def delete_chat(chat_id: int):
    result = await asyncio.to_thread(db.delete_chat, chat_id=chat_id)

    if result:
        return {"detail": "Chat successful deleted"}

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail=f"Could not find chat with id {chat_id}"
    )


@router.get("/chat")
async def get_chats():
    return await asyncio.to_thread(db.get_chats)


@router.get("/chat/{chat_id}")
async def get_chat(chat_id: int):
    chat = await asyncio.to_thread(db.get_chat, chat_id)

    if chat is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Could not find chat with id {chat_id}"
        )

    return chat


@router.post("/chat/{chat_id}/message", status_code=status.HTTP_201_CREATED)
async def save_message(chat_id: int, msg: MsgModelRequest):
    chat = await asyncio.to_thread(db.get_chat, chat_id)

    if chat is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Could not find chat with id {chat_id}"
        )

    result = await asyncio.to_thread(
        db.add_message, chat_id=chat_id, role=msg.role, content=msg.content, attachments=[]
    )

    if result:
        return result

    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Message could not be saved"
    )


@router.get("/chat/{chat_id}/message")
async def get_messages(chat_id: int):
    chat = await asyncio.to_thread(db.get_chat, chat_id)

    if chat is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Could not find chat with id {chat_id}"
        )

    return await asyncio.to_thread(db.get_messages, chat_id)


@router.get("/voices")
async def get_voices():
    cfg = check_cfg_file()
    tts_provider_name = cfg.get("tts_provider", "kitten")
    provider = TTSRegistry().get(tts_provider_name)

    if not isinstance(provider, TTSProvider):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown TTS provider: {tts_provider_name}",
        )

    voices = await asyncio.to_thread(provider.get_voices, cfg.get("tts_model") or "")

    return {"voices": voices}


@router.post("/tts")
async def get_transcription(request: TTSRequest):
    msg = await asyncio.to_thread(db.get_message, request.chat_id, request.msg_id)

    if not msg:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Message not found")

    cfg = check_cfg_file()
    tts_provider_name = cfg.get("tts_provider", "kitten")
    tts = TTSRegistry().get(tts_provider_name)

    if not isinstance(tts, TTSProvider):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown TTS provider: {tts_provider_name}",
        )

    clean_text = markdown_to_tts(str(msg.content or ""))

    try:
        audio_wav = await asyncio.to_thread(
            tts.synthesize,
            text=clean_text,
            tts_model=cfg.get("tts_model") or "",
            voice=cfg.get("voice") or "Rosie",
            speed=cfg.get("tts_speed", 1.0),
        )
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err

    return Response(content=audio_wav.audio, media_type="audio/wav")


@router.get("/tts/models")
async def get_tts_models():
    cfg = check_cfg_file()
    tts_provider_name = cfg.get("tts_provider", "kitten")
    tts = TTSRegistry().get(tts_provider_name)

    if not isinstance(tts, TTSProvider):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown TTS provider: {tts_provider_name}",
        )

    return {"models": tts.models}


@router.post("/stt")
async def set_transcription(audio: UploadFile = File(...)):
    MAX_AUDIO_SIZE = 25 * 1024 * 1024
    MAX_AUDIO_CHUNK = 1024 * 1024

    cfg = check_cfg_file()
    stt = STTRegistry().get("whispercpp")

    if not isinstance(stt, STTProvider):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="STT provider is not registered"
        )

    audio_bytes = bytearray()

    try:
        while True:
            chunk = await audio.read(MAX_AUDIO_CHUNK)

            if not chunk:
                break

            audio_bytes.extend(chunk)

            if len(audio_bytes) > MAX_AUDIO_SIZE:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail="Audio file is too large",
                )
    finally:
        await audio.close()

    try:
        text = await asyncio.to_thread(
            stt.transcript, stt_model=cfg.get("stt_model") or None, audio=bytes(audio_bytes)
        )
    except (FileNotFoundError, ValueError) as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err

    return {"text": text}


@router.get("/stt/models")
async def get_stt_models():
    stt_model_path = os.path.join(
        MODELS_PATH,
        "STT",
        "whisper.cpp",  # Make dynamic search for diferent providers
    )

    if not os.path.exists(stt_model_path):
        os.makedirs(stt_model_path, exist_ok=True)

    models = []
    for model_name in os.listdir(stt_model_path):
        models.append(model_name)

    return {"models": models}
