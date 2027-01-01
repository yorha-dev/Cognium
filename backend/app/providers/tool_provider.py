import concurrent.futures
import contextlib
import json
import os
import secrets
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime
from itertools import batched, islice
from typing import Any

import database as db
from config import (
    IMAGE_GENERATION_TIMEOUT,
    PATH,
    PLATFORM_SLASH,
    SUMMARIZE_TIMEOUT,
    TOOL_TIMEOUT_WORKERS,
    WEB_FETCH_TIMEOUT,
    WEB_SEARCH_TIMEOUT,
    check_cfg_file,
)
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity
from file_handlers.chunker import chunker
from file_handlers.file_extractor import Extractor

from providers.ai_provider import AIRegistry
from providers.llamacpp.llamacpp_provider import LlamacppEmbedProvider, LlamacppProvider
from providers.web_fetch_provider import (
    FetchCanceledError,
    WebFetchProvider,
    WebFetchRegistry,
)
from providers.web_search_provider import WebSearchProvider, WebSearchRegistry

_document_locks: dict[int, threading.RLock] = {}
_document_locks_guard = threading.Lock()


def _generate_text_with_timeout(
    model,
    model_name: str,
    messages: list[dict],
    max_tokens: int,
    timeout: float,
    cancel_event: threading.Event | None = None,
) -> str:
    def generate():
        text = ""
        stream = model.generate(
            model_name,
            messages=messages,
            max_tokens=max_tokens,
        )

        try:
            for stream_chunk in stream:
                if cancel_event is not None and cancel_event.is_set():
                    break

                if stream_chunk.content:
                    text += stream_chunk.content
        finally:
            close = getattr(stream, "close", None)

            if callable(close):
                close()

        return text

    return str(
        _run_with_timeout(
            generate,
            timeout,
            cancel_event=cancel_event,
        )
    )


def _document_lock(document_id: int) -> threading.RLock:
    with _document_locks_guard:
        return _document_locks.setdefault(document_id, threading.RLock())


_tool_timeout_executor: concurrent.futures.ThreadPoolExecutor | None = None
_tool_timeout_executor_lock = threading.Lock()


def _get_tool_timeout_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _tool_timeout_executor

    with _tool_timeout_executor_lock:
        if _tool_timeout_executor is None:
            _tool_timeout_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=TOOL_TIMEOUT_WORKERS,
                thread_name_prefix="cognium-tool-timeout",
            )

        return _tool_timeout_executor


def _run_with_timeout(
    func: Callable[..., Any],
    timeout: float,
    *args: Any,
    cancel_event: threading.Event | None = None,
    **kwargs: Any,
) -> Any:
    """Run ``func`` in a worker thread with a wall-clock timeout.

    Cancellation is cooperative: the worker thread cannot be killed from the
    outside, so long-running work should check ``cancel_event`` and return
    early. The timeout still releases the caller.
    """
    if timeout <= 0:
        return func(*args, **kwargs)

    if cancel_event is None:
        cancel_event = threading.Event()

    executor = _get_tool_timeout_executor()
    future = executor.submit(func, *args, **kwargs)

    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        cancel_event.set()
        future.cancel()
        raise TimeoutError(f"Operation timed out after {timeout:.1f}s") from None


class Tool(ABC):
    @property
    def get_name(self) -> str:
        raise NotImplementedError

    @property
    def get_use_schema(self) -> dict:
        raise NotImplementedError

    @property
    def description(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def exec(self, **kwargs): ...


class ToolRegistry:
    _instance = None
    _tools: dict[str, Tool] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def register(self, tool: Tool):
        self._tools[tool.get_name] = tool

    @property
    def tools(self):
        return [(tool[0], tool[1]) for tool in self._tools.items()]

    def get(self, tool_name: str) -> Tool | str:
        if tool_name in self._tools:
            return self._tools[tool_name]

        return f'Error: "{tool_name}" is not a valid tool.'


def _resolve_embedding_model_name() -> str:
    cfg = check_cfg_file()
    embedding_model = cfg.get("embedding_model")

    if isinstance(embedding_model, str) and embedding_model:
        return embedding_model

    model_path = LlamacppProvider().get_model_path()

    if not model_path:
        raise RuntimeError("embedding_model is not configured and no text model is loaded")

    return os.path.dirname(model_path).split(PLATFORM_SLASH)[-1]


def _positive_top_k(value, default: int = 5) -> int:
    try:
        top_k = int(value)
    except (TypeError, ValueError):
        return default

    return max(1, min(top_k, 50))


class RagTool(Tool):
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    @property
    def get_name(self) -> str:
        return "rag"

    @property
    def get_use_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "rag",
                "description": self.get_description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_name": {
                            "type": "string",
                            "description": "Name of the uploaded document.",
                        },
                        "query": {"type": "string", "description": "Question to search."},
                        "top_k": {"type": "integer", "description": "Number of chunks."},
                    },
                    "required": ["file_name", "query"],
                },
            },
        }

    @property
    def get_description(self) -> str:
        return "Search inside a text document and answer questions using its content."

    def exec(self, **kwargs):
        t_init = time.perf_counter()
        file_name = kwargs.get("file_name")
        query = kwargs.get("query")
        top_k = _positive_top_k(kwargs.get("top_k"))
        cancel_event = kwargs.get("cancel_event")

        if not isinstance(cancel_event, threading.Event):
            cancel_event = None

        if cancel_event is not None and cancel_event.is_set():
            return json.dumps(
                {
                    "metadata": {"document": file_name, "latency": time.perf_counter() - t_init},
                    "content": "RAG search canceled.",
                }
            )

        if not isinstance(file_name, str) or not file_name.strip():
            return json.dumps(
                {
                    "metadata": {"document": file_name, "latency": time.perf_counter() - t_init},
                    "content": "Invalid file_name.",
                }
            )

        if not isinstance(query, str) or not query.strip():
            return json.dumps(
                {
                    "metadata": {"document": file_name, "latency": time.perf_counter() - t_init},
                    "content": "Invalid query.",
                }
            )

        embedder = AIRegistry().get("embedding")

        if embedder is None:
            return json.dumps(
                {
                    "metadata": {"document": file_name, "latency": time.perf_counter() - t_init},
                    "content": "Embedding provider is not registered.",
                }
            )

        try:
            emb_model_name = _resolve_embedding_model_name()
        except (OSError, RuntimeError) as err:
            return json.dumps(
                {
                    "metadata": {"document": file_name, "latency": time.perf_counter() - t_init},
                    "content": f"Embedding model error: {err}",
                }
            )

        # Verify if file chunks/embeddings were already saved on db.
        # Recalculate chunks when they were generated by another model.
        att = db.get_document_by_name(file_name)

        if not att:
            return json.dumps(
                {
                    "metadata": {"document": file_name, "latency": time.perf_counter() - t_init},
                    "content": "File not found.",
                }
            )

        document_id = att.id

        if document_id is None:
            return json.dumps(
                {
                    "metadata": {"document": file_name, "latency": time.perf_counter() - t_init},
                    "content": "File has no id.",
                }
            )

        with _document_lock(document_id):
            existing_models = db.get_chunk_models(document_id)

            if existing_models and existing_models != {emb_model_name}:
                db.delete_chunks(document_id)
                existing_models = set()

            if not existing_models:
                file = Extractor.get(att.uri)

                try:
                    section = file.get_section()
                    rag_cfg = check_cfg_file()

                    try:
                        batch_size = int(rag_cfg.get("rag_embed_batch_size", 16))
                    except (TypeError, ValueError):
                        batch_size = 16

                    batch_size = max(1, min(batch_size, 256))
                    chunks: list[Any] = []

                    for batch in batched(chunker(section), batch_size):
                        if cancel_event is not None and cancel_event.is_set():
                            return json.dumps(
                                {
                                    "metadata": {
                                        "document": file_name,
                                        "latency": time.perf_counter() - t_init,
                                    },
                                    "content": "RAG search canceled.",
                                }
                            )

                        if isinstance(embedder, LlamacppEmbedProvider):
                            embeddings = embedder.generate_batch(
                                emb_model_name,
                                [chunk.text for chunk in batch],
                            )

                            for chunk, embedding in zip(batch, embeddings, strict=True):
                                chunk.embedding = embedding
                        else:
                            for chunk in batch:
                                if cancel_event is not None and cancel_event.is_set():
                                    return json.dumps(
                                        {
                                            "metadata": {
                                                "document": file_name,
                                                "latency": time.perf_counter() - t_init,
                                            },
                                            "content": "RAG search canceled.",
                                        }
                                    )

                                chunk.embedding = embedder.generate(
                                    emb_model_name,
                                    text=chunk.text,
                                )

                        chunks.extend(batch)

                    if chunks:
                        db.save_chunks(
                            document_id,
                            [
                                {
                                    "page": chunk.page,
                                    "section": chunk.section,
                                    "model": emb_model_name,
                                    "index": chunk.index,
                                    "text": chunk.text,
                                    "embedding": chunk.embedding,
                                }
                                for chunk in chunks
                            ],
                        )
                finally:
                    file.close()

        # Generate the query embedding for search.
        query_emb = embedder.generate(emb_model_name, text=query)

        # Search chunks that match the query.
        candidates = db.chunk_similarity_search(document_id, query_emb, top_k)

        # Retrieve resultant chunks. Page is None for non-paginated files.
        return json.dumps(
            {
                "metadata": {
                    "document": file_name,
                    "latency": time.perf_counter() - t_init,
                    "chunks": len(candidates),
                },
                "content": [
                    {
                        "page": candidate.get("page"),
                        "index": candidate["index"],
                        "text": candidate["text"],
                    }
                    for candidate in candidates
                ],
            }
        )


class SummarizeTool(Tool):
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    @property
    def get_name(self) -> str:
        return "summarize"

    @property
    def get_use_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "summarize",
                "description": self.get_description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_name": {
                            "type": "string",
                            "description": "Name of the uploaded document.",
                        }
                    },
                    "required": ["file_name"],
                },
            },
        }

    @property
    def get_description(self) -> str:
        return "Make a summary and extract important information from text."

    def exec(self, **kwargs):
        t_init = time.perf_counter()
        file_name = kwargs.get("file_name")

        if not isinstance(file_name, str) or not file_name.strip():
            return json.dumps(
                {
                    "metadata": {"file_name": file_name, "latency": time.perf_counter() - t_init},
                    "content": "Invalid file_name.",
                }
            )

        # Verify if file summary was already saved on db.
        # Retrieve it if true instead of generate a new summary.
        doc = db.get_document_by_name(file_name)

        if not doc:
            return json.dumps(
                {
                    "metadata": {"file_name": file_name, "latency": time.perf_counter() - t_init},
                    "content": "File not found.",
                }
            )

        document_id = doc.id

        if document_id is None:
            return json.dumps(
                {
                    "metadata": {"file_name": file_name, "latency": time.perf_counter() - t_init},
                    "content": "File has no id.",
                }
            )

        summary = db.get_summary({"document_id": document_id})

        if summary:
            return json.dumps(
                {
                    "metadata": {"file_name": doc.name, "latency": time.perf_counter() - t_init},
                    "content": summary.text,
                }
            )

        command = {
            "role": "system",
            "content": (
                "You are a document summarization system. "
                "Summarize the supplied document directly. "
                "Do not output a template, schema, or instructions."
            ),
        }

        model = AIRegistry().get("llamacpp")

        if model is None:
            return json.dumps(
                {
                    "metadata": {"file_name": doc.name, "latency": time.perf_counter() - t_init},
                    "content": "Text model provider is not registered.",
                }
            )

        cfg = check_cfg_file()
        model_name = cfg.get("llm_model")

        if not model_name:
            model_path = model.get_model_path()

            if not model_path:
                raise RuntimeError("llm_model is not configured and no text model is loaded")

            model_name = os.path.dirname(model_path).split(PLATFORM_SLASH)[-1]

        try:
            max_summary_chunks = int(cfg.get("max_summary_chunks", 50))
        except (TypeError, ValueError):
            max_summary_chunks = 50

        max_summary_chunks = max(1, min(max_summary_chunks, 500))

        try:
            summary_max_tokens = int(cfg.get("summary_max_tokens", 1024))
        except (TypeError, ValueError):
            summary_max_tokens = 1024

        summary_max_tokens = max(64, min(summary_max_tokens, 8192))

        try:
            max_summary_chars = int(cfg.get("max_summary_chars", 20000))
        except (TypeError, ValueError):
            max_summary_chars = 20000

        max_summary_chars = max(100, max_summary_chars)

        # Summarize (and extract key points) from bounded chunks using LLM.
        raw_summary = ""
        refined_summary = ""
        cancel_event = kwargs.get("cancel_event")

        if not isinstance(cancel_event, threading.Event):
            cancel_event = threading.Event()

        file = Extractor.get(doc.uri)

        try:
            section = file.get_section()

            for chunk in islice(chunker(section), max_summary_chunks):
                if cancel_event.is_set():
                    return json.dumps(
                        {
                            "metadata": {
                                "file_name": doc.name,
                                "latency": time.perf_counter() - t_init,
                            },
                            "content": "Document summarization canceled.",
                        }
                    )

                chunk_summary = _generate_text_with_timeout(
                    model,
                    model_name,
                    [command, {"role": "user", "content": chunk.text}],
                    summary_max_tokens,
                    SUMMARIZE_TIMEOUT,
                    cancel_event,
                )

                if cancel_event.is_set():
                    return json.dumps(
                        {
                            "metadata": {
                                "file_name": doc.name,
                                "latency": time.perf_counter() - t_init,
                            },
                            "content": "Document summarization canceled.",
                        }
                    )

                candidate = f"{raw_summary}{chunk_summary}\n"

                if len(candidate) > max_summary_chars:
                    if not raw_summary:
                        raw_summary = chunk_summary[:max_summary_chars]

                    break

                raw_summary = candidate

            # Re-run the resultant summarization (and key points) to refine result.
            refined_summary = _generate_text_with_timeout(
                model,
                model_name,
                [command, {"role": "user", "content": raw_summary}],
                summary_max_tokens,
                SUMMARIZE_TIMEOUT,
                cancel_event,
            )

            refined_summary += "\n"

            if cancel_event.is_set():
                return json.dumps(
                    {
                        "metadata": {
                            "file_name": doc.name,
                            "latency": time.perf_counter() - t_init,
                        },
                        "content": "Document summarization canceled.",
                    }
                )
        except TimeoutError as err:
            ErrorHandler().register(
                category=ErrorCategory.INFERENCE,
                severity=ErrorSeverity.ERROR,
                code="SUMMARIZE_TIMEOUT",
                detail=str(err),
                description="Document summarization timed out.",
                source="summarize_tool",
                traceback=traceback.format_exc(),
            )

            return json.dumps(
                {
                    "metadata": {"file_name": doc.name, "latency": time.perf_counter() - t_init},
                    "content": "Document summarization timed out.",
                }
            )
        finally:
            file.close()

        # Save in database and retrieve the result
        db.save_summary(document_id, refined_summary)

        return json.dumps(
            {
                "metadata": {"file_name": doc.name, "latency": time.perf_counter() - t_init},
                "content": refined_summary,
            }
        )


class WebSearchTool(Tool):
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    @property
    def get_name(self) -> str:
        return "web_search"

    @property
    def get_use_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.get_name,
                "description": self.get_description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "query for web search."},
                        "max_results": {
                            "type": "integer",
                            "description": "Number of returned results.",
                        },
                    },
                    "required": ["query"],
                },
            },
        }

    @property
    def get_description(self) -> str:
        return (
            "Search the internet for factual and up-to-date information."
            "Returns ranked web results containing titles, URLs, domains and snippets."
            "Use this when information may be recent, uncertain or unavailable locally."
        )

    def exec(self, **kwargs):
        t_init = time.perf_counter()
        query = kwargs.get("query")
        max_results = kwargs.get("max_results", 10)

        if not isinstance(query, str) or not query.strip():
            return json.dumps(
                {
                    "metadata": {"latency": time.perf_counter() - t_init},
                    "content": "No query to search",
                }
            )

        cancel_event = kwargs.get("cancel_event")

        if not isinstance(cancel_event, threading.Event):
            cancel_event = None

        if cancel_event is not None and cancel_event.is_set():
            return json.dumps(
                {
                    "metadata": {"query": query, "latency": time.perf_counter() - t_init},
                    "content": "Web search canceled.",
                }
            )

        try:
            max_results = int(max_results)
        except (TypeError, ValueError):
            max_results = 10

        max_results = max(1, min(max_results, 50))
        web_engine = WebSearchRegistry().get("ddgs")

        if not isinstance(web_engine, WebSearchProvider):
            return json.dumps(
                {
                    "metadata": {"query": query, "latency": time.perf_counter() - t_init},
                    "content": "Web search provider is not registered.",
                }
            )

        def run_search():
            if cancel_event is None:
                return web_engine.search(query=query, max_results=max_results)

            return web_engine.search(
                query=query,
                max_results=max_results,
                cancel_event=cancel_event,
            )

        try:
            result = _run_with_timeout(
                run_search,
                WEB_SEARCH_TIMEOUT,
                cancel_event=cancel_event,
            )
        except TimeoutError as err:
            ErrorHandler().register(
                category=ErrorCategory.NETWORK,
                severity=ErrorSeverity.ERROR,
                code="WEB_SEARCH_TIMEOUT",
                detail=str(err),
                description="Web search timed out.",
                source="web_search_tool",
                traceback=traceback.format_exc(),
            )

            return json.dumps(
                {
                    "metadata": {"query": query, "latency": time.perf_counter() - t_init},
                    "content": "Web search timed out.",
                }
            )
        except Exception as err:
            ErrorHandler().register(
                category=ErrorCategory.NETWORK,
                severity=ErrorSeverity.ERROR,
                code="WEB_SEARCH_ERROR",
                detail=str(err),
                description="Failed to search the web.",
                source="web_search_tool",
                traceback=traceback.format_exc(),
            )

            return json.dumps(
                {
                    "metadata": {"query": query, "latency": time.perf_counter() - t_init},
                    "content": "Web search failed.",
                }
            )

        if cancel_event is not None and cancel_event.is_set():
            return json.dumps(
                {
                    "metadata": {"query": query, "latency": time.perf_counter() - t_init},
                    "content": "Web search canceled.",
                }
            )

        return json.dumps(
            {
                "metadata": {"query": query, "latency": time.perf_counter() - t_init},
                "content": result,
            }
        )


class WebFetchTool(Tool):
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    @property
    def get_name(self) -> str:
        return "web_fetch"

    @property
    def get_use_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.get_name,
                "description": self.get_description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "Target URL to fetch."}
                    },
                    "required": ["url"],
                },
            },
        }

    @property
    def get_description(self) -> str:
        return (
            "Search a specific url on the internet"
            "Use this for deeper information search inside a web page"
        )

    def exec(self, **kwargs):
        t_init = time.perf_counter()
        url = kwargs.get("url")
        engine = WebFetchRegistry().get("trafilatura")

        if not isinstance(url, str) or not url.strip():
            return json.dumps(
                {
                    "metadata": {"latency": time.perf_counter() - t_init},
                    "content": "No URL to search",
                }
            )

        cancel_event = kwargs.get("cancel_event")

        if not isinstance(cancel_event, threading.Event):
            cancel_event = None

        if cancel_event is not None and cancel_event.is_set():
            return json.dumps(
                {
                    "metadata": {"url": url, "latency": time.perf_counter() - t_init},
                    "content": "Web fetch canceled.",
                }
            )

        if not isinstance(engine, WebFetchProvider):
            return json.dumps(
                {
                    "metadata": {"url": url, "latency": time.perf_counter() - t_init},
                    "content": "Web fetch provider is not registered.",
                }
            )

        def run_fetch():
            if cancel_event is None:
                return engine.fetch(url=url)

            return engine.fetch(url=url, cancel_event=cancel_event)

        try:
            content = _run_with_timeout(
                run_fetch,
                WEB_FETCH_TIMEOUT,
                cancel_event=cancel_event,
            )
        except FetchCanceledError:
            return json.dumps(
                {
                    "metadata": {"url": url, "latency": time.perf_counter() - t_init},
                    "content": "Web fetch canceled.",
                }
            )
        except TimeoutError as err:
            ErrorHandler().register(
                category=ErrorCategory.NETWORK,
                severity=ErrorSeverity.ERROR,
                code="WEB_FETCH_TIMEOUT",
                detail=str(err),
                description="Web fetch timed out.",
                source="web_fetch_tool",
                traceback=traceback.format_exc(),
            )

            return json.dumps(
                {
                    "metadata": {"url": url, "latency": time.perf_counter() - t_init},
                    "content": "Web fetch timed out.",
                }
            )
        except Exception as err:
            ErrorHandler().register(
                category=ErrorCategory.NETWORK,
                severity=ErrorSeverity.ERROR,
                code="WEB_FETCH_ERROR",
                detail=str(err),
                description="Failed to fetch the requested URL.",
                source="web_fetch_tool",
                traceback=traceback.format_exc(),
            )

            return json.dumps(
                {
                    "metadata": {"url": url, "latency": time.perf_counter() - t_init},
                    "content": "Failed to fetch URL.",
                }
            )

        if cancel_event is not None and cancel_event.is_set():
            return json.dumps(
                {
                    "metadata": {"url": url, "latency": time.perf_counter() - t_init},
                    "content": "Web fetch canceled.",
                }
            )

        if isinstance(content, str):
            return json.dumps(
                {
                    "metadata": {"url": url, "latency": time.perf_counter() - t_init},
                    "content": content,
                }
            )

        return json.dumps(
            {
                "metadata": {"url": url, "latency": time.perf_counter() - t_init},
                "content": {
                    "url": content.url,
                    "title": content.title,
                    "author": content.author,
                    "date": content.date,
                    "page_text": content.content,
                },
            }
        )


# Image generation tool
class ImageGenTool(Tool):
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    @property
    def get_name(self) -> str:
        return "generate_image"

    @property
    def get_description(self) -> str:
        return (
            "Generate image based on a initial prompt."
            "Use this when asked for a generated image."
            "Only use english language on prompt and negative prompt."
        )

    @property
    def get_use_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.get_name,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "Prompt used to generate images.",
                        },
                        "negative_prompt": {
                            "type": "string",
                            "description": "What to avoid (OPTIONAL).",
                        },
                        "width": {
                            "type": "integer",
                            "description": "Image width (OPTIONAL).",
                        },
                        "height": {
                            "type": "integer",
                            "description": "Image height (OPTIONAL).",
                        },
                    },
                    "required": ["prompt"],
                },
            },
        }

    def exec(self, **kwargs):
        t_init = time.perf_counter()
        model = AIRegistry().get("sdcpp")
        cfg = check_cfg_file()
        prompt = kwargs.get("prompt")
        negative_prompt = kwargs.get("negative_prompt", "")
        width = kwargs.get("width", 512)
        height = kwargs.get("height", 512)

        if not isinstance(prompt, str) or not prompt.strip():
            return json.dumps(
                {
                    "metadata": {
                        "prompt": prompt if isinstance(prompt, str) else "",
                        "latency": time.perf_counter() - t_init,
                    },
                    "content": "Invalid image prompt.",
                }
            )

        if not isinstance(negative_prompt, str):
            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": time.perf_counter() - t_init},
                    "content": "Invalid negative prompt.",
                }
            )

        try:
            width = int(width)
            height = int(height)
        except (TypeError, ValueError):
            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": time.perf_counter() - t_init},
                    "content": "Invalid image dimensions.",
                }
            )

        if not (64 <= width <= 2048 and 64 <= height <= 2048):
            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": time.perf_counter() - t_init},
                    "content": ("Image dimensions must be between 64 and 2048 pixels."),
                }
            )

        cancel_event = kwargs.get("cancel_event")

        if not isinstance(cancel_event, threading.Event):
            cancel_event = threading.Event()

        generation_kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "cancel_event": cancel_event,
        }

        if model is None:
            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": time.perf_counter() - t_init},
                    "content": "Image generation provider is not registered.",
                }
            )

        diffusion_model = cfg.get("diffusion_model")

        if not diffusion_model:
            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": time.perf_counter() - t_init},
                    "content": "diffusion_model is not configured.",
                }
            )

        if cancel_event.is_set():
            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": time.perf_counter() - t_init},
                    "content": "Image generation canceled.",
                }
            )

        def generate_image():
            return model.generate(diffusion_model, **generation_kwargs)

        try:
            image = _run_with_timeout(
                generate_image,
                IMAGE_GENERATION_TIMEOUT,
                cancel_event=cancel_event,
            )
        except TimeoutError as err:
            latency = time.perf_counter() - t_init

            ErrorHandler().register(
                category=ErrorCategory.INFERENCE,
                severity=ErrorSeverity.ERROR,
                code="IMAGE_GENERATION_TIMEOUT",
                detail=str(err),
                description="Image generation timed out.",
                source="image_gen_tool",
                traceback=traceback.format_exc(),
            )

            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": latency},
                    "content": "Image generation timed out.",
                }
            )
        except Exception as err:
            latency = time.perf_counter() - t_init

            ErrorHandler().register(
                category=ErrorCategory.INFERENCE,
                severity=ErrorSeverity.ERROR,
                code="IMAGE_GENERATION_ERROR",
                detail=str(err),
                description="Error while generating image.",
                source="image_gen_tool",
                traceback=traceback.format_exception(err),
            )

            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": latency},
                    "content": "Error: while generating image.",
                }
            )

        if PATH[0]:
            generation_path = os.path.join(PATH[0], "Generated")
        else:
            generation_path = os.path.join(PATH[1], "Generated")

        os.makedirs(generation_path, exist_ok=True)

        image_name = f"{datetime.now().strftime('%Y-%m-%d_%H_%M_%S')}_{secrets.token_hex(4)}.png"
        image_path = os.path.join(generation_path, image_name)

        if not isinstance(image, (list, tuple)) or not image:
            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": time.perf_counter() - t_init},
                    "content": "Image generation returned no image.",
                }
            )

        try:
            image[0].save(image_path, format="PNG")
        except Exception as err:
            latency = time.perf_counter() - t_init

            with contextlib.suppress(OSError):
                os.unlink(image_path)

            ErrorHandler().register(
                category=ErrorCategory.FILE,
                severity=ErrorSeverity.ERROR,
                code="SAVE_IMAGE_ERROR",
                detail=str(err),
                description="Failed to save image.",
                source="image_gen_tool",
                traceback=traceback.format_exception(err),
            )

            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": latency},
                    "content": "Failed to save image",
                }
            )

        try:
            db.create_document(name=image_name, size=os.path.getsize(image_path), uri=image_path)
        except Exception as err:
            latency = time.perf_counter() - t_init

            with contextlib.suppress(OSError):
                os.unlink(image_path)

            ErrorHandler().register(
                category=ErrorCategory.DATABASE,
                severity=ErrorSeverity.ERROR,
                code="SAVE_DOCUMENT_ERROR",
                detail=str(err),
                description="Failed to register generated image.",
                source="image_gen_tool",
                traceback=traceback.format_exc(),
            )

            return json.dumps(
                {
                    "metadata": {"prompt": prompt, "latency": latency},
                    "content": "Failed to register generated image.",
                }
            )

        return json.dumps(
            {
                "metadata": {
                    "prompt": prompt,
                    "latency": time.perf_counter() - t_init,
                    "attachments": [{"name": image_name}],
                },
                "content": {"image_name": image_name},
            }
        )
