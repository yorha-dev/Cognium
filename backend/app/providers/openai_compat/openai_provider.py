import base64
import concurrent.futures
import io
import json
import logging
import os
import queue
import threading
import traceback
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any, cast, override

import httpx
from config import (
    VISION_IMAGE_CACHE_SIZE,
    VISION_IMAGE_MAX_BYTES,
    VISION_IMAGE_MAX_DIMENSION,
    check_cfg_file,
)
from database import get_documents_by_names
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity

from providers.ai_provider import AIProvider, AIRegistry, ModelResponse

from ..async_loop import get_event_loop_runner
from .schemas import (
    ChatCompletionRequest,
    ProviderCapabilities,
    ProviderConfig,
    ProviderError,
    normalize_tool_call_message,
)

logger = logging.getLogger(__name__)

_vision_image_cache: OrderedDict[tuple[str, int, int], str] = OrderedDict()
_vision_image_cache_lock = threading.Lock()

DEFAULT_PROVIDER_NAME = "openai"
_loop_runner = get_event_loop_runner("openai-compat")


class OpenAICompatibleProvider(AIProvider):
    """Generic provider for OpenAI-compatible Chat Completions servers."""

    model_type = "text"
    local_models = False

    def __init__(self, profile: ProviderConfig | dict[str, Any] | None = None):
        if profile is None:
            profile = check_cfg_file().get("llm_providers", {}).get(DEFAULT_PROVIDER_NAME, {})

        if isinstance(profile, dict):
            profile = ProviderConfig.from_dict(
                {**profile, "name": profile.get("name", DEFAULT_PROVIDER_NAME)}
            )
        elif not isinstance(profile, ProviderConfig):
            raise ValueError("Invalid LLM provider profile")

        self._profile = profile
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return self._profile.name

    @property
    def default_model(self) -> str:
        return self._profile.default_model

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._profile.capabilities

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        headers.update(self._profile.extra_headers)

        api_key_env = self._profile.api_key_env

        if api_key_env:
            api_key = os.getenv(api_key_env, "").strip()

            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        return headers

    def _httpx_timeout(self) -> httpx.Timeout:
        timeout = self._profile.timeout

        return httpx.Timeout(
            timeout,
            connect=min(10.0, timeout),
            read=timeout,
            write=timeout,
            pool=timeout,
        )

    def _create_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=self._httpx_timeout(),
            headers=self._headers(),
            verify=self._profile.verify_ssl,
        )

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = self._create_client()

        return self._client

    def _url(self, path: str) -> str:
        return f"{self._profile.base_url.rstrip('/')}/{path.lstrip('/')}"

    def _run_async(self, coro):
        future = _loop_runner.submit(coro)

        try:
            return future.result(timeout=self._profile.timeout + 5)
        except concurrent.futures.TimeoutError as err:
            future.cancel()
            error = ProviderError(
                "OPENAI_COMPAT_TIMEOUT",
                "Request timed out",
                retryable=True,
            )
            self._register_error(error, str(err) or "Request timed out")
            raise error from err

    @override
    def _load(self, **config) -> None:
        self._model_path = None

    def dispose_model(self) -> None:
        client = self._client
        self._client = None

        if client is not None:
            try:
                _loop_runner.submit(client.aclose()).result(timeout=5)
            except Exception as err:
                logger.debug("Failed to close OpenAI-compatible client: %s", err)

        self._model_path = None
        self._model_name = ""
        self._load_failed = False

    @override
    def load_model(self, model_name: str, **config) -> None:
        model_name = model_name or self._profile.default_model

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
            or ".." in model_name
            or "\\" in model_name
            or any(ord(char) < 32 for char in model_name)
        ):
            raise ValueError("Invalid model name")

        model_name = model_name.strip()

        with self._get_model_lock():
            if self._model_name == model_name and not self._load_failed:
                return

            self._model_name = model_name

            try:
                self._load(**config)
            except Exception:
                self._load_failed = True
                self._model_name = ""
                raise

    def _vision_enabled(self) -> bool:
        capabilities = self._profile.capabilities

        if not capabilities.vision:
            return False

        if not capabilities.vision_models:
            return True

        model_name = self._model_name.lower()

        return any(model_name == candidate.lower() for candidate in capabilities.vision_models)

    @staticmethod
    def _attachment_name(attachment) -> str:
        if isinstance(attachment, dict):
            return str(attachment.get("name", ""))

        return str(attachment)

    def _convert_img_2_base64(self, img_path: str) -> str:
        extension = img_path.rsplit(".", 1)[-1].lower()
        mime_type = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png"}.get(extension)

        if mime_type is None:
            raise ValueError(f"Unsupported image type: {extension}")

        stat = os.stat(img_path)
        cache_key = (os.path.abspath(img_path), stat.st_size, stat.st_mtime_ns)

        with _vision_image_cache_lock:
            cached = _vision_image_cache.get(cache_key)

            if cached is not None:
                _vision_image_cache.move_to_end(cache_key)
                return cached

        try:
            from PIL import Image, ImageOps

            with Image.open(img_path) as image:
                processed = ImageOps.exif_transpose(image)
                needs_resize = (
                    processed.width > VISION_IMAGE_MAX_DIMENSION
                    or processed.height > VISION_IMAGE_MAX_DIMENSION
                    or stat.st_size > VISION_IMAGE_MAX_BYTES
                )

                if needs_resize:
                    processed.thumbnail(
                        (VISION_IMAGE_MAX_DIMENSION, VISION_IMAGE_MAX_DIMENSION),
                        Image.Resampling.LANCZOS,
                    )

                    buffer = io.BytesIO()

                    if mime_type == "jpeg":
                        processed.convert("RGB").save(buffer, format="JPEG", quality=85)
                    else:
                        processed.save(buffer, format="PNG")

                    image_bytes = buffer.getvalue()
                else:
                    with open(img_path, "rb") as img:
                        image_bytes = img.read()
        except OSError as err:
            raise ValueError(f"Failed to process image: {err}") from err

        b64_data = base64.b64encode(image_bytes).decode("utf-8")
        data_url = f"data:image/{mime_type};base64,{b64_data}"

        with _vision_image_cache_lock:
            _vision_image_cache[cache_key] = data_url
            _vision_image_cache.move_to_end(cache_key)

            while len(_vision_image_cache) > VISION_IMAGE_CACHE_SIZE:
                _vision_image_cache.popitem(last=False)

        return data_url

    def format_ctx(self, ctx) -> list:
        messages = []
        vision = self._vision_enabled()
        cfg = check_cfg_file()
        history_images = bool(cfg.get("vision_history_images", False))

        last_user_index = -1

        for index, msg in enumerate(ctx):
            if msg.get("role", "user") == "user":
                last_user_index = index

        image_names: list[str] = []

        if vision:
            for index, msg in enumerate(ctx):
                if not (history_images or index == last_user_index):
                    continue

                for att in msg.get("attachments") or []:
                    att_name = self._attachment_name(att)
                    extension = att_name.rsplit(".", 1)[-1].lower()

                    if extension in ("jpeg", "jpg", "png") and att_name not in image_names:
                        image_names.append(att_name)

        documents = get_documents_by_names(image_names) if image_names else []
        documents_by_name = {document.name: document for document in documents}

        for index, msg in enumerate(ctx):
            atts = msg.get("attachments") or []
            att_names = [self._attachment_name(att) for att in atts]
            att_names = [name for name in att_names if name]
            content = str(msg.get("content") or "")
            att_str = ""
            extra_fields = {}

            for field_name in ("tool_calls", "tool_call_id", "name"):
                if msg.get(field_name):
                    extra_fields[field_name] = msg[field_name]

            if vision:
                image_parts = []
                include_images = history_images or index == last_user_index

                for att_name in att_names:
                    extension = att_name.rsplit(".", 1)[-1].lower()

                    if extension in ("jpeg", "jpg", "png"):
                        att = documents_by_name.get(att_name)

                        if include_images and att and msg.get("role") == "user":
                            image_parts.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": self._convert_img_2_base64(att.uri)},
                                }
                            )
                        else:
                            att_str += f"<attachment>{att_name}</attachment>\n"
                    else:
                        att_str += f"<attachment>{att_name}</attachment>\n"

                text_content = att_str + content
                content_value: Any = (
                    [*image_parts, {"type": "text", "text": text_content}]
                    if image_parts
                    else text_content
                )
                messages.append(
                    {
                        "role": msg.get("role", "user"),
                        "content": content_value,
                        **extra_fields,
                    }
                )
            else:
                if att_names:
                    att_str = "<attachment>\n"
                    att_str += "\n".join(att_names)
                    att_str += "</attachment>\n"

                messages.append(
                    {
                        "role": msg.get("role", "user"),
                        "content": att_str + content,
                        **extra_fields,
                    }
                )

        return messages

    def _build_request(self, messages: list, **config) -> ChatCompletionRequest:
        capabilities = self._profile.capabilities

        try:
            temperature = float(config.get("temp", 0.8))
        except (TypeError, ValueError):
            temperature = 0.8

        try:
            top_p = float(config.get("top_p", 0.95))
        except (TypeError, ValueError):
            top_p = 0.95

        try:
            max_tokens = int(config.get("max_tokens", -1))
        except (TypeError, ValueError):
            max_tokens = -1

        tools = config.get("tools") or []

        if not isinstance(tools, list) or not capabilities.tools:
            tools = []

        tool_choice = config.get("tool_choice")

        if not tools or not capabilities.tool_choice:
            tool_choice = None

        response_format = config.get("response_format")

        if not capabilities.response_format or not isinstance(response_format, dict):
            response_format = None

        return ChatCompletionRequest(
            model=self._model_name,
            messages=messages,
            stream=bool(config.get("stream", True)),
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens if max_tokens > 0 else None,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
        )

    def _register_error(self, error: ProviderError, detail: str) -> None:
        ErrorHandler().register(
            category=ErrorCategory.NETWORK,
            severity=ErrorSeverity.ERROR,
            code=error.code,
            detail=detail,
            description="OpenAI-compatible inference request failed.",
            source=f"openai_compat:{self.name}",
            traceback=traceback.format_exc(),
        )

    async def _ensure_success(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return

        detail = f"HTTP {response.status_code}"

        try:
            await response.aread()
            body = response.json()

            if isinstance(body, dict):
                error = body.get("error")

                if isinstance(error, dict) and isinstance(error.get("message"), str):
                    detail = f"HTTP {response.status_code}: {error['message'][:500]}"
        except (ValueError, AttributeError, httpx.HTTPError):
            pass

        error = ProviderError(
            "OPENAI_COMPAT_HTTP_ERROR",
            detail,
            status_code=response.status_code,
            retryable=response.status_code >= 500 or response.status_code == 429,
        )
        self._register_error(error, detail)

        raise error

    def _parse_message(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            error = ProviderError(
                "OPENAI_COMPAT_INVALID_RESPONSE",
                "Response is not a JSON object",
            )
            self._register_error(error, error.message)
            raise error

        choices = body.get("choices")

        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            error = ProviderError(
                "OPENAI_COMPAT_INVALID_RESPONSE",
                "Response has no choices",
            )
            self._register_error(error, error.message)
            raise error

        message = choices[0].get("message")

        if not isinstance(message, dict):
            error = ProviderError(
                "OPENAI_COMPAT_INVALID_RESPONSE",
                "Response choice has no message",
            )
            self._register_error(error, error.message)
            raise error

        return normalize_tool_call_message(message)

    async def _chat_completion(self, request: ChatCompletionRequest) -> ModelResponse:
        client = await self._get_client()
        payload = request.to_payload(self._profile.capabilities, self._profile.extra_body)

        try:
            response = await client.post(self._url("chat/completions"), json=payload)
        except httpx.TimeoutException as err:
            error = ProviderError(
                "OPENAI_COMPAT_TIMEOUT",
                "Request timed out",
                retryable=True,
            )
            self._register_error(error, str(err))
            raise error from err
        except httpx.HTTPError as err:
            error = ProviderError(
                "OPENAI_COMPAT_CONNECTION_ERROR",
                "Connection failed",
            )
            self._register_error(error, str(err))
            raise error from err

        await self._ensure_success(response)

        try:
            body = response.json()
        except ValueError as err:
            error = ProviderError(
                "OPENAI_COMPAT_INVALID_RESPONSE",
                "Response is not valid JSON",
            )
            self._register_error(error, str(err))
            raise error from err

        return ModelResponse(content_type="text", content=self._parse_message(body))

    async def _stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[ModelResponse]:
        client = await self._get_client()
        payload = request.to_payload(self._profile.capabilities, self._profile.extra_body)
        payload["stream"] = True

        try:
            async with client.stream(
                "POST",
                self._url("chat/completions"),
                json=payload,
            ) as response:
                await self._ensure_success(response)

                async for line in response.aiter_lines():
                    line = line.strip()

                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue

                    data = line[len("data:") :].strip()

                    if data == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue

                    if not isinstance(chunk, dict):
                        continue

                    choices = chunk.get("choices")

                    if not isinstance(choices, list) or not choices:
                        continue

                    choice = choices[0]

                    if not isinstance(choice, dict):
                        continue

                    delta = choice.get("delta")

                    if not isinstance(delta, dict):
                        delta = {}

                    metadata: dict[str, Any] = {"finish_reason": choice.get("finish_reason")}

                    if delta.get("tool_calls") is not None:
                        metadata["tool_calls"] = delta["tool_calls"]

                    yield ModelResponse(
                        content_type="text",
                        content=delta.get("content"),
                        metadata=metadata,
                    )
        except httpx.TimeoutException as err:
            error = ProviderError(
                "OPENAI_COMPAT_TIMEOUT",
                "Request timed out",
                retryable=True,
            )
            self._register_error(error, str(err))
            raise error from err
        except httpx.HTTPError as err:
            error = ProviderError(
                "OPENAI_COMPAT_CONNECTION_ERROR",
                "Connection failed",
            )
            self._register_error(error, str(err))
            raise error from err

    def _stream_response(self, request: ChatCompletionRequest):
        chunks: queue.Queue[Any] = queue.Queue()
        done = object()

        async def pump():
            try:
                async for chunk in self._stream_chat(request):
                    chunks.put(chunk)
            except Exception as err:
                chunks.put(err)
            finally:
                chunks.put(done)

        future = _loop_runner.submit(pump())

        def iterate():
            try:
                while True:
                    item = chunks.get()

                    if item is done:
                        break

                    if isinstance(item, BaseException):
                        raise item

                    yield item
            finally:
                if not future.done():
                    future.cancel()

        return iterate()

    @override
    def generate(self, model_name, **config):
        self.load_model(model_name, **config)

        messages = self.format_ctx(config.get("messages", []))
        request_config = {key: value for key, value in config.items() if key != "messages"}
        request = self._build_request(messages, **request_config)

        if request.stream and self._profile.capabilities.streaming:
            return self._stream_response(request)

        if request.stream:
            non_stream = replace(request, stream=False)
            response = self._run_async(self._chat_completion(non_stream))

            def single_response():
                content = response.content

                if isinstance(content, dict):
                    content = content.get("content") or ""

                yield ModelResponse(
                    content_type="text",
                    content=content or "",
                    metadata={"finish_reason": "stop"},
                )

            return single_response()

        return self._run_async(self._chat_completion(replace(request, stream=False)))

    async def _list_models_remote(self) -> list[str]:
        client = await self._get_client()

        try:
            response = await client.get(self._url("models"))
        except httpx.TimeoutException as err:
            error = ProviderError(
                "OPENAI_COMPAT_TIMEOUT",
                "Request timed out",
                retryable=True,
            )
            self._register_error(error, str(err))
            raise error from err
        except httpx.HTTPError as err:
            error = ProviderError(
                "OPENAI_COMPAT_CONNECTION_ERROR",
                "Connection failed",
            )
            self._register_error(error, str(err))
            raise error from err

        await self._ensure_success(response)

        try:
            body = response.json()
        except ValueError:
            return []

        if not isinstance(body, dict):
            return []

        data = body.get("data")

        if not isinstance(data, list):
            return []

        return sorted(
            {
                item["id"].strip()
                for item in data
                if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()
            }
        )

    def list_models(self, **config) -> list[str]:
        if self._profile.models:
            return list(self._profile.models)

        if not self._profile.capabilities.list_models:
            return []

        try:
            return cast(list[str], self._run_async(self._list_models_remote()))
        except ProviderError:
            return []
        except concurrent.futures.TimeoutError:
            return []


def register_openai_compatible_providers(registry: AIRegistry | None = None) -> None:
    """Register every configured OpenAI-compatible profile in the AI registry."""
    registry = registry if registry is not None else AIRegistry()

    for name in list(registry.providers):
        provider = registry.get(name)

        if isinstance(provider, OpenAICompatibleProvider):
            registry.unregister(name)
            provider.dispose_model()

    cfg = check_cfg_file()
    profiles = cfg.get("llm_providers", {})

    if not isinstance(profiles, dict):
        return

    for name, raw_profile in profiles.items():
        if not isinstance(name, str) or not isinstance(raw_profile, dict):
            logger.warning("Skipping invalid LLM provider profile %r", name)
            continue

        try:
            profile = ProviderConfig.from_dict({**raw_profile, "name": name})
        except ValueError as err:
            logger.warning("Skipping invalid LLM provider profile %r: %s", name, err)
            continue

        existing = registry.get(profile.name)

        if existing is not None and not isinstance(existing, OpenAICompatibleProvider):
            logger.warning("LLM provider name %r is reserved by another provider", profile.name)
            continue

        registry.register(OpenAICompatibleProvider(profile))


OpenAICompatProvider = OpenAICompatibleProvider
