import base64
import io
import json
import os
import threading
import traceback
from collections import OrderedDict
from typing import Any, override
from urllib.parse import urlparse

import httpx
from config import (
    VISION_IMAGE_CACHE_SIZE,
    VISION_IMAGE_MAX_BYTES,
    VISION_IMAGE_MAX_DIMENSION,
    check_cfg_file,
)
from database import get_documents_by_names
from error_handler import ErrorCategory, ErrorHandler, ErrorSeverity

from providers.ai_provider import AIProvider, ModelResponse

_vision_image_cache: OrderedDict[tuple[str, int, int], str] = OrderedDict()
_vision_image_cache_lock = threading.Lock()

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
API_KEY_ENV_VARS = ("COGNIUM_OPENAI_API_KEY", "OPENAI_API_KEY")

_VISION_MARKERS = (
    "gpt-4o",
    "gpt-4.1",
    "gpt-4.5",
    "gpt-5",
    "chatgpt-4o",
    "gpt-4-vision",
    "gpt-4-turbo",
    "omni",
    "vision",
    "-vl",
    "vl-",
    "llava",
    "claude-3",
    "gemini",
)


class OpenAICompatProvider(AIProvider):
    """Inference provider for OpenAI-compatible Chat Completions APIs."""

    _instance = None
    _supports_vision = False
    _base_url_value = DEFAULT_OPENAI_BASE_URL

    model_type = "text"
    local_models = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def __init__(self):
        if not getattr(self, "_initialized", False):
            self._supports_vision = False
            self._initialized = True

    @property
    def name(self) -> str:
        return "openai"

    @staticmethod
    def _api_key() -> str:
        for env_name in API_KEY_ENV_VARS:
            value = os.getenv(env_name)

            if isinstance(value, str) and value.strip():
                return value.strip()

        return ""

    @classmethod
    def _client_settings(cls, config: dict | None = None) -> tuple[str, float, dict[str, str]]:
        cfg = check_cfg_file()
        source = {**cfg, **(config or {})}

        base_url = source.get("openai_base_url") or DEFAULT_OPENAI_BASE_URL

        if not isinstance(base_url, str) or not base_url.strip():
            base_url = DEFAULT_OPENAI_BASE_URL

        base_url = base_url.strip().rstrip("/")
        parsed = urlparse(base_url)

        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("openai_base_url must be an HTTP(S) URL")

        if parsed.username or parsed.password:
            raise ValueError("openai_base_url must not contain credentials")

        try:
            timeout = float(source.get("openai_timeout", 300.0))
        except (TypeError, ValueError):
            timeout = 300.0

        timeout = max(1.0, min(timeout, 3600.0))

        headers = {"Accept": "application/json"}
        api_key = cls._api_key()

        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        return base_url, timeout, headers

    def _create_client(self, timeout: float, headers: dict[str, str]) -> httpx.Client:
        return httpx.Client(timeout=timeout, headers=headers)

    @override
    def _load(self, **config) -> None:
        base_url, timeout, headers = self._client_settings(config)

        self._model_path = None
        self._base_url_value = base_url
        self._supports_vision = self._detect_vision(self._model_name, config)
        self._model = self._create_client(timeout, headers)

    def dispose_model(self) -> None:
        client = self._model
        self._model = None

        if isinstance(client, httpx.Client):
            client.close()

        self._supports_vision = False
        self._base_url_value = DEFAULT_OPENAI_BASE_URL
        self._model_path = None
        self._model_name = ""
        self._load_failed = False

    @override
    def load_model(self, model_name: str, **config) -> None:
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

            self.dispose_model()
            self._model_name = model_name

            try:
                self._load(**config)
            except Exception:
                self._load_failed = True
                self.dispose_model()
                raise

    @classmethod
    def _detect_vision(cls, model_name: str, config: dict | None = None) -> bool:
        cfg = check_cfg_file()
        source = {**cfg, **(config or {})}
        configured = source.get("openai_vision_models", "")

        if isinstance(configured, str) and configured.strip():
            selected = {item.strip().lower() for item in configured.split(",") if item.strip()}
            normalized = model_name.lower()

            return any(normalized == item or normalized.startswith(f"{item}-") for item in selected)

        normalized = model_name.lower()

        return any(marker in normalized for marker in _VISION_MARKERS)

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
        vision = self._supports_vision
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

        documents = get_documents_by_names(image_names)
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
                message = {"role": msg.get("role", "user"), "content": [], **extra_fields}
                include_images = history_images or index == last_user_index

                for att_name in att_names:
                    extension = att_name.rsplit(".", 1)[-1].lower()

                    if extension in ("jpeg", "jpg", "png"):
                        att = documents_by_name.get(att_name)

                        if include_images and att and msg.get("role") == "user":
                            message["content"].append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": self._convert_img_2_base64(att.uri)},
                                }
                            )
                        else:
                            att_str += f"<attachment>{att_name}</attachment>\n"
                    else:
                        att_str += f"<attachment>{att_name}</attachment>\n"

                message["content"].append({"type": "text", "text": att_str + content})
                messages.append(message)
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

    def _payload(self, messages: list, **config) -> dict:
        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
            "temperature": config.get("temp", 0.8),
            "top_p": config.get("top_p", 0.95),
            "stream": bool(config.get("stream", True)),
        }

        tools = config.get("tools") or []

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = config.get("tool_choice") or "auto"

        response_format = config.get("response_format")

        if response_format:
            payload["response_format"] = response_format

        try:
            max_tokens = int(config.get("max_tokens", -1))
        except (TypeError, ValueError):
            max_tokens = -1

        if max_tokens > 0:
            payload["max_tokens"] = max_tokens

        return payload

    def _register_request_error(self, detail: str, err: Exception | None = None) -> None:
        ErrorHandler().register(
            category=ErrorCategory.NETWORK,
            severity=ErrorSeverity.ERROR,
            code="OPENAI_REQUEST_ERROR",
            detail=detail,
            description="OpenAI-compatible request failed.",
            source="openai_compat_provider",
            traceback=traceback.format_exception(err) if err is not None else "",
        )

    def _ensure_success(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return

        detail = f"HTTP {response.status_code}"

        try:
            body = response.json()

            if isinstance(body, dict):
                error = body.get("error")

                if isinstance(error, dict) and isinstance(error.get("message"), str):
                    detail = f"HTTP {response.status_code}: {error['message'][:500]}"
        except (ValueError, AttributeError):
            pass

        self._register_request_error(detail)
        raise RuntimeError(f"OpenAI-compatible request failed with HTTP {response.status_code}")

    def _stream_generator(self, stream):
        for line in stream:
            line = line.strip()

            if not line or line.startswith(":"):
                continue

            if not line.startswith("data:"):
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

            delta = choice.get("delta") or {}

            yield ModelResponse(
                content_type="text",
                metadata={"finish_reason": choice.get("finish_reason")},
                content=delta.get("content"),
            )

    def _generate_stream(self, messages: list, **config):
        with self._get_model_lock():
            client = self._model

            if not isinstance(client, httpx.Client):
                raise RuntimeError("Model not loaded")

            payload = self._payload(messages, **config)
            payload["stream"] = True

            try:
                with client.stream(
                    "POST",
                    f"{self._base_url()}/chat/completions",
                    json=payload,
                ) as response:
                    self._ensure_success(response)
                    yield from self._stream_generator(response.iter_lines())
            except httpx.HTTPError as err:
                self._register_request_error(str(err), err)
                raise RuntimeError("OpenAI-compatible request failed.") from err

    def _base_url(self) -> str:
        return self._base_url_value.rstrip("/")

    @override
    def generate(self, model_name, **config):
        self.load_model(model_name, **config)

        messages = self.format_ctx(config.get("messages", []))
        streaming = config.get("stream", True)
        request_config = {key: value for key, value in config.items() if key != "messages"}

        if streaming:
            return self._generate_stream(messages, **request_config)

        with self._get_model_lock():
            client = self._model

            if not isinstance(client, httpx.Client):
                raise RuntimeError("Model not loaded")

            payload = self._payload(messages, **request_config)
            payload["stream"] = False

            try:
                response = client.post(
                    f"{self._base_url()}/chat/completions",
                    json=payload,
                )
            except httpx.HTTPError as err:
                self._register_request_error(str(err), err)
                raise RuntimeError("OpenAI-compatible request failed.") from err

        self._ensure_success(response)

        try:
            body = response.json()
        except ValueError as err:
            self._register_request_error("Invalid JSON response", err)
            raise RuntimeError("OpenAI-compatible response is not valid JSON.") from err

        if not isinstance(body, dict):
            self._register_request_error("Response is not a JSON object")
            raise RuntimeError("OpenAI-compatible response is not a JSON object.")

        choices = body.get("choices")

        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            self._register_request_error("Response has no choices")
            raise RuntimeError("OpenAI-compatible response has no choices.")

        message = choices[0].get("message")

        if not isinstance(message, dict):
            self._register_request_error("Response choice has no message")
            raise RuntimeError("OpenAI-compatible response has no message.")

        return ModelResponse(content_type="text", content=message)

    def list_models(self, **config) -> list[str]:
        base_url, timeout, headers = self._client_settings(config)

        try:
            with self._create_client(timeout, headers) as client:
                response = client.get(f"{base_url}/models")
        except httpx.HTTPError as err:
            self._register_request_error(str(err), err)
            return []

        self._ensure_success(response)

        try:
            body = response.json()
        except ValueError:
            return []

        if not isinstance(body, dict):
            return []

        data = body.get("data")

        if not isinstance(data, list):
            return []

        models = [
            item["id"]
            for item in data
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip()
        ]

        return sorted(models)
