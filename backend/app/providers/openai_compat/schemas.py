import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

PROVIDER_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
PROTECTED_PAYLOAD_KEYS = frozenset(
    {
        "model",
        "messages",
        "stream",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "tools",
        "tool_choice",
        "response_format",
    }
)


@dataclass
class ProviderCapabilities:
    streaming: bool = True
    tools: bool = True
    tool_choice: bool = True
    vision: bool = False
    vision_models: tuple[str, ...] = ()
    response_format: bool = False
    max_completion_tokens: bool = False
    list_models: bool = True

    @classmethod
    def from_dict(cls, value: Any) -> "ProviderCapabilities":
        if not isinstance(value, dict):
            value = {}

        def boolean(key: str, default: bool) -> bool:
            candidate = value.get(key, default)
            return candidate if isinstance(candidate, bool) else default

        vision_models = value.get("vision_models", ())

        if not isinstance(vision_models, list):
            vision_models = ()

        return cls(
            streaming=boolean("streaming", True),
            tools=boolean("tools", True),
            tool_choice=boolean("tool_choice", True),
            vision=boolean("vision", False),
            vision_models=tuple(
                model.strip() for model in vision_models if isinstance(model, str) and model.strip()
            ),
            response_format=boolean("response_format", False),
            max_completion_tokens=boolean("max_completion_tokens", False),
            list_models=boolean("list_models", True),
        )


@dataclass
class ProviderConfig:
    name: str
    base_url: str
    api_key_env: str = ""
    timeout: float = 300.0
    model: str = ""
    models: tuple[str, ...] = ()
    capabilities: ProviderCapabilities = field(default_factory=ProviderCapabilities)
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)
    verify_ssl: bool = True

    @classmethod
    def from_dict(cls, value: Any) -> "ProviderConfig":
        if not isinstance(value, dict):
            raise ValueError("LLM provider profile must be an object")

        name = value.get("name", "")

        if not isinstance(name, str) or not PROVIDER_NAME_PATTERN.fullmatch(name):
            raise ValueError("Invalid LLM provider name")

        base_url = value.get("base_url", "")

        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("LLM provider base_url is required")

        base_url = base_url.strip().rstrip("/")
        parsed = urlparse(base_url)

        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("LLM provider base_url must be an HTTP(S) URL")

        if parsed.username or parsed.password:
            raise ValueError("LLM provider base_url must not contain credentials")

        try:
            timeout = float(value.get("timeout", 300.0))
        except (TypeError, ValueError):
            timeout = 300.0

        if timeout <= 0:
            timeout = 300.0

        api_key_env = value.get("api_key_env", "")
        model = value.get("model", "")
        models = value.get("models", [])
        extra_headers = value.get("extra_headers", {})
        extra_body = value.get("extra_body", {})

        return cls(
            name=name,
            base_url=base_url,
            api_key_env=api_key_env if isinstance(api_key_env, str) else "",
            timeout=max(1.0, min(timeout, 3600.0)),
            model=model.strip() if isinstance(model, str) else "",
            models=tuple(item.strip() for item in models if isinstance(item, str) and item.strip())
            if isinstance(models, list)
            else (),
            capabilities=ProviderCapabilities.from_dict(value.get("capabilities")),
            extra_headers={
                str(key): str(item)
                for key, item in extra_headers.items()
                if isinstance(key, str) and isinstance(item, str)
            }
            if isinstance(extra_headers, dict)
            else {},
            extra_body=extra_body if isinstance(extra_body, dict) else {},
            verify_ssl=bool(value.get("verify_ssl", True)),
        )

    @property
    def default_model(self) -> str:
        return self.model


@dataclass
class ChatCompletionRequest:
    model: str
    messages: list[dict[str, Any]]
    stream: bool = True
    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_choice: Any = None
    response_format: dict[str, Any] | None = None

    def to_payload(
        self,
        capabilities: ProviderCapabilities,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            key: value
            for key, value in (extra_body or {}).items()
            if key not in PROTECTED_PAYLOAD_KEYS
        }

        payload.update(
            {
                "model": self.model,
                "messages": self.messages,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "stream": self.stream,
            }
        )

        if self.max_tokens is not None and self.max_tokens > 0:
            key = "max_completion_tokens" if capabilities.max_completion_tokens else "max_tokens"
            payload[key] = self.max_tokens

        if self.tools and capabilities.tools:
            payload["tools"] = self.tools

            if self.tool_choice is not None and capabilities.tool_choice:
                payload["tool_choice"] = self.tool_choice

        if self.response_format is not None and capabilities.response_format:
            payload["response_format"] = self.response_format

        return payload


class ProviderError(RuntimeError):
    """Normalized inference-provider failure."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable


def normalize_tool_call_message(message: dict[str, Any]) -> dict[str, Any]:
    """Adapt native OpenAI tool calls to Cognium's JSON decision protocol."""
    content = message.get("content")

    if content is not None and not (isinstance(content, str) and not content.strip()):
        return message

    tool_calls = message.get("tool_calls")

    if not isinstance(tool_calls, list) or not tool_calls:
        return message

    first = tool_calls[0]

    if not isinstance(first, dict):
        return message

    function = first.get("function")

    if not isinstance(function, dict):
        return message

    name = function.get("name")

    if not isinstance(name, str) or not name:
        return message

    arguments = function.get("arguments", {})

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = {}

    if not isinstance(arguments, dict):
        arguments = {}

    normalized = dict(message)
    normalized["content"] = json.dumps(
        {"tool_name": name, "parameters": arguments},
        ensure_ascii=False,
    )

    return normalized
