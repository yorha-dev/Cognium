import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

import backend.app.providers.openai_compat.openai_provider as openai_module
from backend.app.providers.openai_compat.openai_provider import OpenAICompatProvider


@pytest.fixture
def provider():
    OpenAICompatProvider._instance = None
    instance = OpenAICompatProvider()

    yield instance

    instance.dispose_model()
    OpenAICompatProvider._instance = None


@pytest.fixture(autouse=True)
def clear_image_cache():
    openai_module._vision_image_cache.clear()
    yield
    openai_module._vision_image_cache.clear()


def install_client(monkeypatch, handler):
    def client_factory(self, timeout, headers):
        return httpx.Client(
            transport=httpx.MockTransport(handler),
            timeout=timeout,
            headers=headers,
        )

    monkeypatch.setattr(OpenAICompatProvider, "_create_client", client_factory)


def test_name_and_model_type():
    provider = OpenAICompatProvider()

    assert provider.name == "openai"
    assert provider.model_type == "text"
    assert provider.local_models is False


def test_load_creates_client_and_detects_vision(provider, monkeypatch):
    install_client(monkeypatch, lambda request: httpx.Response(200, json={}))

    provider.load_model(
        "gpt-4o-mini",
        openai_base_url="https://example.test/v1",
        openai_timeout=12,
    )

    assert isinstance(provider._model, httpx.Client)
    assert provider._base_url_value == "https://example.test/v1"
    assert provider._supports_vision is True

    provider.dispose_model()
    provider.load_model(
        "text-only-model",
        openai_base_url="https://example.test/v1",
        openai_vision_models="",
    )

    assert provider._supports_vision is False


def test_base_url_rejects_invalid_values(provider):
    with pytest.raises(ValueError, match="HTTP"):
        provider._client_settings({"openai_base_url": "ftp://example.test"})

    with pytest.raises(ValueError, match="credentials"):
        provider._client_settings({"openai_base_url": "https://user:pass@example.test"})


def test_generate_non_stream_returns_message_dict(provider, monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Hello"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    install_client(monkeypatch, handler)

    with patch.object(openai_module, "get_documents_by_names", return_value=[]):
        result = provider.generate(
            "gpt-4o",
            messages=[{"role": "user", "content": "Hi"}],
            stream=False,
            temp=0.7,
            top_p=0.9,
            max_tokens=123,
            tools=[{"type": "function", "function": {"name": "rag"}}],
            tool_choice="auto",
            response_format={"type": "json_object"},
            openai_base_url="https://example.test/v1",
        )

    assert result.content == {"role": "assistant", "content": "Hello"}

    payload = json.loads(requests[0].content)

    assert requests[0].url.path == "/v1/chat/completions"
    assert payload["model"] == "gpt-4o"
    assert payload["temperature"] == 0.7
    assert payload["top_p"] == 0.9
    assert payload["max_tokens"] == 123
    assert payload["stream"] is False
    assert payload["tools"][0]["function"]["name"] == "rag"
    assert payload["tool_choice"] == "auto"
    assert payload["response_format"] == {"type": "json_object"}


def test_generate_stream_parses_sse(provider, monkeypatch):
    body = "\n".join(
        [
            'data: {"choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
            "data: [DONE]",
            "",
        ]
    )

    install_client(monkeypatch, lambda request: httpx.Response(200, text=body))

    with patch.object(openai_module, "get_documents_by_names", return_value=[]):
        stream = provider.generate(
            "gpt-4o",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
            openai_base_url="https://example.test/v1",
        )
        chunks = list(stream)

    assert [chunk.content for chunk in chunks] == ["Hel", "lo", None]
    assert chunks[-1].metadata["finish_reason"] == "stop"


def test_generate_registers_http_error_without_leaking_key(provider, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-key")

    def handler(request):
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    install_client(monkeypatch, handler)

    with (
        patch.object(openai_module, "get_documents_by_names", return_value=[]),
        patch.object(openai_module, "ErrorHandler") as error_handler,
        pytest.raises(RuntimeError, match="HTTP 429"),
    ):
        provider.generate(
            "gpt-4o",
            messages=[{"role": "user", "content": "Hi"}],
            stream=False,
            openai_base_url="https://example.test/v1",
        )

    error_handler.return_value.register.assert_called_once()
    kwargs = error_handler.return_value.register.call_args.kwargs

    assert kwargs["code"] == "OPENAI_REQUEST_ERROR"
    assert "secret-key" not in kwargs["detail"]
    assert "rate limited" in kwargs["detail"]


def test_format_ctx_uses_image_parts_when_vision_supported(provider):
    provider._supports_vision = True
    documents = [SimpleNamespace(name="photo.png", uri="/tmp/photo.png")]

    ctx = [
        {
            "role": "user",
            "content": "describe",
            "attachments": [{"name": "photo.png"}],
        }
    ]

    with (
        patch.object(
            openai_module,
            "check_cfg_file",
            return_value={"vision_history_images": False},
        ),
        patch.object(openai_module, "get_documents_by_names", return_value=documents),
        patch.object(
            provider,
            "_convert_img_2_base64",
            return_value="data:image/png;base64:abc",
        ) as convert,
    ):
        messages = provider.format_ctx(ctx)

    convert.assert_called_once_with("/tmp/photo.png")
    assert messages[0]["content"][0]["type"] == "image_url"
    assert messages[0]["content"][1]["text"] == "describe"


def test_format_ctx_falls_back_to_attachment_tags(provider):
    provider._supports_vision = False

    with (
        patch.object(
            openai_module,
            "check_cfg_file",
            return_value={"vision_history_images": False},
        ),
        patch.object(openai_module, "get_documents_by_names", return_value=[]),
    ):
        messages = provider.format_ctx(
            [
                {
                    "role": "user",
                    "content": "read",
                    "attachments": [{"name": "notes.txt"}],
                }
            ]
        )

    assert messages[0]["content"] == "<attachment>\nnotes.txt</attachment>\nread"


def test_list_models_parses_ids(provider, monkeypatch):
    def handler(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "zephyr"},
                    {"id": "alpha"},
                    {"id": 42},
                ]
            },
        )

    install_client(monkeypatch, handler)

    models = provider.list_models(openai_base_url="https://example.test/v1")

    assert models == ["alpha", "zephyr"]


def test_model_name_allows_vendor_prefix_but_rejects_traversal(provider):
    provider.load_model("vendor/model", openai_base_url="https://example.test/v1")

    assert provider.model_name == "vendor/model"

    with pytest.raises(ValueError, match="Invalid model name"):
        provider.load_model("../model")
