import asyncio
import concurrent.futures
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

import backend.app.providers.openai_compat.openai_provider as openai_module
from backend.app.providers.openai_compat.openai_provider import (
    OpenAICompatibleProvider,
    register_openai_compatible_providers,
)


def make_profile(**overrides):
    profile = {
        "name": "test-provider",
        "base_url": "https://example.test/v1",
        "api_key_env": "",
        "timeout": 2.0,
        "model": "",
        "models": [],
        "capabilities": {
            "streaming": True,
            "tools": True,
            "tool_choice": True,
            "vision": False,
            "vision_models": [],
            "response_format": True,
            "max_completion_tokens": False,
            "list_models": True,
        },
        "extra_headers": {},
        "extra_body": {},
        "verify_ssl": True,
    }
    profile.update(overrides)

    return profile


@pytest.fixture
def provider():
    instance = OpenAICompatibleProvider(make_profile())

    yield instance

    instance.dispose_model()


@pytest.fixture(autouse=True)
def clear_image_cache():
    openai_module._vision_image_cache.clear()
    yield
    openai_module._vision_image_cache.clear()


def install_client(monkeypatch, handler):
    def client_factory(self):
        return httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            timeout=self._httpx_timeout(),
            headers=self._headers(),
            verify=self._profile.verify_ssl,
        )

    monkeypatch.setattr(OpenAICompatibleProvider, "_create_client", client_factory)


def test_metadata_and_default_model():
    provider = OpenAICompatibleProvider(make_profile(model="local-model"))

    assert provider.name == "test-provider"
    assert provider.model_type == "text"
    assert provider.local_models is False
    assert provider.default_model == "local-model"


def test_invalid_profile_is_rejected():
    with pytest.raises(ValueError, match="base_url"):
        OpenAICompatibleProvider(make_profile(base_url="ftp://example.test"))

    with pytest.raises(ValueError, match="credentials"):
        OpenAICompatibleProvider(make_profile(base_url="https://user:pass@example.test"))

    with pytest.raises(ValueError, match="api_key_env"):
        OpenAICompatibleProvider(make_profile(api_key_env="DB_PASSWORD"))

    with pytest.raises(ValueError, match="api_key_env"):
        OpenAICompatibleProvider(make_profile(api_key_env="AWS_SECRET_ACCESS_KEY"))


def test_generate_non_stream_normalizes_message(provider, monkeypatch):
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


def test_extra_body_cannot_override_core_payload_fields(provider, monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
        )

    install_client(monkeypatch, handler)
    provider._profile.extra_body = {"stream": False, "keep_alive": "5m"}

    with patch.object(openai_module, "get_documents_by_names", return_value=[]):
        provider.generate(
            "gpt-4o",
            messages=[{"role": "user", "content": "Hi"}],
            stream=False,
        )

    payload = json.loads(requests[0].content)

    assert payload["stream"] is False
    assert payload["keep_alive"] == "5m"


def test_generate_normalizes_native_tool_call(provider, monkeypatch):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "rag",
                                        "arguments": '{"query": "x"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        )

    install_client(monkeypatch, handler)

    with patch.object(openai_module, "get_documents_by_names", return_value=[]):
        result = provider.generate(
            "gpt-4o",
            messages=[{"role": "user", "content": "Search"}],
            stream=False,
            tools=[{"type": "function", "function": {"name": "rag"}}],
        )

    decision = json.loads(result.content["content"])

    assert decision == {"tool_name": "rag", "parameters": {"query": "x"}}


def test_generate_normalizes_native_tool_call_with_empty_content(provider, monkeypatch):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "rag",
                                        "arguments": '{"query": "x"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        )

    install_client(monkeypatch, handler)

    with patch.object(openai_module, "get_documents_by_names", return_value=[]):
        result = provider.generate(
            "gpt-4o",
            messages=[{"role": "user", "content": "Search"}],
            stream=False,
            tools=[{"type": "function", "function": {"name": "rag"}}],
        )

    decision = json.loads(result.content["content"])

    assert decision == {"tool_name": "rag", "parameters": {"query": "x"}}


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
        )
        chunks = list(stream)

    assert [chunk.content for chunk in chunks] == ["Hel", "lo", None]
    assert chunks[-1].metadata["finish_reason"] == "stop"


def test_generate_stream_ignores_invalid_delta_shape(provider, monkeypatch):
    body = "\n".join(
        [
            'data: {"choices":[{"delta":"bad","finish_reason":null}]}',
            'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
            "data: [DONE]",
            "",
        ]
    )

    install_client(monkeypatch, lambda request: httpx.Response(200, text=body))

    with patch.object(openai_module, "get_documents_by_names", return_value=[]):
        chunks = list(
            provider.generate(
                "gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )

    assert [chunk.content for chunk in chunks] == [None, "ok"]
    assert chunks[-1].metadata["finish_reason"] == "stop"


def test_generate_timeout_is_normalized(provider, monkeypatch):
    class SlowTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            timeout = request.extensions.get("timeout", {}).get("read")

            try:
                async with asyncio.timeout(timeout):
                    await asyncio.sleep(0.2)
            except TimeoutError as err:
                raise httpx.ReadTimeout("Request timed out", request=request) from err

            return httpx.Response(200, json={"choices": []})

    def client_factory(self):
        return httpx.AsyncClient(
            transport=SlowTransport(),
            timeout=self._httpx_timeout(),
            headers=self._headers(),
        )

    monkeypatch.setattr(OpenAICompatibleProvider, "_create_client", client_factory)
    monkeypatch.setattr(provider._profile, "timeout", 0.01)

    with (
        patch.object(openai_module, "get_documents_by_names", return_value=[]),
        patch.object(openai_module, "ErrorHandler") as error_handler,
        pytest.raises(RuntimeError),
    ):
        provider.generate(
            "gpt-4o",
            messages=[{"role": "user", "content": "Hi"}],
            stream=False,
        )

    kwargs = error_handler.return_value.register.call_args.kwargs

    assert kwargs["code"] == "OPENAI_COMPAT_TIMEOUT"
    assert kwargs["source"] == "openai_compat:test-provider"


def test_run_async_timeout_is_normalized_and_cancels_future(provider):
    future = MagicMock()
    future.result.side_effect = concurrent.futures.TimeoutError
    submitted = []

    async def noop():
        return None

    def fake_submit(coro):
        submitted.append(coro)
        coro.close()
        return future

    with (
        patch.object(openai_module._loop_runner, "submit", side_effect=fake_submit),
        patch.object(openai_module, "ErrorHandler") as error_handler,
        pytest.raises(RuntimeError, match="Request timed out") as exc,
    ):
        provider._run_async(noop())

    future.cancel.assert_called_once()
    assert submitted
    assert exc.value.code == "OPENAI_COMPAT_TIMEOUT"
    assert error_handler.return_value.register.call_args.kwargs["code"] == "OPENAI_COMPAT_TIMEOUT"


def test_generate_registers_http_error_without_leaking_key(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_KEY", "secret-key")
    provider = OpenAICompatibleProvider(make_profile(api_key_env="TEST_OPENAI_KEY"))

    def handler(request):
        assert request.headers["Authorization"] == "Bearer secret-key"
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
        )

    provider.dispose_model()
    kwargs = error_handler.return_value.register.call_args.kwargs

    assert kwargs["code"] == "OPENAI_COMPAT_HTTP_ERROR"
    assert "secret-key" not in kwargs["detail"]
    assert "rate limited" in kwargs["detail"]


def test_capabilities_strip_unsupported_request_fields(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
        )

    install_client(monkeypatch, handler)

    profile = make_profile(
        capabilities={
            "streaming": True,
            "tools": False,
            "tool_choice": False,
            "vision": False,
            "vision_models": [],
            "response_format": False,
            "max_completion_tokens": True,
            "list_models": True,
        }
    )
    provider = OpenAICompatibleProvider(profile)

    with (
        patch.object(openai_module, "get_documents_by_names", return_value=[]),
    ):
        provider.generate(
            "gpt-4o",
            messages=[{"role": "user", "content": "Hi"}],
            stream=False,
            max_tokens=64,
            tools=[{"type": "function", "function": {"name": "rag"}}],
            tool_choice="auto",
            response_format={"type": "json_object"},
        )

    payload = json.loads(requests[0].content)

    assert "tools" not in payload
    assert "tool_choice" not in payload
    assert "response_format" not in payload
    assert payload["max_completion_tokens"] == 64


def test_streaming_fallback_uses_non_stream_when_unsupported(monkeypatch):
    def handler(request):
        payload = json.loads(request.content)
        assert payload["stream"] is False
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Done"}}]},
        )

    install_client(monkeypatch, handler)

    profile = make_profile(
        capabilities={
            "streaming": False,
            "tools": True,
            "tool_choice": True,
            "vision": False,
            "vision_models": [],
            "response_format": True,
            "max_completion_tokens": False,
            "list_models": True,
        }
    )
    provider = OpenAICompatibleProvider(profile)

    with patch.object(openai_module, "get_documents_by_names", return_value=[]):
        chunks = list(
            provider.generate(
                "gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
                stream=True,
            )
        )

    assert [chunk.content for chunk in chunks] == ["Done"]
    assert chunks[0].metadata["finish_reason"] == "stop"


def test_format_ctx_uses_image_parts_when_vision_is_declared():
    profile = make_profile(
        capabilities={
            "streaming": True,
            "tools": True,
            "tool_choice": True,
            "vision": True,
            "vision_models": ["vision-model"],
            "response_format": True,
            "max_completion_tokens": False,
            "list_models": True,
        }
    )
    provider = OpenAICompatibleProvider(profile)
    provider.load_model("vision-model")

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


def test_format_ctx_keeps_string_content_without_images_when_vision_enabled():
    profile = make_profile(
        capabilities={
            "streaming": True,
            "tools": True,
            "tool_choice": True,
            "vision": True,
            "vision_models": [],
            "response_format": True,
            "max_completion_tokens": False,
            "list_models": True,
        }
    )
    provider = OpenAICompatibleProvider(profile)
    provider.load_model("vision-model")

    with (
        patch.object(
            openai_module,
            "check_cfg_file",
            return_value={"vision_history_images": False},
        ),
        patch.object(openai_module, "get_documents_by_names") as get_documents,
    ):
        messages = provider.format_ctx(
            [
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "call_1", "name": "rag", "content": "result"},
            ]
        )

    get_documents.assert_not_called()
    assert messages[0]["content"] == "hi"
    assert messages[1]["content"] == "result"
    assert messages[1]["tool_call_id"] == "call_1"


def test_format_ctx_falls_back_to_attachment_tags():
    provider = OpenAICompatibleProvider(make_profile())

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


def test_list_models_uses_explicit_configuration():
    provider = OpenAICompatibleProvider(make_profile(models=["local-a", "local-b"]))

    assert provider.list_models() == ["local-a", "local-b"]


def test_list_models_queries_remote_endpoint(provider, monkeypatch):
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

    assert provider.list_models() == ["alpha", "zephyr"]


def test_list_models_disabled_without_explicit_models(provider):
    profile = make_profile(
        capabilities={
            "streaming": True,
            "tools": True,
            "tool_choice": True,
            "vision": False,
            "vision_models": [],
            "response_format": True,
            "max_completion_tokens": False,
            "list_models": False,
        }
    )
    provider = OpenAICompatibleProvider(profile)

    assert provider.list_models() == []


def test_model_name_allows_vendor_prefix_but_rejects_traversal(provider):
    provider.load_model("vendor/model")

    assert provider.model_name == "vendor/model"

    with pytest.raises(ValueError, match="Invalid model name"):
        provider.load_model("../model")


def test_register_openai_compatible_providers_skips_invalid_and_reserved():
    registry = MagicMock()
    existing = OpenAICompatibleProvider(make_profile(name="openai"))
    registry.providers = ["openai", "llamacpp", "bad name"]
    registry.get.side_effect = lambda name: {
        "openai": existing,
        "llamacpp": SimpleNamespace(),
    }.get(name)

    cfg = {
        "llm_providers": {
            "openai": make_profile(name="openai", base_url="https://openai.test/v1"),
            "llamacpp": make_profile(name="llamacpp", base_url="https://local.test/v1"),
            "bad name": make_profile(name="bad name", base_url="https://bad.test/v1"),
            "invalid": {"base_url": "ftp://invalid.test"},
        }
    }

    with (
        patch.object(openai_module, "check_cfg_file", return_value=cfg),
        patch.object(existing, "dispose_model") as dispose,
    ):
        register_openai_compatible_providers(registry)

    registered_names = [call.args[0].name for call in registry.register.call_args_list]

    assert registry.unregister.call_args_list[0].args == ("openai",)
    dispose.assert_called_once()
    assert registered_names == ["openai"]
