from unittest.mock import MagicMock

import pytest

from backend.app.providers.llamacpp.llamacpp_provider import LlamacppProvider


@pytest.fixture
def provider():
    instance = LlamacppProvider()

    instance._model_name = ""
    instance._model_path = None
    instance._model = None
    instance._load_failed = False
    instance._supports_vision = False

    yield instance

    instance._model_name = ""
    instance._model_path = None
    instance._model = None
    instance._load_failed = False
    instance._supports_vision = False


def test_generate_stream_does_not_duplicate_messages(provider):
    provider._model_name = "test-model"
    provider._model_path = "/mock/model.gguf"
    provider._model = MagicMock()
    provider._model.create_chat_completion.return_value = iter(
        [
            {
                "choices": [
                    {
                        "finish_reason": None,
                        "delta": {"content": "Hello"},
                    }
                ]
            },
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "delta": {},
                    }
                ]
            },
        ]
    )

    chunks = list(
        provider.generate(
            "test-model",
            messages=[{"role": "user", "content": "Hi"}],
            stream=True,
            temp=0.5,
        )
    )

    assert [chunk.content for chunk in chunks] == ["Hello", None]

    completion_kwargs = provider._model.create_chat_completion.call_args.kwargs

    assert completion_kwargs["messages"] == [{"role": "user", "content": "Hi"}]
    assert completion_kwargs["temperature"] == 0.5
    assert completion_kwargs["stream"] is True


def test_format_ctx_preserves_tool_call_fields(provider, monkeypatch):
    import backend.app.providers.llamacpp.llamacpp_provider as llamacpp_module

    monkeypatch.setattr(llamacpp_module, "check_cfg_file", lambda: {})

    messages = provider.format_ctx(
        [
            {
                "role": "assistant",
                "content": "decision",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "rag", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "content": "result",
                "tool_call_id": "call_1",
                "name": "rag",
            },
        ]
    )

    assert messages[0]["tool_calls"][0]["id"] == "call_1"
    assert messages[1]["tool_call_id"] == "call_1"
    assert messages[1]["name"] == "rag"
