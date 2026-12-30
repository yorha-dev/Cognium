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
