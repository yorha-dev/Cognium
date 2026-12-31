import threading
from unittest.mock import MagicMock

import pytest

from backend.app.providers.image_gen.sd_provider import SDCppProvider


@pytest.fixture
def provider():
    instance = SDCppProvider()

    instance._model_name = "model"
    instance._model_path = "/mock/model.gguf"
    instance._load_failed = False

    yield instance

    instance._model = None
    instance._model_name = ""
    instance._model_path = None
    instance._load_failed = False


def test_generate_stops_when_cancel_event_is_set(provider):
    model = MagicMock()

    def generate_image(*args, **kwargs):
        kwargs["progress_callback"](1, 2, 0.1)
        return []

    model.generate_image.side_effect = generate_image
    provider._model = model

    cancel_event = threading.Event()
    cancel_event.set()

    with pytest.raises(RuntimeError, match="cancelled"):
        provider.generate("model", prompt="robot", cancel_event=cancel_event)


def test_generate_calls_progress_when_not_cancelled(provider):
    model = MagicMock()
    model.generate_image.return_value = []
    provider._model = model

    result = provider.generate(
        "model",
        prompt="robot",
        cancel_event=threading.Event(),
    )

    assert result == []
    model.generate_image.assert_called_once()

    kwargs = model.generate_image.call_args.kwargs

    assert kwargs["prompt"] == "robot"
    kwargs["progress_callback"](1, 2, 0.1)
