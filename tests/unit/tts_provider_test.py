import threading
import time
from unittest.mock import MagicMock

import numpy as np

import backend.app.providers.tts.tts_provider as tts_module
from backend.app.providers.tts.tts_provider import KittenttsProvider, markdown_to_tts


def test_markdown_to_tts_removes_images_before_links():
    text = markdown_to_tts("![caption](image.png) and [link](https://example.com)")

    assert text == "caption and link"


def test_markdown_to_tts_removes_common_markup():
    text = markdown_to_tts(
        "# Title\n"
        "- item\n"
        "1. ordered\n"
        "> quote\n"
        "**bold** _italic_ `code`\n"
        "```python\nprint('hello')\n```"
    )

    assert "Title" in text
    assert "item" in text
    assert "ordered" in text
    assert "quote" in text
    assert "bold" in text
    assert "italic" in text
    assert "code" in text
    assert "print('hello')" in text
    assert "#" not in text
    assert "`" not in text
    assert "```" not in text


def test_synthesize_serializes_model_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(tts_module, "MODELS_PATH", str(tmp_path))

    provider = KittenttsProvider()
    provider._models.clear()

    model = MagicMock()
    state = {"active": 0, "max_active": 0}
    state_lock = threading.Lock()

    def generate(*args, **kwargs):
        with state_lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])

        time.sleep(0.02)

        with state_lock:
            state["active"] -= 1

        return np.zeros(16, dtype=np.float32)

    model.generate.side_effect = generate

    model_name = "kitten-tts-nano-0.8"
    provider._models[model_name] = model

    def synthesize():
        provider.synthesize(
            text="hello",
            tts_model=model_name,
        )

    threads = [threading.Thread(target=synthesize) for _ in range(4)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join(timeout=5)

    provider._models.clear()

    assert state["max_active"] == 1
