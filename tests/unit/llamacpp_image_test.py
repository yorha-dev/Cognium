import base64
import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

import backend.app.providers.llamacpp.llamacpp_provider as llamacpp_module
from backend.app.providers.llamacpp.llamacpp_provider import LlamacppProvider


@pytest.fixture
def provider():
    instance = LlamacppProvider()
    instance._supports_vision = True

    yield instance

    instance._supports_vision = False


@pytest.fixture(autouse=True)
def clear_image_cache():
    llamacpp_module._vision_image_cache.clear()
    yield
    llamacpp_module._vision_image_cache.clear()


def make_png(path, size=(64, 64), color=(255, 0, 0)):
    Image.new("RGB", size, color).save(path, format="PNG")
    return str(path)


def test_convert_image_resizes_when_exceeding_size_limit(tmp_path, monkeypatch):
    image_path = make_png(tmp_path / "large.png")

    monkeypatch.setattr(llamacpp_module, "VISION_IMAGE_MAX_BYTES", 10)
    monkeypatch.setattr(llamacpp_module, "VISION_IMAGE_MAX_DIMENSION", 32)

    provider = LlamacppProvider()
    result = provider._convert_img_2_base64(image_path)

    assert result.startswith("data:image/png;base64,")

    encoded = result.split(",", 1)[1]
    image = Image.open(io.BytesIO(base64.b64decode(encoded)))

    assert max(image.size) <= 32


def test_convert_image_uses_bounded_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llamacpp_module, "VISION_IMAGE_CACHE_SIZE", 2)

    provider = LlamacppProvider()

    for index in range(3):
        image_path = make_png(
            tmp_path / f"image-{index}.png",
            color=(index * 40, 0, 0),
        )
        provider._convert_img_2_base64(image_path)

    assert len(llamacpp_module._vision_image_cache) == 2


def test_convert_image_cache_hit_avoids_reread(tmp_path, monkeypatch):
    monkeypatch.setattr(llamacpp_module, "VISION_IMAGE_MAX_BYTES", 1024 * 1024)

    image_path = make_png(tmp_path / "cached.png")

    provider = LlamacppProvider()
    first = provider._convert_img_2_base64(image_path)

    with patch.object(llamacpp_module.Image, "open") as image_open:
        second = provider._convert_img_2_base64(image_path)

    image_open.assert_not_called()
    assert first == second


def test_format_ctx_batches_image_documents(provider):
    documents = [
        SimpleNamespace(name="first.png", uri="/tmp/first.png"),
        SimpleNamespace(name="second.png", uri="/tmp/second.png"),
    ]

    ctx = [
        {
            "role": "user",
            "content": "first",
            "attachments": [{"name": "first.png"}],
        },
        {
            "role": "user",
            "content": "second",
            "attachments": [{"name": "second.png"}],
        },
    ]

    with (
        patch.object(
            llamacpp_module,
            "check_cfg_file",
            return_value={"vision_history_images": True},
        ),
        patch.object(
            llamacpp_module,
            "get_documents_by_names",
            return_value=documents,
        ) as get_documents,
        patch.object(
            provider,
            "_convert_img_2_base64",
            side_effect=lambda path: f"data:image/png;base64:{path}",
        ) as convert,
    ):
        messages = provider.format_ctx(ctx)

    get_documents.assert_called_once_with(["first.png", "second.png"])
    assert convert.call_count == 2
    assert len(messages) == 2


def test_format_ctx_skips_history_images_by_default(provider):
    documents = [
        SimpleNamespace(name="old.png", uri="/tmp/old.png"),
        SimpleNamespace(name="new.png", uri="/tmp/new.png"),
    ]

    ctx = [
        {
            "role": "user",
            "content": "old",
            "attachments": [{"name": "old.png"}],
        },
        {
            "role": "user",
            "content": "new",
            "attachments": [{"name": "new.png"}],
        },
    ]

    with (
        patch.object(
            llamacpp_module,
            "check_cfg_file",
            return_value={"vision_history_images": False},
        ),
        patch.object(
            llamacpp_module,
            "get_documents_by_names",
            return_value=documents,
        ) as get_documents,
        patch.object(
            provider,
            "_convert_img_2_base64",
            return_value="data:image/png;base64:new",
        ) as convert,
    ):
        messages = provider.format_ctx(ctx)

    get_documents.assert_called_once_with(["new.png"])
    assert convert.call_count == 1
    assert messages[0]["content"][0]["type"] == "text"
    assert "<attachment>old.png</attachment>" in messages[0]["content"][0]["text"]


def test_convert_image_resizes_large_dimensions_even_when_small(
    tmp_path,
    monkeypatch,
):
    image_path = make_png(tmp_path / "wide.png", size=(200, 50))

    monkeypatch.setattr(llamacpp_module, "VISION_IMAGE_MAX_BYTES", 1024 * 1024)
    monkeypatch.setattr(llamacpp_module, "VISION_IMAGE_MAX_DIMENSION", 100)

    provider = LlamacppProvider()
    result = provider._convert_img_2_base64(image_path)

    encoded = result.split(",", 1)[1]
    image = Image.open(io.BytesIO(base64.b64decode(encoded)))

    assert max(image.size) <= 100
