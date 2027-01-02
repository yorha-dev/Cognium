from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import backend.app.providers.tokenizer as tokenizer_module


class FakeEncoding:
    def __init__(self, tokens):
        self.tokens = tokens
        self.texts = []

    def encode(self, text):
        self.texts.append(text)
        return list(self.tokens)


@pytest.fixture(autouse=True)
def clear_encoding_cache():
    tokenizer_module._encoding_cache.clear()
    yield
    tokenizer_module._encoding_cache.clear()


def test_uses_model_specific_tiktoken_encoding(monkeypatch):
    specific = FakeEncoding([1, 2, 3])
    fallback = FakeEncoding([9])

    library = SimpleNamespace(
        encoding_for_model=MagicMock(return_value=specific),
        get_encoding=MagicMock(return_value=fallback),
    )

    monkeypatch.setattr(tokenizer_module, "tiktoken", library)

    assert tokenizer_module.tokenize_with_tiktoken("hello", "gpt-4o") == [1, 2, 3]

    library.encoding_for_model.assert_called_once_with("gpt-4o")
    library.get_encoding.assert_not_called()


def test_falls_back_for_unknown_model(monkeypatch):
    fallback = FakeEncoding([4, 5])

    library = SimpleNamespace(
        encoding_for_model=MagicMock(side_effect=KeyError("unknown")),
        get_encoding=MagicMock(return_value=fallback),
    )

    monkeypatch.setattr(tokenizer_module, "tiktoken", library)

    assert tokenizer_module.tokenize_with_tiktoken("hello", "local/model") == [4, 5]

    library.get_encoding.assert_called_once_with(tokenizer_module.FALLBACK_ENCODING)


def test_count_tokens_prefers_provider_tokenizer(monkeypatch):
    library = MagicMock()
    monkeypatch.setattr(tokenizer_module, "tiktoken", library)

    provider = MagicMock()
    provider.tokenize.return_value = (7, 8)

    assert tokenizer_module.count_tokens("hello", "gpt-4o", provider) == [7, 8]

    provider.tokenize.assert_called_once_with("hello")
    library.encoding_for_model.assert_not_called()


def test_count_tokens_falls_back_when_provider_has_no_tokenizer(monkeypatch):
    fallback = FakeEncoding([2, 3])

    library = SimpleNamespace(
        encoding_for_model=MagicMock(side_effect=KeyError("unknown")),
        get_encoding=MagicMock(return_value=fallback),
    )

    monkeypatch.setattr(tokenizer_module, "tiktoken", library)

    assert tokenizer_module.count_tokens("hello", None, SimpleNamespace()) == [2, 3]


def test_count_tokens_falls_back_on_not_implemented(monkeypatch):
    fallback = FakeEncoding([6])

    library = SimpleNamespace(
        encoding_for_model=MagicMock(return_value=fallback),
        get_encoding=MagicMock(return_value=fallback),
    )

    monkeypatch.setattr(tokenizer_module, "tiktoken", library)

    provider = MagicMock()
    provider.tokenize.side_effect = NotImplementedError

    assert tokenizer_module.count_tokens("hello", "gpt-4o", provider) == [6]


def test_count_tokens_falls_back_when_provider_tokenizer_fails(monkeypatch):
    fallback = FakeEncoding([8, 9])

    library = SimpleNamespace(
        encoding_for_model=MagicMock(return_value=fallback),
        get_encoding=MagicMock(return_value=fallback),
    )

    monkeypatch.setattr(tokenizer_module, "tiktoken", library)

    provider = MagicMock()
    provider.tokenize.side_effect = RuntimeError("Model not loaded")

    assert tokenizer_module.count_tokens("hello", "gpt-4o", provider) == [8, 9]


def test_encoding_cache_is_bounded(monkeypatch):
    fallback = FakeEncoding([1])

    library = SimpleNamespace(
        encoding_for_model=MagicMock(side_effect=KeyError("unknown")),
        get_encoding=MagicMock(return_value=fallback),
    )

    monkeypatch.setattr(tokenizer_module, "tiktoken", library)

    for index in range(tokenizer_module._ENCODING_CACHE_LIMIT + 10):
        tokenizer_module.tokenize_with_tiktoken("hello", f"model-{index}")

    assert len(tokenizer_module._encoding_cache) <= tokenizer_module._ENCODING_CACHE_LIMIT


def test_missing_tiktoken_raises_explicit_error(monkeypatch):
    monkeypatch.setattr(tokenizer_module, "tiktoken", None)

    with pytest.raises(RuntimeError, match="tiktoken is not installed"):
        tokenizer_module.tokenize_with_tiktoken("hello")
