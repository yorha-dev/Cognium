import threading
from typing import Any

tiktoken: Any

try:
    import tiktoken
except ImportError:  # pragma: no cover - exercised by the optional-dependency guard
    tiktoken = None

_encoding_cache: dict[str, Any] = {}
_encoding_cache_lock = threading.Lock()
FALLBACK_ENCODING = "cl100k_base"


def _get_tiktoken():
    if tiktoken is None:
        raise RuntimeError("tiktoken is not installed; cannot tokenize without a model tokenizer")

    return tiktoken


def _get_encoding(model_name: str | None = None):
    cache_key = model_name or FALLBACK_ENCODING

    with _encoding_cache_lock:
        cached = _encoding_cache.get(cache_key)

        if cached is not None:
            return cached

        library = _get_tiktoken()
        encoding = None

        if model_name:
            try:
                encoding = library.encoding_for_model(model_name)
            except (KeyError, ValueError):
                encoding = None

        if encoding is None:
            encoding = library.get_encoding(FALLBACK_ENCODING)

        _encoding_cache[cache_key] = encoding

        return encoding


def tokenize_with_tiktoken(text: str, model_name: str | None = None) -> list[int]:
    """Tokenize with a model-specific tiktoken encoding, or the general fallback."""
    return list(_get_encoding(model_name).encode(text))


def count_tokens(text: str, model_name: str | None = None, provider=None) -> list[int]:
    """Use a provider tokenizer when available; otherwise fall back to tiktoken."""
    tokenize = getattr(provider, "tokenize", None)

    if callable(tokenize):
        try:
            return list(tokenize(text))
        except NotImplementedError:
            pass

    return tokenize_with_tiktoken(text, model_name)
