import logging
import threading
from collections import OrderedDict
from typing import Any

tiktoken: Any

try:
    import tiktoken
except ImportError:  # pragma: no cover - exercised by the optional-dependency guard
    tiktoken = None

logger = logging.getLogger(__name__)

_encoding_cache: OrderedDict[str, Any] = OrderedDict()
_encoding_cache_lock = threading.Lock()
_ENCODING_CACHE_LIMIT = 128
FALLBACK_ENCODING = "cl100k_base"


def _get_tiktoken():
    if tiktoken is None:
        raise RuntimeError("tiktoken is not installed; cannot tokenize without a model tokenizer")

    return tiktoken


def _cache_encoding(key: str, encoding: Any) -> None:
    with _encoding_cache_lock:
        _encoding_cache[key] = encoding
        _encoding_cache.move_to_end(key)

        while len(_encoding_cache) > _ENCODING_CACHE_LIMIT:
            _encoding_cache.popitem(last=False)


def _get_encoding(model_name: str | None = None):
    cache_key = model_name or FALLBACK_ENCODING

    with _encoding_cache_lock:
        cached = _encoding_cache.get(cache_key)

        if cached is not None:
            _encoding_cache.move_to_end(cache_key)
            return cached

    library = _get_tiktoken()
    encoding = None

    if model_name:
        try:
            encoding = library.encoding_for_model(model_name)
        except (KeyError, ValueError):
            encoding = None

    if encoding is None:
        with _encoding_cache_lock:
            encoding = _encoding_cache.get(FALLBACK_ENCODING)

        if encoding is None:
            encoding = library.get_encoding(FALLBACK_ENCODING)
            _cache_encoding(FALLBACK_ENCODING, encoding)

    _cache_encoding(cache_key, encoding)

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
        except Exception as err:
            logger.debug("Provider tokenizer failed; falling back to tiktoken: %s", err)

    return tokenize_with_tiktoken(text, model_name)
