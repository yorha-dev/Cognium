import contextlib
import json
import logging
import math
import os
import re
import tempfile
import threading
from copy import deepcopy
from platform import system
from typing import Any, cast
from urllib.parse import urlparse

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

load_dotenv(os.path.join(ROOT, ".env"))

CONSTRAINT = ("1", "y", "yes", "true")

PLATFORM_SLASH = "\\" if system().lower() == "windows" else "/"


def _resolve_data_path(value: str | None) -> str | None:
    if not value:
        return None

    if not os.path.isabs(value):
        return os.path.abspath(os.path.join(ROOT, value))

    return value


PATH = (_resolve_data_path(os.getenv("DATA_PATH")), os.path.join(ROOT, "DATA"))

DEFAULT_CONFIG: dict[str, Any] = {
    "sys_prt": (
        "You are an Artificial inteligence assistant built to answer in the question`s language."
    ),
    "llm_provider": "llamacpp",
    "llm_providers": {
        "openai": {
            "base_url": "https://api.openai.com/v1",
            "api_key_env": "OPENAI_API_KEY",
            "timeout": 300.0,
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
    },
    "embedding_model": "",
    "diffusion_model": "",
    "temp": 0.8,
    "max_tokens": -1,
    "top_k": 40,
    "top_p": 0.95,
    "min_p": 0.05,
    "stt_model": "",
    "tts_model": "",
    "voice": "",
    "tts_speed": 1.0,
    "tts_provider": "kitten",
    "memory_enabled": False,
    "memory_owner": "default",
    "memory_timeout": 60.0,
    "memory_top_k": 5,
    "max_memory_chars": 1000,
    "memory_min_chars": 12,
    "rag_embed_batch_size": 16,
    "max_context_messages": 20,
    "max_tool_response_chars": 4000,
    "max_agent_iterations": 8,
    "max_summary_chunks": 50,
    "summary_max_tokens": 1024,
    "max_summary_chars": 20000,
    "vision_history_images": False,
    # Exact token count metrics are optional; approximate counts are the default.
    "exact_usage_metrics": False,
}


_CONFIG_STR_LIMITS = {
    "sys_prt": 50_000,
    "llm_provider": 255,
    "embedding_model": 255,
    "diffusion_model": 255,
    "stt_model": 255,
    "tts_model": 255,
    "voice": 100,
    "tts_provider": 255,
    "memory_owner": 100,
}
_CONFIG_BOOL_KEYS = (
    "memory_enabled",
    "vision_history_images",
    "exact_usage_metrics",
)
_CONFIG_INT_RANGES = {
    "max_tokens": (-1, 131_072),
    "top_k": (1, 200),
    "max_context_messages": (1, 200),
    "max_tool_response_chars": (100, 100_000),
    "max_agent_iterations": (1, 100),
    "max_summary_chunks": (1, 500),
    "summary_max_tokens": (64, 8192),
    "max_summary_chars": (100, 200_000),
    "memory_top_k": (1, 50),
    "max_memory_chars": (50, 100_000),
    "memory_min_chars": (0, 100_000),
    "rag_embed_batch_size": (1, 256),
}
_CONFIG_FLOAT_RANGES = {
    "temp": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "min_p": (0.0, 1.0),
    "tts_speed": (0.5, 2.0),
    "memory_timeout": (0.1, 3600.0),
}


_PROVIDER_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_API_KEY_ENV_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,254}$")
_SENSITIVE_ENV_MARKERS = (
    "PASSWORD",
    "PASSWD",
    "SECRET",
    "TOKEN",
    "PRIVATE",
    "CREDENTIAL",
    "DATABASE",
    "POSTGRES",
    "AWS_",
    "GITHUB_",
    "SSH_",
    "DB_",
    "MASTER",
    "SIGNING",
    "ENCRYPTION",
)
_DEFAULT_PROVIDER_CAPABILITIES = {
    "streaming": True,
    "tools": True,
    "tool_choice": True,
    "vision": False,
    "vision_models": [],
    "response_format": False,
    "max_completion_tokens": False,
    "list_models": True,
}
_PROVIDER_CAPABILITY_BOOLS = (
    "streaming",
    "tools",
    "tool_choice",
    "vision",
    "response_format",
    "max_completion_tokens",
    "list_models",
)


def _valid_api_key_env(value: str) -> bool:
    if not _API_KEY_ENV_PATTERN.fullmatch(value):
        return False

    upper = value.upper()

    if not (upper.endswith("_API_KEY") or upper.endswith("_KEY")):
        return False

    return not any(marker in upper for marker in _SENSITIVE_ENV_MARKERS)


def _normalize_extra_headers(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}

    headers: dict[str, str] = {}

    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            continue

        key = key.strip()

        if (
            not key
            or len(key) > 128
            or len(item) > 4096
            or key in headers
            or any(ord(char) < 32 or ord(char) == 127 for char in key)
            or any(ord(char) < 32 or ord(char) == 127 for char in item)
        ):
            continue

        headers[key] = item

        if len(headers) >= 50:
            break

    return headers


def _valid_provider_base_url(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False

    parsed = urlparse(value.strip())

    return (
        parsed.scheme in ("http", "https")
        and bool(parsed.netloc)
        and not (parsed.username or parsed.password)
    )


def _normalize_provider_profile(name: str, value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        logger.warning("Ignoring LLM provider profile %s: expected an object", name)
        return None

    if not _valid_provider_base_url(value.get("base_url")):
        logger.warning("Ignoring LLM provider profile %s: invalid base_url", name)
        return None

    default_profile = deepcopy(DEFAULT_CONFIG["llm_providers"].get(name, {}))
    profile = {**default_profile, **deepcopy(value)}

    profile["base_url"] = value["base_url"].strip().rstrip("/")

    api_key_env = profile.get("api_key_env", "")

    if not isinstance(api_key_env, str) or not _valid_api_key_env(api_key_env.strip()):
        profile["api_key_env"] = ""
    else:
        profile["api_key_env"] = api_key_env.strip()

    try:
        timeout = float(profile.get("timeout", 300.0))
    except (TypeError, ValueError):
        timeout = 300.0

    if not math.isfinite(timeout):
        timeout = 300.0

    profile["timeout"] = max(1.0, min(timeout, 3600.0))

    model = profile.get("model", "")
    profile["model"] = model.strip() if isinstance(model, str) and len(model) <= 255 else ""

    models = profile.get("models", [])

    if not isinstance(models, list):
        models = []

    profile["models"] = [
        model.strip()
        for model in models
        if isinstance(model, str) and model.strip() and len(model.strip()) <= 255
    ][:100]

    capabilities = profile.get("capabilities", {})

    if not isinstance(capabilities, dict):
        capabilities = {}

    normalized_capabilities = dict(
        default_profile.get("capabilities", _DEFAULT_PROVIDER_CAPABILITIES)
    )

    for key in _PROVIDER_CAPABILITY_BOOLS:
        capability = capabilities.get(key, normalized_capabilities.get(key, False))
        normalized_capabilities[key] = capability if isinstance(capability, bool) else False

    vision_models = capabilities.get(
        "vision_models",
        normalized_capabilities.get("vision_models", []),
    )

    if not isinstance(vision_models, list):
        vision_models = []

    normalized_capabilities["vision_models"] = [
        model.strip()
        for model in vision_models
        if isinstance(model, str) and model.strip() and len(model.strip()) <= 255
    ][:100]

    profile["capabilities"] = normalized_capabilities

    profile["extra_headers"] = _normalize_extra_headers(profile.get("extra_headers", {}))

    extra_body = profile.get("extra_body", {})
    profile["extra_body"] = deepcopy(extra_body) if isinstance(extra_body, dict) else {}
    verify_ssl = profile.get("verify_ssl", True)
    profile["verify_ssl"] = verify_ssl if isinstance(verify_ssl, bool) else True

    return profile


def validate_llm_providers(value: Any) -> dict[str, Any]:
    if value is None:
        return cast(dict[str, Any], deepcopy(DEFAULT_CONFIG["llm_providers"]))

    if not isinstance(value, dict):
        logger.warning("Ignoring llm_providers: expected an object")
        return cast(dict[str, Any], deepcopy(DEFAULT_CONFIG["llm_providers"]))

    profiles: dict[str, Any] = {}

    for name, profile in value.items():
        if not isinstance(name, str) or not _PROVIDER_NAME_PATTERN.fullmatch(name):
            logger.warning("Ignoring LLM provider profile with invalid name")
            continue

        normalized = _normalize_provider_profile(name, profile)

        if normalized is not None:
            profiles[name] = normalized

    return profiles


def _migrate_legacy_openai_config(validated: dict[str, Any]) -> None:
    base_url = validated.pop("openai_base_url", None)
    timeout = validated.pop("openai_timeout", None)
    vision_models = validated.pop("openai_vision_models", None)

    if base_url is None and timeout is None and vision_models is None:
        return

    profiles = validated.setdefault("llm_providers", deepcopy(DEFAULT_CONFIG["llm_providers"]))

    if not isinstance(profiles, dict):
        profiles = deepcopy(DEFAULT_CONFIG["llm_providers"])
        validated["llm_providers"] = profiles

    profile = profiles.setdefault("openai", deepcopy(DEFAULT_CONFIG["llm_providers"]["openai"]))

    if isinstance(base_url, str) and base_url.strip():
        profile["base_url"] = base_url.strip().rstrip("/")

    if timeout is not None:
        profile["timeout"] = timeout

    if isinstance(vision_models, str) and vision_models.strip():
        capabilities = profile.setdefault("capabilities", {})
        capabilities["vision"] = True
        capabilities["vision_models"] = [
            model.strip() for model in vision_models.split(",") if model.strip()
        ]


def validate_config(config: dict) -> dict:
    """Return a normalized config, filling defaults and clamping known fields."""
    validated = deepcopy(config) if isinstance(config, dict) else {}

    for key, max_length in _CONFIG_STR_LIMITS.items():
        default = DEFAULT_CONFIG[key]
        value = validated.get(key, default)

        if not isinstance(value, str) or len(value) > max_length:
            value = default

        if key == "memory_owner":
            value = value.strip()

            if not value:
                value = default

        validated[key] = value

    for key in _CONFIG_BOOL_KEYS:
        value = validated.get(key, DEFAULT_CONFIG[key])

        if not isinstance(value, bool):
            value = DEFAULT_CONFIG[key]

        validated[key] = value

    for key, (int_min, int_max) in _CONFIG_INT_RANGES.items():
        default = DEFAULT_CONFIG[key]
        raw = validated.get(key, default)

        if isinstance(raw, bool):
            int_value = int(default)
        else:
            try:
                if isinstance(raw, float) and not raw.is_integer():
                    raise ValueError
                int_value = int(raw)
            except (TypeError, ValueError):
                int_value = int(default)

        validated[key] = max(int_min, min(int_max, int_value))

    for key, (float_min, float_max) in _CONFIG_FLOAT_RANGES.items():
        default = DEFAULT_CONFIG[key]
        raw = validated.get(key, default)

        if isinstance(raw, bool):
            float_value = float(default)
        else:
            try:
                float_value = float(raw)
                if not math.isfinite(float_value):
                    raise ValueError
            except (TypeError, ValueError):
                float_value = float(default)

        validated[key] = max(float_min, min(float_max, float_value))

    # The chat model is selected per request in the chat payload. Drop the old
    # global llm_model setting from existing config files.
    validated.pop("llm_model", None)

    _migrate_legacy_openai_config(validated)
    validated["llm_providers"] = validate_llm_providers(validated.get("llm_providers"))

    return validated


def get_data_path() -> str:
    return PATH[0] if PATH[0] else PATH[1]


def get_config_dir() -> str:
    return os.path.join(get_data_path(), "Config")


def get_config_path() -> str:
    return os.path.join(get_config_dir(), "config.json")


_config_cache: tuple[str, int, int, dict] | None = None
_config_cache_lock = threading.RLock()


def _cache_config(cfg_path: str, config: dict) -> None:
    global _config_cache

    stat = os.stat(cfg_path)

    with _config_cache_lock:
        _config_cache = (
            str(cfg_path),
            stat.st_size,
            stat.st_mtime_ns,
            deepcopy(config),
        )


def write_cfg_file(config: dict) -> None:
    """Write config.json atomically to avoid readers seeing partial content."""
    global _config_cache

    config = validate_config(config)

    with _config_cache_lock:
        _config_cache = None

    cfg_dir = get_config_dir()
    os.makedirs(cfg_dir, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(dir=cfg_dir, prefix=".config.", suffix=".tmp")

    try:
        with os.fdopen(fd, "w", encoding="UTF-8") as cfg_file:
            json.dump(config, cfg_file)

        os.replace(temp_path, get_config_path())
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(temp_path)

        raise


def check_cfg_file() -> dict:
    """Load config.json, creating/restoring the default config if needed."""
    global _config_cache

    cfg_path = get_config_path()
    cfg_dir = get_config_dir()
    os.makedirs(cfg_dir, exist_ok=True)

    if not os.path.isfile(cfg_path):
        config = deepcopy(DEFAULT_CONFIG)
        write_cfg_file(config)
        _cache_config(cfg_path, config)
        return config

    try:
        stat = os.stat(cfg_path)

        with _config_cache_lock:
            cached = _config_cache

            if (
                cached is not None
                and cached[0] == str(cfg_path)
                and cached[1] == stat.st_size
                and cached[2] == stat.st_mtime_ns
            ):
                return deepcopy(cached[3])

        with open(cfg_path, encoding="UTF-8") as cfg_file:
            content = cfg_file.read().strip()
            parsed_config: Any = json.loads(content) if content else None

        config = parsed_config

        if not isinstance(config, dict):
            raise ValueError("config.json must contain a JSON object")

        had_legacy_llm_model = "llm_model" in config
        config = validate_config(config)

        if had_legacy_llm_model:
            write_cfg_file(config)

        _cache_config(cfg_path, config)

        return config
    except (OSError, ValueError, json.JSONDecodeError):
        # Preserve the invalid file for debugging and restore a usable config.
        try:
            backup_path = cfg_path + ".invalid"
            if os.path.exists(cfg_path):
                os.replace(cfg_path, backup_path)
        except OSError:
            pass

        with _config_cache_lock:
            _config_cache = None

        config = deepcopy(DEFAULT_CONFIG)
        write_cfg_file(config)
        _cache_config(cfg_path, config)
        return config


MODELS_PATH = os.path.join(get_data_path(), "Models")

try:
    EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
    if EMBEDDING_DIM <= 0:
        raise ValueError
except ValueError:
    EMBEDDING_DIM = 1024


def _env_timeout(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default

    return value if value > 0 else default


WEB_SEARCH_TIMEOUT = _env_timeout("WEB_SEARCH_TIMEOUT", 20.0)
WEB_FETCH_TIMEOUT = _env_timeout("WEB_FETCH_TIMEOUT", 20.0)
RAG_TIMEOUT = _env_timeout("RAG_TIMEOUT", 120.0)
IMAGE_GENERATION_TIMEOUT = _env_timeout("IMAGE_GENERATION_TIMEOUT", 300.0)
SUMMARIZE_TIMEOUT = _env_timeout("SUMMARIZE_TIMEOUT", 120.0)


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default

    return value if value > 0 else default


VISION_IMAGE_MAX_BYTES = _env_int("VISION_IMAGE_MAX_BYTES", 4 * 1024 * 1024)
VISION_IMAGE_MAX_DIMENSION = _env_int("VISION_IMAGE_MAX_DIMENSION", 1024)
VISION_IMAGE_CACHE_SIZE = _env_int("VISION_IMAGE_CACHE_SIZE", 16)
TOOL_TIMEOUT_WORKERS = _env_int("TOOL_TIMEOUT_WORKERS", 4)


class DbConfig:
    DB_HOST = os.getenv("DB_HOST", "localhost") or "localhost"
    DB_PORT = os.getenv("DB_PORT", "5432") or "5432"

    DB_NAME = os.getenv("DB_NAME", "chat") or "chat"
    DB_USER = os.getenv("DB_USER", "user") or "user"
    DB_PASSWORD = os.getenv("DB_PASSWORD", "password") or "password"

    DB_PERSISTENT = os.getenv("DB_PERSISTENT", default="true") or "true"
    DB_ECHO = os.getenv("DB_ECHO", default="false") or "false"
    DB_SQLITE_MODE = os.getenv("DB_SQLITE_MODE", default="memory") or "memory"
    DB_SQLITE_PATH = os.getenv("DB_SQLITE_PATH") or None
