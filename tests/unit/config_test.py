import json
from unittest.mock import patch

import backend.app.config.config as config_module


def test_check_cfg_file_creates_default_config(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    config = config_module.check_cfg_file()
    config_path = tmp_path / "Config" / "config.json"

    assert config == config_module.DEFAULT_CONFIG
    assert config_path.is_file()
    assert json.loads(config_path.read_text(encoding="UTF-8")) == (config_module.DEFAULT_CONFIG)


def test_check_cfg_file_recovers_from_invalid_config(tmp_path, monkeypatch):
    config_dir = tmp_path / "Config"
    config_dir.mkdir()
    config_path = config_dir / "config.json"
    config_path.write_text("{invalid", encoding="UTF-8")

    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    config = config_module.check_cfg_file()

    assert config == config_module.DEFAULT_CONFIG
    assert json.loads(config_path.read_text(encoding="UTF-8")) == (config_module.DEFAULT_CONFIG)
    assert (config_dir / "config.json.invalid").is_file()


def test_check_cfg_file_recovers_from_non_object_config(tmp_path, monkeypatch):
    config_dir = tmp_path / "Config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("[]", encoding="UTF-8")

    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    config = config_module.check_cfg_file()

    assert config == config_module.DEFAULT_CONFIG


def test_check_cfg_file_uses_cache_for_unchanged_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    first = config_module.check_cfg_file()

    with patch("builtins.open") as open_mock:
        second = config_module.check_cfg_file()

    open_mock.assert_not_called()
    assert second == first


def test_check_cfg_file_reloads_after_write(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    config_module.check_cfg_file()

    new_config = {**config_module.DEFAULT_CONFIG, "temp": 0.25}
    config_module.write_cfg_file(new_config)

    config = config_module.check_cfg_file()

    assert config["temp"] == 0.25


def test_check_cfg_file_cache_is_path_scoped(tmp_path, monkeypatch):
    first_path = tmp_path / "first"
    second_path = tmp_path / "second"

    monkeypatch.setattr(config_module, "PATH", (str(first_path), None))
    config_module.check_cfg_file()

    monkeypatch.setattr(config_module, "PATH", (str(second_path), None))
    config = config_module.check_cfg_file()

    assert config == config_module.DEFAULT_CONFIG
    assert (second_path / "Config" / "config.json").is_file()


def test_default_config_has_no_llm_model():
    assert "llm_model" not in config_module.DEFAULT_CONFIG
    assert "llm_model" not in config_module._CONFIG_STR_LIMITS


def test_validate_config_removes_legacy_llm_model():
    config = config_module.validate_config({"llm_model": "old-model"})

    assert "llm_model" not in config


def test_check_cfg_file_validates_and_fills_defaults(tmp_path, monkeypatch):
    config_dir = tmp_path / "Config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text(
        json.dumps(
            {
                "llm_model": "custom-model",
                "temp": "hot",
                "top_k": 0,
                "memory_enabled": "yes",
                "memory_owner": "   ",
                "max_agent_iterations": -5,
                "max_tokens": 999999,
                "extra_key": "preserved",
            }
        ),
        encoding="UTF-8",
    )
    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    config = config_module.check_cfg_file()

    assert "llm_model" not in config
    persisted = json.loads((config_dir / "config.json").read_text(encoding="UTF-8"))
    assert "llm_model" not in persisted
    assert config["temp"] == config_module.DEFAULT_CONFIG["temp"]
    assert config["top_k"] == 1
    assert config["memory_enabled"] is False
    assert config["memory_owner"] == "default"
    assert config["max_agent_iterations"] == 1
    assert config["max_tokens"] == 131_072
    assert (
        config["max_tool_response_chars"] == config_module.DEFAULT_CONFIG["max_tool_response_chars"]
    )
    assert config["extra_key"] == "preserved"


def test_validate_config_clamps_floats_and_ignores_booleans():
    config = config_module.validate_config(
        {
            "temp": 5.0,
            "top_p": -1.0,
            "min_p": float("nan"),
            "tts_speed": True,
            "memory_timeout": 0.0,
            "memory_enabled": 1,
            "max_context_messages": True,
            "rag_embed_batch_size": 1000,
        }
    )

    assert config["temp"] == 2.0
    assert config["top_p"] == 0.0
    assert config["min_p"] == config_module.DEFAULT_CONFIG["min_p"]
    assert config["tts_speed"] == config_module.DEFAULT_CONFIG["tts_speed"]
    assert config["memory_timeout"] == 0.1
    assert config["memory_enabled"] is False
    assert config["max_context_messages"] == config_module.DEFAULT_CONFIG["max_context_messages"]
    assert config["rag_embed_batch_size"] == 256


def test_validate_config_normalizes_llm_providers():
    config = config_module.validate_config(
        {
            "llm_providers": {
                "ollama": {
                    "base_url": "http://localhost:11434/v1/",
                    "timeout": "5",
                    "model": "qwen2.5-coder",
                    "capabilities": {
                        "streaming": True,
                        "tools": "yes",
                        "vision": False,
                        "vision_models": ["  vision-model  ", 42],
                    },
                    "extra_headers": {"X-Test": "value", "bad": 1},
                    "extra_body": {"keep_alive": "5m"},
                },
                "bad name": {
                    "base_url": "https://example.test/v1",
                },
                "invalid": {"base_url": "ftp://example.test"},
            }
        }
    )

    providers = config["llm_providers"]

    assert set(providers) == {"ollama"}
    assert providers["ollama"]["base_url"] == "http://localhost:11434/v1"
    assert providers["ollama"]["timeout"] == 5.0
    assert providers["ollama"]["model"] == "qwen2.5-coder"
    assert providers["ollama"]["capabilities"]["streaming"] is True
    assert providers["ollama"]["capabilities"]["tools"] is False
    assert providers["ollama"]["capabilities"]["vision_models"] == ["vision-model"]
    assert providers["ollama"]["extra_headers"] == {"X-Test": "value"}
    assert providers["ollama"]["extra_body"] == {"keep_alive": "5m"}


def test_validate_config_rejects_sensitive_or_invalid_provider_secrets():
    config = config_module.validate_config(
        {
            "llm_providers": {
                "safe": {
                    "base_url": "https://safe.test/v1",
                    "api_key_env": "MY_PROVIDER_API_KEY",
                    "verify_ssl": "false",
                    "extra_headers": {
                        "X-Good": "value",
                        "X-Bad": "value\r\nInjected: yes",
                    },
                },
                "unsafe": {
                    "base_url": "https://unsafe.test/v1",
                    "api_key_env": "DB_PASSWORD",
                },
            }
        }
    )

    safe = config["llm_providers"]["safe"]

    assert safe["api_key_env"] == "MY_PROVIDER_API_KEY"
    assert safe["verify_ssl"] is True
    assert safe["extra_headers"] == {"X-Good": "value"}
    assert config["llm_providers"]["unsafe"]["api_key_env"] == ""


def test_validate_config_migrates_legacy_openai_settings():
    config = config_module.validate_config(
        {
            "openai_base_url": "https://legacy.example.test/v1",
            "openai_timeout": 42.0,
            "openai_vision_models": "gpt-4o, gpt-4.1",
        }
    )

    profile = config["llm_providers"]["openai"]

    assert "openai_base_url" not in config
    assert profile["base_url"] == "https://legacy.example.test/v1"
    assert profile["timeout"] == 42.0
    assert profile["capabilities"]["vision"] is True
    assert profile["capabilities"]["vision_models"] == ["gpt-4o", "gpt-4.1"]


def test_check_cfg_file_persists_provider_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    config = config_module.check_cfg_file()
    config["llm_providers"]["lmstudio"] = {
        "base_url": "http://localhost:1234/v1",
        "timeout": 90,
    }

    config_module.write_cfg_file(config)

    reloaded = config_module.check_cfg_file()

    assert reloaded["llm_providers"]["lmstudio"]["base_url"] == "http://localhost:1234/v1"
    assert reloaded["llm_providers"]["lmstudio"]["timeout"] == 90.0
