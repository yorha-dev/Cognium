import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException

import backend.app.routes.routes as routes


def test_get_model_providers_filters_by_type():
    providers = [
        SimpleNamespace(name="llamacpp", model_type="text"),
        SimpleNamespace(name="openai", model_type="text"),
        SimpleNamespace(name="embedding", model_type="embedding"),
    ]

    with patch.object(routes, "AIRegistry") as registry:
        registry.return_value.values.return_value = providers

        result = asyncio.run(routes.get_model_providers("Text"))

    assert result == {"providers": ["llamacpp", "openai"]}


def test_get_models_uses_selected_provider():
    provider = SimpleNamespace(
        model_type="text",
        list_models=lambda: ["gpt-4o", "gpt-4o-mini"],
    )

    with patch.object(routes, "AIRegistry") as registry:
        registry.return_value.get.return_value = provider

        result = asyncio.run(routes.get_models("Text", provider="openai"))

    assert result == {"models": ["gpt-4o", "gpt-4o-mini"], "provider": "openai"}


def test_get_models_selected_uses_configured_provider():
    provider = SimpleNamespace(
        model_type="text",
        default_model="fallback-model",
        list_models=lambda: ["gpt-4o", "gpt-4o-mini"],
    )

    with (
        patch.object(
            routes,
            "check_cfg_file",
            return_value={"llm_provider": "openai"},
        ),
        patch.object(routes, "AIRegistry") as registry,
    ):
        registry.return_value.get.return_value = provider

        result = asyncio.run(routes.get_models("Text", selected=True))

    assert result == {
        "models": ["gpt-4o", "gpt-4o-mini"],
        "provider": "openai",
        "selected_model": "fallback-model",
    }


def test_get_models_rejects_provider_for_wrong_type():
    provider = SimpleNamespace(model_type="embedding")

    with patch.object(routes, "AIRegistry") as registry:
        registry.return_value.get.return_value = provider

        with pytest.raises(HTTPException) as exc:
            asyncio.run(routes.get_models("Text", provider="embedding"))

    assert exc.value.status_code == 404


def test_remote_model_name_validation():
    assert routes._valid_remote_model_name("gpt-4o")
    assert routes._valid_remote_model_name("vendor/model-1:latest")

    assert not routes._valid_remote_model_name("")
    assert not routes._valid_remote_model_name("../model")
    assert routes._valid_remote_model_name("model with space") is False
    assert not routes._valid_remote_model_name("/model")


def test_update_cfg_merges_provider_profiles():
    current_cfg = {
        "llm_model": "old-model",
        "llm_providers": {
            "openai": {"base_url": "https://openai.test/v1"},
        },
    }
    new_cfg = SimpleNamespace(
        model_dump=lambda exclude_unset: {
            "llm_providers": {
                "lmstudio": {"base_url": "http://localhost:1234/v1"},
            }
        }
    )

    with (
        patch.object(routes, "check_cfg_file", return_value=current_cfg),
        patch.object(routes, "write_cfg_file") as write_cfg,
        patch.object(routes, "register_openai_compatible_providers") as register,
        patch.object(routes, "AIRegistry") as registry,
    ):
        asyncio.run(routes.update_cfg(new_cfg))

    written = write_cfg.call_args.args[0]

    assert "llm_model" not in written
    assert set(written["llm_providers"]) == {"openai", "lmstudio"}
    register.assert_called_once_with(registry.return_value)


def test_config_request_has_no_llm_model_field():
    from backend.app.routes.api_schema import ConfigRequest

    assert "llm_model" not in ConfigRequest.model_fields


def test_ws_chat_request_accepts_model_in_payload():
    from backend.app.routes.api_schema import WSChatRequest

    request = WSChatRequest.model_validate(
        {"model": "gpt-4o-mini", "chat_id": 1, "content": "hello"}
    )

    assert request.model == "gpt-4o-mini"


def test_ws_chat_request_without_model_has_no_config_fallback():
    from backend.app.routes.api_schema import WSChatRequest

    request = WSChatRequest.model_validate({"chat_id": 1, "content": "hello"})

    assert request.model is None


def test_update_cfg_deep_merges_provider_profile_and_skips_unchanged_registration():
    current_cfg = {
        "llm_providers": {
            "openai": {
                "base_url": "https://openai.test/v1",
                "timeout": 300.0,
                "capabilities": {"streaming": True, "tools": True},
            },
        },
    }
    updated_provider_cfg = SimpleNamespace(
        model_dump=lambda exclude_unset: {
            "llm_providers": {
                "openai": {
                    "timeout": 30,
                    "capabilities": {"vision": True},
                }
            }
        }
    )

    with (
        patch.object(routes, "check_cfg_file", return_value=current_cfg),
        patch.object(routes, "write_cfg_file") as write_cfg,
        patch.object(routes, "register_openai_compatible_providers") as register,
        patch.object(routes, "AIRegistry"),
    ):
        asyncio.run(routes.update_cfg(updated_provider_cfg))

    written = write_cfg.call_args.args[0]
    profile = written["llm_providers"]["openai"]

    assert profile["base_url"] == "https://openai.test/v1"
    assert profile["timeout"] == 30
    assert profile["capabilities"] == {
        "streaming": True,
        "tools": True,
        "vision": True,
    }
    register.assert_called_once()

    unrelated_cfg = SimpleNamespace(model_dump=lambda exclude_unset: {"sys_prt": "new prompt"})

    with (
        patch.object(routes, "check_cfg_file", return_value=current_cfg),
        patch.object(routes, "write_cfg_file"),
        patch.object(routes, "register_openai_compatible_providers") as register,
    ):
        asyncio.run(routes.update_cfg(unrelated_cfg))

    register.assert_not_called()
