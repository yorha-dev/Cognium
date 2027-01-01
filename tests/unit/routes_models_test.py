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
