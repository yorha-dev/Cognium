from unittest.mock import MagicMock

import pytest

from backend.app.providers.ai_provider import AIProvider, AIRegistry


@pytest.fixture
def registry():
    """Create AIRegistry (singleton) clsses by isolating them per test"""
    instance = AIRegistry()
    instance._providers.clear()

    yield instance

    instance._providers.clear()


@pytest.fixture
def ai_provider_mock():
    """Fixture to create an AIProvider subclass instance"""

    class MockProvider(AIProvider):
        def __init__(self, name: str, model_path: str):
            self._model_name = name if name else ""
            self._model_path = model_path if model_path else None

        @property
        def name(self):
            return f"mock_{self.model_name}"

        @property
        def model_name(self):
            return self._model_name

        def get_model_path(self):
            return self._model_path

        def _load(self, **config):
            pass

        def generate(self, model_name: str, **config):
            pass

    def create_element(name: str = "", path: str = "", use_defult: bool = True):
        if use_defult:
            provider = MockProvider(
                name=name if name else "Mock", model_path=path if path else "path/to/mock"
            )
        else:
            provider = MockProvider(name=name if name else "", model_path=path if path else None)

        return provider

    return create_element


def test_ai_registry_singleton(registry):
    """ "Validate if AIRegistry is a singleton"""
    instance1 = registry
    instance2 = registry

    assert instance1 is instance2


def test_ai_registry_register_success(ai_provider_mock, registry):
    """Test AIRegistry register() method on success case"""
    provider_mock = ai_provider_mock()
    registry.register(provider_mock)

    assert len(registry._providers) == 1
    assert provider_mock.name in registry._providers
    assert registry._providers[provider_mock.name] is provider_mock


def test_ai_registry_register_error(registry):
    """Test AIRegistry register method on error case"""

    with pytest.raises(ValueError, match="provider is not instance of AIProvider"):
        registry.register("AIProvider")


@pytest.mark.parametrize(("n_providers"), [0, 1, 2])
def test_ai_registry_providers_boundary(ai_provider_mock, registry, n_providers):
    """Test the behavior of AIRegister providers()"""
    providers = [ai_provider_mock(i, f"model_{i}") for i in range(n_providers)]

    for provider in providers:
        registry.register(provider)

    assert len(registry.providers) == n_providers

    for provider in providers:
        from_registry = registry.get(provider.name)

        assert from_registry == provider


def test_ai_registry_register_overwrite(registry, ai_provider_mock):
    """Test provider overwrite subscription with the same provider instance"""
    provider1 = ai_provider_mock()
    provider2 = ai_provider_mock()

    registry.register(provider1)
    registry.register(provider2)

    assert registry.get(provider1.name) is provider2


def test_ai_registry_get_missing_provider(registry):
    """Test missing provider call"""
    assert registry.get("missing_provider") is None


def test_ai_registry_providers(registry, ai_provider_mock):
    """Test if providers name is correct"""
    provider1 = ai_provider_mock("ModelA", "path/a")
    provider2 = ai_provider_mock("ModelB", "path/b")

    registry.register(provider1)
    registry.register(provider2)

    assert set(registry.providers) == {provider1.name, provider2.name}


# AIProvider tests


def test_load_model_already_loaded(ai_provider_mock):
    """Test AIProvider with already loaded model"""
    provider = ai_provider_mock()

    provider.load_model("Mock")

    provider._load = MagicMock()

    provider.load_model("Mock")

    provider._load.assert_not_called()


def test_load_model_replace_existing(ai_provider_mock):
    """Test AIProvider's model replacement"""
    provider = ai_provider_mock(use_defult=False)

    provider._load = MagicMock()

    provider.load_model("ModelA")
    provider.load_model("ModelB")

    assert provider.model_name == "ModelB"


def test_dispose_model(ai_provider_mock):
    """Test AIProvider model dispose"""
    provider = ai_provider_mock()
    provider._model = MagicMock()

    provider.dispose_model()

    assert provider._model is None
    assert provider._model_path is None
    assert provider._model_name == ""


def test_load_model_rejects_path_traversal(ai_provider_mock):
    provider = ai_provider_mock()

    with pytest.raises(ValueError, match="Invalid model name"):
        provider.load_model("../model")


def test_load_model_rejects_empty_name(ai_provider_mock):
    provider = ai_provider_mock()

    with pytest.raises(ValueError, match="Invalid model name"):
        provider.load_model("")
