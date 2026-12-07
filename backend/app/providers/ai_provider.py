from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ModelResponse:
    content_type: str
    content: Any
    metadata: dict | None = None

class AIProvider(ABC):
    _model_name = ''
    _model_path = None
    _model = None

    @property
    def name(self):
        ...

    @property
    def model_name(self) -> str:
        return self._model_name

    def get_model_path(self) -> str:
        return self._model_path

    def load_model(self, model_name: str, **config) -> None:
        if self._model_name == model_name:
            return

        self.dispose_model()
        self._model_name = model_name
        self._load(**config)

    @abstractmethod
    def _load(self, **config) -> None:
        ...

    def dispose_model(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._model_path = None
            self._model_name = ''

    @abstractmethod
    def generate(self, model_name: str, **config):
        ...


class AIRegistry:
    _instance = None
    _providers = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def register(self, provider: AIProvider) -> None:
        if not isinstance(provider, AIProvider):
            raise ValueError("provider is not instance of AIProvider")

        self._providers[provider.name] = provider

    @property
    def providers(self):
        return self._providers.keys()

    def get(self, provider_name: str) -> AIProvider | None:
        if not self._providers.get(provider_name, None):
            return None

        return self._providers[provider_name]
