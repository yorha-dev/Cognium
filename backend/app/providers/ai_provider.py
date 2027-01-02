import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ModelResponse:
    content_type: str
    content: Any
    metadata: dict | None = None


class AIProvider(ABC):
    _model_name: str = ""
    _model_path: str | None = None
    _model: Any = None
    _load_failed = False

    model_type = "text"
    local_models = True

    def _get_model_lock(self) -> threading.RLock:
        lock = getattr(self, "_lock", None)

        if lock is None:
            lock = threading.RLock()
            self._lock = lock

        return lock

    @property
    def name(self) -> str:
        raise NotImplementedError

    @property
    def model_name(self) -> str:
        return self._model_name

    def get_model_path(self) -> str | None:
        return self._model_path

    def load_model(self, model_name: str, **config) -> None:
        if not model_name or model_name != os.path.basename(model_name) or ".." in model_name:
            raise ValueError("Invalid model name")

        with self._get_model_lock():
            if self._model_name == model_name and not self._load_failed:
                return

            self.dispose_model()
            self._model_name = model_name

            try:
                self._load(**config)
            except Exception:
                self._load_failed = True
                self.dispose_model()
                raise

    @abstractmethod
    def _load(self, **config) -> None: ...

    def dispose_model(self) -> None:
        self._model = None
        self._model_path = None
        self._model_name = ""
        self._load_failed = False

    @abstractmethod
    def generate(self, model_name: str, **config): ...


class AIRegistry:
    _instance = None
    _providers: dict[str, AIProvider] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def register(self, provider: AIProvider) -> None:
        if not isinstance(provider, AIProvider):
            raise ValueError("provider is not instance of AIProvider")

        self._providers[provider.name] = provider

    def unregister(self, provider_name: str) -> None:
        self._providers.pop(provider_name, None)

    @property
    def providers(self):
        return self._providers.keys()

    def values(self) -> list[AIProvider]:
        return list(self._providers.values())

    def get(self, provider_name: str) -> AIProvider | None:
        if not self._providers.get(provider_name, None):
            return None

        return self._providers[provider_name]
