import io
import re
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from os import makedirs, path
from time import perf_counter
from typing import Any

import numpy as np
import soundfile as sf
from config import MODELS_PATH
from kittentts import KittenTTS


def markdown_to_tts(text: str) -> str:
    # Code blocks
    text = re.sub(r"```(?:\w+)?\n?(.*?)```", r"\1", text, flags=re.DOTALL)

    # Inline code
    text = re.sub(r"`([^`]+)`", r"\1", text)

    # Headers
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.MULTILINE)

    # Bold / italic / strikethrough
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"_(.*?)_", r"\1", text)
    text = re.sub(r"~~(.*?)~~", r"\1", text)

    # Images: ![alt](url) -> alt (before links)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)

    # Links: [texto](url) -> texto
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Unordered lists
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)

    # Ordered lists
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)

    # Blockquotes
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)

    # Horizontal rules
    text = re.sub(r"^\s*([-*_]){3,}\s*$", "", text, flags=re.MULTILINE)

    # Remove leftover emphasis markers
    text = text.replace("*", "")

    # Normalize whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def pcm_2_wav(audio: np.ndarray, samplerate: int = 24000) -> bytes:
    buffer = io.BytesIO()

    sf.write(buffer, audio, samplerate, format="WAV")

    return buffer.getvalue()


@dataclass
class TTSResponse:
    metadata: dict | None = None
    samplerate: int = 24000
    audio: Any = None


class TTSProvider(ABC):
    @property
    def name(self) -> str:
        raise NotImplementedError

    @property
    def models(self) -> list[str]:
        raise NotImplementedError

    def get_voices(self, model_name: str):
        raise NotImplementedError

    @abstractmethod
    def synthesize(self, **kwargs) -> TTSResponse: ...


class TTSRegistry:
    _instance = None
    _providers: dict[str, TTSProvider] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def register(self, provider: TTSProvider):
        self._providers[provider.name] = provider

    @property
    def providers(self):
        return self._providers.keys()

    def get(self, provider_name: str) -> TTSProvider | str:
        return self._providers.get(
            provider_name, f"Error: {provider_name} is not a valid TTS provider."
        )


class KittenttsProvider(TTSProvider):
    _instance = None
    _models: dict[str, Any] = {}
    _cache_path = ""

    def _get_lock(self) -> threading.RLock:
        lock = getattr(self, "_lock", None)

        if lock is None:
            lock = threading.RLock()
            self._lock = lock

        return lock

    def _get_or_create_model(self, model_name: str | None):
        if model_name not in self.models:
            model_name = self.models[1]

        with self._get_lock():
            model = self._models.get(model_name)

            if model is None:
                model = KittenTTS(f"KittenML/{model_name}", cache_dir=self._cache_path)
                self._models[model_name] = model

        return model

    def __new__(cls):
        cls._cache_path = path.join(MODELS_PATH, "TTS", "Kitten")

        if not path.exists(cls._cache_path):
            makedirs(cls._cache_path, exist_ok=True)

        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    @property
    def name(self) -> str:
        return "kitten"

    @property
    def models(self) -> list[str]:
        return [
            "kitten-tts-nano-0.8",
            "kitten-tts-nano-0.8-int8",
            "kitten-tts-micro-0.8",
            "kitten-tts-mini-0.8",
        ]

    def get_voices(self, model_name: str):
        model = self._get_or_create_model(model_name)

        return model.available_voices

    def synthesize(self, **kwargs) -> TTSResponse:
        t_init = perf_counter()
        model = self._get_or_create_model(kwargs.get("tts_model"))
        text = kwargs.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text must be a non-empty string")

        try:
            speed = float(kwargs.get("speed", 1.0))
        except (TypeError, ValueError):
            speed = 1.0

        if not 0.5 <= speed <= 2.0:
            speed = 1.0

        voice = kwargs.get("voice") or "Rosie"

        with self._get_lock():
            audio_pcm = model.generate(
                text,
                voice=voice,
                speed=speed,
                clean_text=True,
            )

        audio = pcm_2_wav(audio_pcm)

        return TTSResponse(metadata={"latency": perf_counter() - t_init}, audio=audio)
