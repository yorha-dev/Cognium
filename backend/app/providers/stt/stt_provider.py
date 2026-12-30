import io
import os
import threading
import wave
from abc import ABC, abstractmethod
from typing import Any, cast

import numpy as np
from config import MODELS_PATH
from pywhispercpp.model import Model


class STTProvider(ABC):
    @property
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def transcript(self, **kwargs) -> str: ...


class STTRegistry:
    _instance = None
    _providers: dict[str, STTProvider] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def register(self, provider: STTProvider):
        self._providers[provider.name] = provider

    @property
    def providers(self):
        return self._providers.keys()

    def get(self, provider_name: str) -> STTProvider | str:
        return self._providers.get(
            provider_name, f"Error: {provider_name} is not a valid STT provider."
        )


class WhispercppProvider(STTProvider):
    _instance = None
    _models: dict[str, Any] = {}
    _lock = None

    @classmethod
    def _get_lock(cls) -> threading.RLock:
        if cls._lock is None:
            cls._lock = threading.RLock()

        return cls._lock

    @staticmethod
    def _wav_to_float_array(data: bytes) -> np.ndarray:
        try:
            with wave.open(io.BytesIO(data), "rb") as wav_file:
                channels = wav_file.getnchannels()
                sample_width = wav_file.getsampwidth()
                sample_rate = wav_file.getframerate()
                frames = wav_file.readframes(wav_file.getnframes())
        except (wave.Error, EOFError) as err:
            raise ValueError("Audio must be a valid WAV file") from err

        if sample_width != 2:
            raise ValueError("WAV audio must use 16-bit PCM")

        raw_samples: np.ndarray = np.frombuffer(frames, dtype=np.int16)
        shaped_samples: np.ndarray = (
            raw_samples.reshape(-1, channels) if channels > 0 else raw_samples
        )

        if shaped_samples.size == 0:
            return np.empty(0, dtype=np.float32)

        if channels > 1:
            mono_samples = cast(np.ndarray, shaped_samples.mean(axis=1))
        else:
            mono_samples = cast(np.ndarray, shaped_samples.reshape(-1))

        audio: np.ndarray = mono_samples.astype(np.float32) / 32768.0

        if sample_rate != 16000:
            source_samples = np.arange(len(audio), dtype=np.float64)
            target_samples = np.arange(int(len(audio) * 16000 / sample_rate), dtype=np.float64)
            audio = np.interp(target_samples, source_samples, audio).astype(np.float32)

        return audio

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def _get_model(self, model_name: str | None):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("stt_model is required")

        with self._get_lock():
            model = self._models.get(model_name)

            if model is not None:
                return model

            stt_model_path = os.path.join(MODELS_PATH, "STT", "whisper.cpp", model_name)

            if not os.path.isdir(stt_model_path):
                raise FileNotFoundError(f"STT model directory not found: {stt_model_path}")

            model_path = None

            for file_name in sorted(os.listdir(stt_model_path)):
                if file_name.endswith(".bin"):
                    model_path = os.path.join(stt_model_path, file_name)
                    break

            if model_path is None:
                raise FileNotFoundError(f"No whisper .bin model found in {stt_model_path}")

            model = Model(model_path)
            self._models[model_name] = model

        return model

    @property
    def name(self) -> str:
        return "whispercpp"

    def transcript(self, **kwargs) -> str:
        audio = kwargs.get("audio")

        if not audio:
            return ""

        if not isinstance(audio, (bytes, bytearray)):
            raise ValueError("Audio must be WAV bytes")

        np_array = self._wav_to_float_array(bytes(audio))

        if np_array.size == 0:
            return ""

        model = self._get_model(kwargs.get("stt_model"))

        with self._get_lock():
            segments = model.transcribe(np_array)

        text = ""
        for segment in segments:
            text += segment.text

        return text
