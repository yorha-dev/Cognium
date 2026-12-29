import io
import struct
import wave

import numpy as np
import pytest

from backend.app.providers.stt.stt_provider import WhispercppProvider


def make_wav(samples, sample_rate=16000, channels=1, sample_width=2):
    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)

        if channels == 1:
            payload = b"".join(struct.pack("<h", sample) for sample in samples)
        else:
            payload = b"".join(
                struct.pack(
                    f"<{channels}h", *(sample * channels for sample in [samples[index // channels]])
                )
                for index in range(len(samples))
            )

        wav_file.writeframes(payload)

    return buffer.getvalue()


def test_wav_to_float_array_mono_16k():
    data = make_wav([0, 16384, -16384, 32767])

    result = WhispercppProvider._wav_to_float_array(data)

    assert result.dtype == np.float32
    assert result.shape == (4,)
    assert result[0] == pytest.approx(0.0)
    assert result[1] == pytest.approx(0.5)
    assert result[2] == pytest.approx(-0.5)


def test_wav_to_float_array_mixes_channels():
    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(struct.pack("<2h", 16384, -16384))

    result = WhispercppProvider._wav_to_float_array(buffer.getvalue())

    assert result.shape == (1,)
    assert result[0] == pytest.approx(0.0)


def test_wav_to_float_array_resamples_to_16k():
    data = make_wav([0, 32767], sample_rate=8000)

    result = WhispercppProvider._wav_to_float_array(data)

    assert result.dtype == np.float32
    assert len(result) == 4
    assert result[-1] == pytest.approx(32767 / 32768.0, abs=0.05)


def test_wav_to_float_array_rejects_invalid_data():
    with pytest.raises(ValueError):
        WhispercppProvider._wav_to_float_array(b"not a wav file")


def test_wav_to_float_array_rejects_non_pcm():
    data = make_wav([0], sample_width=1)

    with pytest.raises(ValueError, match="16-bit PCM"):
        WhispercppProvider._wav_to_float_array(data)
