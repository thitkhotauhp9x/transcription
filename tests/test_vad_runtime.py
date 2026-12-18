"""Unit and integration tests for the Silero VAD adapter."""
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import soundfile as sf

from video_transcription_agent.vad.silero import detect_speech


def test_detect_speech_selects_onnx_backend(tmp_path: Path, monkeypatch):
    """The adapter must not use the removed TorchScript loader."""
    audio_path = tmp_path / "sample.wav"
    sf.write(audio_path, np.zeros(16_000, dtype=np.float32), 16_000, subtype="PCM_16")
    fake_model = object()
    silero_module = ModuleType("silero_vad")

    def fake_load_silero_vad(*, onnx: bool):
        assert onnx is True
        return fake_model

    def fake_get_speech_timestamps(audio, model, **kwargs):
        assert model is fake_model
        assert audio.ndim == 1
        assert kwargs["sampling_rate"] == 16_000
        return [{"start": 1_600, "end": 8_000}]

    silero_module.load_silero_vad = fake_load_silero_vad
    silero_module.get_speech_timestamps = fake_get_speech_timestamps
    monkeypatch.setitem(sys.modules, "silero_vad", silero_module)

    segments = detect_speech(audio_path)

    assert len(segments) == 1
    assert segments[0].start == 0.1
    assert segments[0].end == 0.5


def test_silero_onnx_backend_initializes_and_processes_audio(tmp_path: Path):
    """Initialize Silero ONNX and process a short silent WAV."""
    import pytest

    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("silero_vad")

    audio_path = tmp_path / "silence.wav"
    sf.write(audio_path, np.zeros(16_000, dtype=np.float32), 16_000, subtype="PCM_16")

    segments = detect_speech(audio_path)

    assert isinstance(segments, list)
    for segment in segments:
        assert 0 <= segment.start < segment.end <= 1.0
