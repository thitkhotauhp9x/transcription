"""Regression test for faster-whisper/PyAV audio decoding compatibility."""
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper.audio import decode_audio


def test_faster_whisper_decodes_wav_with_supported_pyav_api(tmp_path: Path):
    """Exercise faster-whisper's real PyAV decoder without downloading an ASR model."""
    sample_rate = 16_000
    duration_seconds = 1.0
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    waveform = (0.25 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    audio_path = tmp_path / "decoder-compatibility.wav"
    sf.write(audio_path, waveform, sample_rate, subtype="PCM_16")

    decoded = decode_audio(str(audio_path), sampling_rate=sample_rate)

    assert isinstance(decoded, np.ndarray)
    assert decoded.ndim == 1
    assert decoded.shape[0] == int(sample_rate * duration_seconds)
    assert np.isfinite(decoded).all()
    assert np.max(np.abs(decoded)) > 0.1
