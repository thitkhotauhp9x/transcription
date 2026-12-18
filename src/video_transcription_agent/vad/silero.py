"""Silero VAD adapter with explicit timestamps in the original audio timeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from video_transcription_agent.errors import VTAError
from video_transcription_agent.models import SpeechSegment


class VADError(VTAError):
    """Raised when VAD cannot process an audio file."""


def detect_speech(
    audio_path: Path,
    *,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 350,
    speech_pad_ms: int = 120,
) -> list[SpeechSegment]:
    """Detect speech using Silero VAD ONNX backend."""
    try:
        import torch
        import soundfile as sf
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:
        raise VADError(
            "Thiếu dependency VAD. Cài bằng: poetry install --with vad "
            "(hoặc pip install silero-vad onnxruntime torch)."
        ) from exc

    path = audio_path.expanduser().resolve()
    if not path.is_file():
        raise VADError(f"Không tìm thấy audio: {path}")
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    waveform = torch.from_numpy(mono.copy()).unsqueeze(0)
    if sample_rate not in (8000, 16000):
        raise VADError(f"Silero VAD yêu cầu 8 hoặc 16 kHz, nhận {sample_rate} Hz.")
    try:
        # PyTorch 2.16 removed torch.jit.load; ONNX avoids the TorchScript loader.
        model = load_silero_vad(onnx=True)
    except Exception as exc:
        raise VADError(f"Không tải/khởi tạo được Silero VAD ONNX model: {exc}") from exc
    try:
        raw: list[dict[str, Any]] = get_speech_timestamps(
            waveform.squeeze(0), model, sampling_rate=sample_rate,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
            return_seconds=False,
        )
    except TypeError:
        raw = get_speech_timestamps(
            waveform.squeeze(0), model, sampling_rate=sample_rate,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
        )
    segments = [
        SpeechSegment(start=item["start"] / sample_rate, end=item["end"] / sample_rate)
        for item in raw
    ]
    return segments


def write_speech_chunks(
    audio_path: Path, segments: list[SpeechSegment], output_dir: Path
) -> list[SpeechSegment]:
    """Materialize VAD intervals as mono PCM WAV chunks, retaining source offsets."""
    import soundfile as sf

    audio, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[SpeechSegment] = []
    for index, segment in enumerate(segments, start=1):
        start_sample = max(0, int(round(segment.start * sample_rate)))
        end_sample = min(len(mono), int(round(segment.end * sample_rate)))
        if end_sample <= start_sample:
            continue
        chunk_path = output_dir / f"speech_{index:04d}.wav"
        if chunk_path.exists():
            raise VADError(f"Chunk đã tồn tại, từ chối ghi đè: {chunk_path}")
        sf.write(str(chunk_path), mono[start_sample:end_sample], sample_rate, subtype="PCM_16")
        written.append(
            SpeechSegment(segment.start, segment.end, str(chunk_path), segment.speech_probability)
        )
    return written
