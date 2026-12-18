"""Extract and validate normalized mono 16 kHz WAV audio."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from video_transcription_agent.errors import (
    ExtractionError,
    NoAudioStreamError,
    OutputExistsError,
)
from video_transcription_agent.media.probe import probe_media, require_binary

TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1
TARGET_CODEC = "pcm_s16le"
DURATION_TOLERANCE_SECONDS = 0.25


def _first_audio_stream(metadata: dict[str, Any]) -> dict[str, Any] | None:
    return next(
        (stream for stream in metadata.get("streams", []) if stream.get("codec_type") == "audio"),
        None,
    )


def _duration_seconds(metadata: dict[str, Any], stream: dict[str, Any]) -> float | None:
    value = stream.get("duration") or metadata.get("format", {}).get("duration")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _validate_output(metadata: dict[str, Any], expected_duration: float | None) -> None:
    audio = _first_audio_stream(metadata)
    if audio is None:
        raise ExtractionError("Output WAV không có audio stream.")

    actual = {
        "codec": audio.get("codec_name"),
        "sample_rate": int(audio.get("sample_rate", 0)),
        "channels": int(audio.get("channels", 0)),
        "sample_format": audio.get("sample_fmt"),
    }
    expected = {
        "codec": TARGET_CODEC,
        "sample_rate": TARGET_SAMPLE_RATE,
        "channels": TARGET_CHANNELS,
        "sample_format": "s16",
    }
    if actual != expected:
        raise ExtractionError(f"Thông số WAV không đúng. Mong đợi {expected}, nhận được {actual}.")

    actual_duration = _duration_seconds(metadata, audio)
    if expected_duration is not None and actual_duration is not None:
        if abs(actual_duration - expected_duration) > DURATION_TOLERANCE_SECONDS:
            raise ExtractionError(
                "Thời lượng audio đầu ra lệch quá ngưỡng cho phép: "
                f"input={expected_duration:.3f}s, output={actual_duration:.3f}s."
            )


def extract_audio(input_path: Path, output_path: Path | None = None) -> dict[str, Any]:
    """Extract the first audio stream to PCM S16LE, mono, 16 kHz WAV.

    Existing files are never overwritten. The final output is published atomically
    only after FFmpeg succeeds and ffprobe validates the generated WAV.
    """
    source = input_path.expanduser().resolve()
    if not source.is_file():
        raise ExtractionError(f"Không tìm thấy file đầu vào: {source}")

    input_metadata = probe_media(source)
    audio_stream = _first_audio_stream(input_metadata)
    if audio_stream is None:
        raise NoAudioStreamError("Video/file đầu vào không có audio stream.")

    destination = (
        output_path.expanduser().resolve()
        if output_path is not None
        else source.with_name(f"{source.stem}.16k-mono.wav")
    )
    if destination == source:
        raise OutputExistsError("Đường dẫn output trùng file nguồn; từ chối ghi đè.")
    if destination.exists():
        raise OutputExistsError(f"File output đã tồn tại, không ghi đè: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    expected_duration = _duration_seconds(input_metadata, audio_stream)
    ffmpeg = require_binary("ffmpeg")
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.stem}.", suffix=".tmp.wav", dir=destination.parent, delete=False
        ) as temporary:
            temp_path = Path(temporary.name)

        command = [
            ffmpeg,
            "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source),
            "-map", "0:a:0",
            "-vn", "-sn", "-dn",
            "-ac", str(TARGET_CHANNELS),
            "-ar", str(TARGET_SAMPLE_RATE),
            "-c:a", TARGET_CODEC,
            "-f", "wav",
            str(temp_path),
        ]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.strip() or "FFmpeg không thể trích xuất audio."
            raise ExtractionError(detail) from exc

        output_metadata = probe_media(temp_path)
        _validate_output(output_metadata, expected_duration)

        try:
            os.link(temp_path, destination)
        except FileExistsError as exc:
            raise OutputExistsError(f"File output vừa được tạo bởi tiến trình khác: {destination}") from exc

        return {
            "input": str(source),
            "output": str(destination),
            "duration_seconds": _duration_seconds(
                output_metadata, _first_audio_stream(output_metadata) or {}
            ),
            "codec": TARGET_CODEC,
            "sample_rate": TARGET_SAMPLE_RATE,
            "channels": TARGET_CHANNELS,
            "sample_format": "s16",
            "size_bytes": destination.stat().st_size,
        }
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
