"""Read media metadata using ffprobe."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from video_transcription_agent.errors import DependencyError, MediaProbeError


def require_binary(name: str) -> str:
    """Return an executable path or raise a clear dependency error."""
    executable = shutil.which(name)
    if executable is None:
        raise DependencyError(
            f"Không tìm thấy '{name}'. Hãy cài FFmpeg và bảo đảm executable nằm trong PATH."
        )
    return executable


def probe_media(path: Path) -> dict[str, Any]:
    """Return ffprobe JSON for a media file."""
    if not path.is_file():
        raise MediaProbeError(f"Không tìm thấy file đầu vào: {path}")

    command = [
        require_binary("ffprobe"),
        "-v", "error",
        "-show_streams",
        "-show_format",
        "-of", "json",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command, check=True, capture_output=True, text=True, encoding="utf-8"
        )
        payload = json.loads(completed.stdout)
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or "ffprobe không đọc được media."
        raise MediaProbeError(detail) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise MediaProbeError("ffprobe trả về metadata không hợp lệ.") from exc

    streams = payload.get("streams", [])
    if not streams:
        raise MediaProbeError("File không chứa stream media có thể đọc được.")
    return payload
