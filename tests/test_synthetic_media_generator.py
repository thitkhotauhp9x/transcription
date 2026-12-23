from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts" / "generate_synthetic_test_media.py"


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg is required for synthetic media smoke test",
)
def test_generator_creates_non_sensitive_audio_video(tmp_path: Path) -> None:
    output = tmp_path / "synthetic"
    subprocess.run(
        [sys.executable, str(GENERATOR), "--output-dir", str(output), "--duration", "1.5"],
        check=True,
        capture_output=True,
        text=True,
    )

    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["contains_user_content"] is False
    assert metadata["asr_accuracy_test"] is False
    assert (output / metadata["video"]).is_file()
    assert (output / metadata["audio"]).is_file()
