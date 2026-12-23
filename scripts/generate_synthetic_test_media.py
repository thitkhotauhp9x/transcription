"""Generate non-sensitive synthetic audio/video for media-pipeline smoke tests.

The generated clip contains color bars and a pure tone, not a person, voice, or
user-provided content. It is suitable for container/FFmpeg smoke tests only,
not ASR accuracy evaluation.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def generate(output: Path, duration: float = 3.0) -> dict[str, str | float]:
    if duration <= 0:
        raise ValueError("duration must be greater than zero")
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe must be installed and available on PATH")

    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    video_path = output / "synthetic-smoke-test.mp4"
    audio_path = output / "synthetic-smoke-test.wav"
    if video_path.exists() or audio_path.exists():
        raise FileExistsError("Refusing to overwrite existing synthetic test media")

    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=15",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000",
            "-t", str(duration), "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(video_path),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", str(audio_path),
        ],
        check=True,
    )
    metadata = {
        "kind": "synthetic-smoke-test",
        "duration_seconds": duration,
        "video": video_path.name,
        "audio": audio_path.name,
        "contains_user_content": False,
        "asr_accuracy_test": False,
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"video": str(video_path), "audio": str(audio_path), "metadata": str(output / "metadata.json")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("test-data/generated"))
    parser.add_argument("--duration", type=float, default=3.0)
    args = parser.parse_args()
    for key, value in generate(args.output_dir, args.duration).items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
