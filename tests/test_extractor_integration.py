"""Integration tests use FFmpeg-generated fixtures and skip if tools are absent."""

import shutil
import subprocess
from pathlib import Path

import pytest

from video_transcription_agent.errors import NoAudioStreamError, OutputExistsError
from video_transcription_agent.media.extractor import extract_audio
from video_transcription_agent.media.probe import probe_media


pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg/ffprobe are required for integration tests",
)


def make_fixture(path: Path, with_audio: bool = True) -> None:
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    if with_audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440:duration=1"]
        command += ["-c:a", "aac", "-b:a", "96k"]
    else:
        command += ["-f", "lavfi", "-i", "color=c=black:s=160x120:d=1", "-an", "-c:v", "mpeg4"]
    command += [str(path)]
    subprocess.run(command, check=True, capture_output=True)


def test_extract_generates_expected_wav(tmp_path: Path):
    source = tmp_path / "fixture.mp4"
    make_fixture(source)

    result = extract_audio(source)
    metadata = probe_media(Path(result["output"]))
    stream = next(item for item in metadata["streams"] if item["codec_type"] == "audio")

    assert stream["codec_name"] == "pcm_s16le"
    assert stream["sample_rate"] == "16000"
    assert stream["channels"] == 1
    assert Path(result["output"]).is_file()
    assert source.is_file()


def test_existing_output_is_not_overwritten(tmp_path: Path):
    source = tmp_path / "fixture.mp4"
    make_fixture(source)
    output = tmp_path / "existing.wav"
    output.write_bytes(b"keep-original")

    with pytest.raises(OutputExistsError):
        extract_audio(source, output)
    assert output.read_bytes() == b"keep-original"


def test_video_without_audio_is_rejected(tmp_path: Path):
    source = tmp_path / "silent.mp4"
    make_fixture(source, with_audio=False)

    with pytest.raises(NoAudioStreamError):
        extract_audio(source)
