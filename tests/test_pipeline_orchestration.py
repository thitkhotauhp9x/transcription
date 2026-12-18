from pathlib import Path

import soundfile as sf
import numpy as np

from video_transcription_agent.models import SpeechSegment, TranscriptSegment, Word
from video_transcription_agent import pipeline


def test_pipeline_orchestrates_m1_to_m6_without_model_downloads(tmp_path: Path, monkeypatch):
    source = tmp_path / "sample.mp4"
    source.write_bytes(b"fixture")
    audio = tmp_path / "sample.16k-mono.wav"
    sf.write(audio, np.zeros(16000, dtype=np.float32), 16000)

    def fake_extract(_source, output):
        output.write_bytes(b"wav")
        return {"output": str(output)}

    monkeypatch.setattr(pipeline, "extract_audio", fake_extract)
    monkeypatch.setattr(pipeline, "probe_media", lambda *_: {"format": {"duration": "1.0"}})
    monkeypatch.setattr(pipeline, "detect_speech", lambda *_args, **_kwargs: [SpeechSegment(0.1, 0.9)])
    monkeypatch.setattr(
        pipeline, "write_speech_chunks",
        lambda *_args, **_kwargs: [SpeechSegment(0.1, 0.9, "/tmp/chunk.wav")],
    )
    monkeypatch.setattr(
        pipeline, "transcribe_chunks",
        lambda *_args, **_kwargs: ([TranscriptSegment(1, 0.1, 0.9, "Xin chào", [
            Word("Xin", 0.1, 0.4), Word("chào", 0.4, 0.9)
        ])], {"model_size": "small"}),
    )
    monkeypatch.setattr(
        pipeline, "align_segments",
        lambda _audio, segments, **_kwargs: (segments, {"method": "mock-ctc"}),
    )

    result = pipeline.run_pipeline(source, output_dir=tmp_path / "out")

    assert result["validation"]["valid"] is True
    assert result["speech_segments"] == 1
    assert set(result["exports"]) == {"json", "txt", "srt", "vtt"}
    assert all(Path(path).is_file() for path in result["exports"].values())


def test_pipeline_failure_does_not_publish_partial_audio(tmp_path: Path, monkeypatch):
    source = tmp_path / "failed.mp4"
    source.write_bytes(b"fixture")

    def fake_extract(_source, output):
        output.write_bytes(b"wav")
        return {"output": str(output)}

    monkeypatch.setattr(pipeline, "extract_audio", fake_extract)
    monkeypatch.setattr(pipeline, "probe_media", lambda *_: {"format": {"duration": "1.0"}})
    monkeypatch.setattr(pipeline, "detect_speech", lambda *_args, **_kwargs: [SpeechSegment(0.1, 0.9)])
    monkeypatch.setattr(
        pipeline, "write_speech_chunks",
        lambda *_args, **_kwargs: [SpeechSegment(0.1, 0.9, "/tmp/chunk.wav")],
    )

    def fail_asr(*_args, **_kwargs):
        raise RuntimeError("simulated ASR failure")

    monkeypatch.setattr(pipeline, "transcribe_chunks", fail_asr)
    try:
        pipeline.run_pipeline(source, output_dir=tmp_path / "out")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected simulated ASR failure")

    output_dir = tmp_path / "out"
    assert not (output_dir / "failed.16k-mono.wav").exists()
    assert not list(output_dir.glob("failed.transcript.*"))
    assert not list(output_dir.glob(".vta-work-*"))
